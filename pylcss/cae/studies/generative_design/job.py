# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Optimize one design, and correct its material with an FEA of its CAD body."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import numpy as np

from pylcss.cae.background.optimization_jobs import PREVIEW, _transfer

logger = logging.getLogger(__name__)

# How often the lightest design goes back to the optimization after its FEA, and the stiffest one after it was weighed
MOST_CORRECTIONS = 6
# Stop trying to add material within this distance below the mass ceiling.
MASS_TOLERANCE = 0.02
# The search aims at this share of the allowed stress, and a design between LOWEST_USE and 1 is good.
AIM, LOWEST_USE = 0.97, 0.95
# A single FEA does not change the material by more than these factors.
LARGEST_CUT, LARGEST_GAIN = 0.7, 1.4
# More material lowers the use of the limits at least by this share of the change.
LEAST_EFFECT = 0.4
# The search between two volumes ends when they differ by less than this factor.
CLOSEST_VOLUMES = 1.03
# A shape that lost its load path counts like one that takes up its limits twice.
USE_WITHOUT_LOAD_PATH = 2.0
# After this much more material, the stress of a preserved body has to be lower by this share of the change. A design
# that is 15 % heavier with a stress only 4 % lower ends the search.
MUCH_MORE, LEAST_HELP = 1.15, 0.3

NO_CAD_BODY = "The CAD body could not be built. The FEA used the smooth surface."
NO_CAD_FEA = "The FEA of the CAD body failed, so it used the smooth surface."
TOO_THIN = "The members of this design are too thin for the elements. Use smaller elements."
# In the FEA a design has 0.85 to 0.97 times the compliance of its elements in the optimization. With members of two
# elements or less, some of them break in the finished shape. Two such robot gripper arms had 1.4 and 2 times.
MUCH_LESS_STIFF = 1.2

Question = Callable[[], bool]


def make_design(values: dict[str, Any], inputs: dict[str, Any], choice: Any, *,
                progress_callback: Callable[..., None], stop_callback: Question = lambda: False) -> dict[str, Any] | None:
    """Optimize one design and check it with an FEA. None after a stop before the first shape."""
    from pylcss.cae.design_studio.topology_optimization.integration.execution import _Progress
    from pylcss.cae.design_studio.topology_optimization.integration.execution_setup import prepare_topology_study
    from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import (
        TopologyOptimizationSettings,
    )
    from pylcss.cae.design_studio.topology_optimization.optimization.voxel_solver import TopologyOptVoxelSolver

    def relay(info: dict[str, Any], _field: Any, step: int, total: int) -> None:
        progress_callback(info if info.get("status_only") else {PREVIEW: info}, None, step, total)

    settings = TopologyOptimizationSettings("Design", values)
    limits = inputs.get("design_limits")
    settings.inputs = {**inputs, "keeps_member_volume": True}
    if limits is not None:
        settings.inputs["design_limits"] = limits.scaled(AIM, 1.0)
    study = prepare_topology_study(settings)
    if study is None:
        raise ValueError(settings.get_error())
    progress = _Progress(study, relay)
    solver = TopologyOptVoxelSolver(study.problem, stop_callback=stop_callback)
    kept: dict[str, Any] | None = None
    correction = 0.0  # the volume to add for a given mass, or the next volume for the lightest design
    disconnected_at = 0.0
    trials: list[tuple[float, float]] = []
    seconds = 0.0
    for attempt in range(1 + MOST_CORRECTIONS):
        started = time.perf_counter()
        try:
            if attempt == 0:
                result = solver.run(callback=progress.iteration)
            else:
                go_on = solver.add_volume if limits is None else solver.set_volume
                result = go_on(correction, callback=progress.iteration)
        except InterruptedError:
            break
        if result.n_iter == 0:
            break
        seconds += time.perf_counter() - started
        output = _geometry(settings, study, _without_loose_pieces(result, solver), progress.stage, choice)
        output["timing"] = {"optimization_s": seconds}
        if limits is None:
            # A fitted profile can cross the mass limit even if the surface just met it.
            if (not result.stopped and output.get("measures") and not _disconnected(output)
                    and not _missing_volume(output) and not stop_callback()):
                _add_cad_body(output, progress.stage)
            kept = _closest_mass(kept, output)
            more = _missing_volume(output) / study.problem.grid_to_cad_volume
            if _disconnected(output):
                # Restore a load path before reducing mass. An overweight alternative remains
                # outside the original budget and cannot enter the Pareto front.
                disconnected_at = max(disconnected_at, solver.volume_limit)
                more = max(more, 0.1 * study.problem.volfrac)
            elif disconnected_at and more < 0:
                more = max(more, (disconnected_at - solver.volume_limit) / 2)
            if attempt < MOST_CORRECTIONS and not result.stopped and more:
                correction = more
                continue
            break
        if not result.stopped and output.get("measures"):
            _add_fea(settings, output, progress.stage)
        output["design_limits"] = {"stress": limits.stress, "displacement": limits.displacement}
        earlier, kept = kept, _better(kept, output)
        if result.stopped or not (usable_analysis(output) or _disconnected(output)) or _helps_little(earlier, output):
            break
        correction = _next_volume(output, solver.volume_limit, solver.least_volume, trials)
        logger.info("Design with %.4g of the design space after %d iterations: %.3g of the limits, next %.4g",
                    trials[-1][0], result.n_iter, trials[-1][1], correction)
        if not correction or not result.converged:
            break
    if kept is None:
        return None
    if limits is None and kept.get("measures"):
        if not kept.get("stopped") and not stop_callback():
            _add_fea(settings, kept, progress.stage)
        else:
            kept["stopped"] = True
    kept.pop("surface_recovery", None)
    return _transfer(settings, kept)


def _geometry(settings: Any, study: Any, result: Any, stage: Callable[[str], None], choice: Any) -> dict[str, Any]:
    """The result with its surface and the measures of this."""
    from pylcss.cae.design_studio.topology_optimization.integration.execution_output import topology_output
    from pylcss.cae.design_studio.topology_optimization.optimization.size_control import LAYERS_AT_SUPPORTS

    from .measures import surface_measures

    stage("Building the geometry")
    # The next round of the optimization changes the lists of its result.
    output = topology_output(settings, study, _copy_of(result), stage)
    if output.get("recovered_shape") is not None:
        output["measures"] = surface_measures(output, choice)
        voxel = float(max(study.problem.edges))
        output["unchecked_distances_mm"] = LAYERS_AT_SUPPORTS * voxel, voxel
        names = (settings.inputs.get("design_bodies") or {}).get("preserved_names", ())
        layers = len(output["passive_regions"]["explicit_solid_shapes"]) - len(names)
        output["preserved_names"] = [*["Preserved faces"] * layers, *names]
    return output


def _without_loose_pieces(result: Any, solver: Any) -> Any:
    """The result without the pieces that carry no load. The optimization goes on with its own fields."""
    from dataclasses import replace

    from pylcss.cae.design_studio.topology_optimization.integration.material_bodies import loose_pieces

    needed = solver.with_conditions
    if solver.problem.passive_solid_mask is not None:
        needed = needed | solver.problem.passive_solid_mask
    loose = loose_pieces(result.density, needed)
    if loose is None:
        return result
    return replace(result, density=np.where(loose, 0.0, result.density),
                   recovery_density=np.where(loose, 0.0, result.recovery_density))


def _disconnected(output: dict[str, Any]) -> bool:
    failures = output.get("quality_gate", {}).get("failed_checks", ())
    return any(key in failures for key in ("no_load_bearing_component", "disconnected_load_path",
                                           "recovered_surface_disconnected", "surface_recovery_missing"))


def _closest_mass(first: dict[str, Any] | None, second: dict[str, Any]) -> dict[str, Any]:
    """Keep the closest converged surface under budget if the corrections oscillate."""
    def rank(output):
        if not output.get("measures"):
            return (True, True, True, True, math.inf)
        excess = output["measures"]["volume"] / output["source_volume"] - output["target_vol_frac"]
        failures = output.get("quality_gate", {}).get("failed_checks", ())
        return (_disconnected(output), any(key != "optimizer_not_converged" for key in failures),
                excess > 0, not output["converged"], abs(excess))

    return second if first is None or rank(second) < rank(first) else first


def _missing_volume(output: dict[str, Any]) -> float:
    """What the shape lacks to its allowed mass, as a share of the design space. Zero if it is close enough."""
    if not output.get("measures"):
        return 0.0
    difference = output["target_vol_frac"] - output["measures"]["volume"] / output["source_volume"]
    band = MASS_TOLERANCE * output["target_vol_frac"]
    return 0.0 if 0.0 <= difference <= band else difference - band / 2


def _copy_of(result: Any) -> Any:
    from dataclasses import fields, replace

    return replace(result, **{one.name: list(value) for one in fields(result) if one.init
                              and isinstance(value := getattr(result, one.name), list)})


def _add_cad_body(output: dict[str, Any], stage: Callable[[str], None]) -> bool:
    """Build the CAD body, whose volume then counts for the mass. False if that is not possible."""
    from pylcss.cae.background.cad_jobs import cad_display_triangles
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import build_topology_cad

    try:
        body, report = build_topology_cad(
            output, lambda name: stage(f"Building CAD: {name}"), output.pop("surface_recovery", None))
        display = cad_display_triangles(body)
    except (RuntimeError, ValueError) as exc:
        logger.warning("The CAD body of a design failed: %s", exc)
        output["cad_error"] = str(exc)
        output["cad_reconstruction"] = {
            "method": "The CAD body could not be built", "failed": True, "editable": False, "error": str(exc)}
        output["warnings"].append(NO_CAD_BODY)
        return False
    output.update(cad_shape=body, shape=body, cad_reconstruction=report, cad_preview_mesh=display)
    if output["visualization_mode"] != "Density":
        output["visualization_mode"] = "CAD"
    output["measures"]["volume"] = report["cad_volume"]
    return True


def _add_fea(settings: Any, output: dict[str, Any], stage: Callable[[str], None]) -> None:
    """Analyze the CAD body, or the smooth surface if there is no CAD body or no mesh of it."""
    from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import fea_mesh_options_from_node
    from pylcss.cae.design_studio.topology_optimization.verification.fea_analysis import run_topopt_fea
    from pylcss.cae.design_studio.topology_optimization.verification.fea_limits import judge_fea
    from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_limit

    inputs = settings.inputs
    threads = inputs.get("analysis_threads")
    has_body = output.get("cad_shape") is not None
    if not has_body and not output.get("cad_error"):
        has_body = _add_cad_body(output, stage)
    for of_surface in ((False, True) if has_body else (True,)):
        try:
            with calculix_thread_limit(threads) if threads else nullcontext():
                output["validation"] = run_topopt_fea(
                    output, inputs["material"], inputs["supports"], inputs["loads"], load_cases=inputs.get("load_cases"),
                    quality=settings.get_property("fea_quality"),
                    mesh_options=fea_mesh_options_from_node(settings), surface=of_surface, progress_callback=stage)
            output["fea_analysis_status"] = "completed"
            output.pop("fea_analysis_error", None)
            if of_surface and has_body:
                output["warnings"].append(NO_CAD_FEA)
            break
        except (RuntimeError, ValueError, OSError) as exc:
            # The design is still worth showing.
            logger.warning("FEA of the %s failed: %s", "surface" if of_surface else "CAD body", exc)
            output["fea_analysis_status"], output["fea_analysis_error"] = "failed", str(exc)
    if _much_less_stiff(output):
        output["warnings"].append(TOO_THIN)
    judge_fea(output)


def _much_less_stiff(output: dict[str, Any]) -> bool:
    """Whether the finished shape is much less stiff in a load case than its elements were in the optimization."""
    if output.get("fea_analysis_status") != "completed":
        return False
    on_elements = [case.get("compliance") for case in output.get("structural_cases") or ()]
    finished = [case.get("compliance") for case in _cases(output)]
    return len(finished) == len(on_elements) and any(
        one and other and one > MUCH_LESS_STIFF * other for one, other in zip(finished, on_elements))


def usable_analysis(output: dict[str, Any]) -> bool:
    """Discard failed, incomplete or unbalanced solves before updating any design limits."""
    analysis = output.get("validation")
    if not analysis or output.get("fea_analysis_status") not in (None, "completed"):
        return False
    if output.get("quality_gate", {}).get("verification_warnings"):
        return False
    for case in analysis.get("case_checks") or [analysis]:
        if case.get("equilibrium_balanced") is False or case.get("converged") is False:
            return False
        if (case.get("convergence_study") or {}).get("converged") is False:
            return False
        for key in ("checked_stress", "peak_displacement"):
            value = case.get(key)
            if value is None or not math.isfinite(value) or value < 0:
                return False
    return True


def _cases(output: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = output["validation"]
    return analysis.get("case_checks") or [analysis]


def peak_values(output: dict[str, Any]) -> tuple[float, float]:
    """The stress that sets the material of the design and the largest displacement of all load cases of the FEA.

    The material cannot do much about a high stress in a preserved body. It counts only if it is above the limit.
    """
    cases, allowed = _cases(output), output["design_limits"]["stress"]
    stress = max(case["checked_stress"] for case in cases)
    if not allowed or stress <= allowed:
        stress = max(_designed_stress(case) for case in cases)
    return stress, max(case["peak_displacement"] for case in cases)


def _designed_stress(case: dict[str, Any]) -> float:
    stress = case.get("designed_stress")
    return case["checked_stress"] if stress is None else stress


def weak_body(output: dict[str, Any]) -> str:
    """The name of the preserved body that exceeds the stress limit, while the rest of the design keeps the limits."""
    allowed = output["design_limits"]
    over = [case for case in _cases(output) if allowed["stress"] and case["checked_stress"] > allowed["stress"]]
    if (not over or any(_designed_stress(case) > allowed["stress"] for case in over)
            or allowed["displacement"] and peak_values(output)[1] > allowed["displacement"]):
        return ""
    return max(over, key=lambda case: case["checked_stress"]).get("checked_stress_body") or ""


def _use(output: dict[str, Any]) -> float:
    """The larger share of the limits that the design takes up in its FEA."""
    from pylcss.cae.design_studio.topology_optimization.optimization.size_control import DesignLimits

    allowed = output["design_limits"]
    return DesignLimits(**allowed).use(*peak_values(output))


def _better(first: dict[str, Any] | None, second: dict[str, Any]) -> dict[str, Any]:
    """The lighter of two designs that keep the limits, else the one that comes closest."""
    if first is None or not usable_analysis(first):
        return second
    if not usable_analysis(second):
        return first
    first_failed, second_failed = (bool(item.get("quality_gate", {}).get("failed_checks")) for item in (first, second))
    if first_failed != second_failed:
        return second if first_failed else first
    uses = _use(first), _use(second)
    if max(uses) <= 1.0 or weak_body(first) and weak_body(second):
        return first if first["measures"]["volume"] <= second["measures"]["volume"] else second
    return first if uses[0] < uses[1] else second


def _helps_little(earlier: dict[str, Any] | None, output: dict[str, Any]) -> bool:
    """Whether more material hardly lowered the stress of a preserved body. The body itself is too weak then."""
    if earlier is None or not (usable_analysis(earlier) and usable_analysis(output)) or not weak_body(output):
        return False
    more = output["measures"]["volume"] / earlier["measures"]["volume"]
    return more >= MUCH_MORE and math.log(_use(earlier) / _use(output)) < LEAST_HELP * math.log(more)


def _next_volume(output: dict[str, Any], volume: float, least: float, trials: list[tuple[float, float]]) -> float:
    """The *volume* for the next shape as a share of the part, or zero if the design is good. No shape has less than
    *least*.

    *trials* holds the volume and the use of the limits of all designs so far. A small notch of the finished shape
    can raise its stress a lot and is gone in the next one. So as soon as one design kept the limits and a lighter one
    did not, the search goes on between the two.
    """
    use = USE_WITHOUT_LOAD_PATH if _disconnected(output) else _use(output)
    trials.append((volume, use))
    if use <= 0.0 or LOWEST_USE <= use <= 1.0:
        return 0.0
    good = min((trial for trial in trials if trial[1] <= 1.0), default=None)
    weak = max((trial for trial in trials if trial[1] > 1.0 and (good is None or trial < good)), default=None)
    if good and weak:
        if good[0] < CLOSEST_VOLUMES * weak[0]:
            return 0.0
        share = math.log(weak[1] / AIM) / math.log(weak[1] / good[1])
        return weak[0] * (good[0] / weak[0]) ** min(max(share, 0.2), 0.8)
    volume, use = good or weak
    if good and volume <= least:
        return 0.0
    # The preserved bodies have to stay, so only the rest of the material changes.
    designed = max(volume - least, 0.1 * volume)
    change = (use / AIM) ** (1.0 / _effect(trials, least))
    return min(1.0, max(least, volume + designed * (min(max(change, LARGEST_CUT), LARGEST_GAIN) - 1.0)))


def _effect(trials: list[tuple[float, float]], least: float) -> float:
    """How the use of the limits followed the last gain of material: 1 in step with it, 0 not at all."""
    if len(trials) < 2 or trials[-1][1] <= 1.0 or trials[-1][0] <= trials[-2][0] or trials[-2][0] <= least:
        return 1.0
    gain = math.log((trials[-1][0] - least) / (trials[-2][0] - least))
    return min(max(math.log(trials[-2][1] / trials[-1][1]) / gain, LEAST_EFFECT), 1.0)
