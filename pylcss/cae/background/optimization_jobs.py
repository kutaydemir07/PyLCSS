# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Jobs of the optimizations and the lattices."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .inherited_bodies import body_paths, with_bodies, with_references
from .job_files import PREVIEW
from .runner import JobCancelled, ProgressCallback, Question, run_job

# What the lattice cells are made from. The other entries of an optimized result can be large.
_LATTICE_INPUTS = frozenset({
    "type", "density", "recovery_density", "bounds", "recovery_cutoff", "density_cutoff", "passive_solid_mask",
    "passive_regions", "cad_shape", "shape", "source_cad_shape", "mass", "volume",
    "source_volume", "lattice_optimization", "lattice_loading", "density_equivalent_volume", "lattice_existence",
    "lattice_cell_density", "target_vol_frac", "verification_criteria",
})


def _never() -> bool:
    return False


def _stop_requests(cancel: Question | None, keep_design: Question) -> dict[str, Question]:
    """While *keep_design* is true, a stop only ends the search; otherwise it ends the process at once."""
    cancel = cancel or _never
    return {"cancel_callback": lambda: cancel() and not keep_design(),
            "stop_callback": lambda: cancel() and keep_design()}


def _finish(settings: Any, run: Callable[[], dict[str, Any] | None]) -> dict[str, Any] | None:
    """The output of a job, with its CAD bodies. None after a stop or an error, which *settings* then hold."""
    try:
        transfer = run()
    except JobCancelled:
        return None
    except Exception as exc:
        settings.set_error(str(exc))
        return None
    if transfer is None:
        return None
    # The run can choose settings, such as the grid; they belong to the study.
    settings.update({name: value for name, value in transfer["values"].items() if value != settings.get_property(name)})
    return with_bodies(transfer["output"], {"design_domain": settings.inputs.get("design_domain")})


def _transfer(settings: Any, output: dict[str, Any]) -> dict[str, Any]:
    paths = body_paths({"design_domain": settings.inputs.get("design_domain")})
    return {"output": with_references(output, paths, new_bodies=True), "values": settings.values()}


# -- topology optimization -----------------------------------------------------------------
def run_topology_optimization(
    settings: Any, progress_callback: ProgressCallback | None = None, cancel_callback: Question | None = None,
    *, solved_result: Any = None, keep_design: Question = _never,
) -> dict[str, Any] | None:
    """Optimize in a separate process.

    *solved_result*, the ``solver_result`` of an earlier output of the same settings, builds only the
    geometry again. A stop while *keep_design* returns True keeps the last design.
    """
    return _finish(settings, lambda: run_job(
        optimize_topology, settings.name(), settings.values(), dict(settings.inputs or {}), solved_result,
        progress_callback=progress_callback, keep_files=True,
        **_stop_requests(cancel_callback, keep_design)))


def optimize_topology(
    name: str, values: dict[str, Any], inputs: dict[str, Any], solved_result: Any = None, *,
    progress_callback: ProgressCallback, stop_callback: Question = _never,
) -> dict[str, Any] | None:
    from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import (
        TopologyOptimizationSettings,
    )

    def relay(info: dict[str, Any], _density: Any, step: int, total: int) -> None:
        progress_callback(info if info.get("status_only") else {PREVIEW: info}, None, step, total)

    settings = TopologyOptimizationSettings(name, values)
    settings.inputs = inputs
    output = settings.run(progress_callback=relay, solved_result=solved_result, stop_callback=stop_callback)
    if output is not None:
        return _transfer(settings, output)
    if stop_callback():
        return None  # stopped before the first design
    raise ValueError(settings.get_error() or "Topology optimization did not produce a result.")


# -- shape and size optimization -----------------------------------------------------------
def run_shape_or_size_optimization(
    study: Any, progress_callback: ProgressCallback | None = None, cancel_callback: Question | None = None,
    *, keep_design: Question = _never,
) -> Any:
    """Optimize in a separate process. A stop while *keep_design* returns True keeps the best design."""
    from pylcss.cae.studies.run_control import StudyCancelled

    try:
        return run_job(optimize_shape_or_size, study.to_dict(), study.project_dir, progress_callback=progress_callback,
                       own_process=True, keep_files=True, **_stop_requests(cancel_callback, keep_design))
    except JobCancelled as exc:
        raise StudyCancelled(str(exc)) from exc


def optimize_shape_or_size(
    study: dict[str, Any], project_dir: str | None, *, progress_callback: ProgressCallback,
    stop_callback: Question = _never,
) -> Any:
    from pylcss.cae.studies.geometry_cache import GeometryCache
    from pylcss.cae.studies.model import Study
    from pylcss.cae.studies.shape_optimization import run_shape_optimization

    def report(info: dict[str, Any], density: Any, step: int, total: int) -> None:
        # The trials and the best design are too large for the status file.
        progress_callback({PREVIEW: info} if "shape_opt" in info else info, density, step, total)

    return run_shape_optimization(
        Study.from_dict(study, project_dir), GeometryCache(), progress_callback=report, stop_callback=stop_callback)


# -- lattice infill ------------------------------------------------------------------------
def run_lattice_infill(
    settings: Any, progress_callback: ProgressCallback | None = None, cancel_callback: Question | None = None,
) -> dict[str, Any] | None:
    """Fill a body with a lattice in a separate process."""
    return _finish(settings, lambda: run_job(
        fill_with_lattice, settings.name(), settings.values(), settings.inputs.get("design_domain"),
        progress_callback=progress_callback, cancel_callback=cancel_callback, keep_files=True))


def fill_with_lattice(
    name: str, values: dict[str, Any], design_domain: Any, *, progress_callback: ProgressCallback,
) -> dict[str, Any]:
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import LatticeInfillSettings

    settings = LatticeInfillSettings(name, values)
    settings.inputs = {"design_domain": design_domain}
    output = settings.run(progress_callback=progress_callback)
    if output is None:
        raise ValueError(settings.get_error() or "Lattice infill did not produce a result.")
    _add_display_mesh(output)
    return _transfer(settings, output)


# -- lattice of an optimized body ----------------------------------------------------------
def run_lattice_generation(
    result: dict[str, Any], settings: dict[str, Any], *, progress_callback: ProgressCallback | None = None,
    cancel_callback: Question | None = None,
) -> dict[str, Any]:
    """Build the cells of a lattice optimization in a separate process. Returns a result of its own."""
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
        copy_containers, topology_source,
    )

    transfer = run_job(generate_lattice, lattice_job_input(result), settings,
                       progress_callback=progress_callback, cancel_callback=cancel_callback, keep_files=True)
    source = topology_source(result)
    output = {name: value for name, value in source.items() if name not in transfer["removed"]}
    output.update(with_bodies(transfer["changed"], source))
    output["topology_source"] = copy_containers(source)
    return output


def lattice_job_input(result: dict[str, Any]) -> dict[str, Any]:
    """The optimized result without the large data that the cells do not need.

    Those entries stay as None, so that the process can tell which ones no longer apply.
    """
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import topology_source

    source = topology_source(result)
    inputs = {name: value if name in _LATTICE_INPUTS else None for name, value in source.items()}
    surface = source.get("recovered_shape")
    if isinstance(surface, dict):
        inputs["recovered_shape"] = {name: surface[name] for name in ("vertices", "faces") if name in surface}
    return inputs


def generate_lattice(
    result: dict[str, Any], settings: dict[str, Any], *, progress_callback: ProgressCallback,
) -> dict[str, Any]:
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
        generate_lattice_geometry, topology_source,
    )

    source = topology_source(result)
    output = generate_lattice_geometry(result, settings, progress_callback=progress_callback)
    _add_display_mesh(output)
    changed = {name: value for name, value in output.items()
               if name != "topology_source" and (name not in source or value is not source[name])}
    return {"changed": with_references(changed, body_paths(source)), "removed": [n for n in source if n not in output]}


def _add_display_mesh(output: dict[str, Any]) -> None:
    """Add a coarser mesh for the view if the lattice has too many triangles for it."""
    from pylcss.cae.design_studio.topology_optimization.geometry.lattice_display import display_mesh

    mesh = display_mesh(output["recovered_shape"])
    if mesh is not None:
        output["lattice_preview_mesh"] = mesh


# -- check of an optimized body ------------------------------------------------------------
def run_optimized_body_analysis(
    result: dict[str, Any], material: Any, supports: Any, loads: Any, options: dict[str, Any], *,
    progress_callback: ProgressCallback | None = None, cancel_callback: Question | None = None,
) -> dict[str, Any]:
    """FEA of the finished geometry of an optimization in a separate process."""
    return run_job(analyze_optimized_body, result, material, supports, loads, options,
                   progress_callback=progress_callback, cancel_callback=cancel_callback, keep_files=True)


def analyze_optimized_body(
    result: dict[str, Any], material: Any, supports: Any, loads: Any, options: dict[str, Any], *,
    progress_callback: ProgressCallback,
) -> dict[str, Any]:
    from pylcss.cae.design_studio.topology_optimization.verification.fea_analysis import run_topopt_fea

    def stage(name: str) -> None:
        progress_callback({"stage": name}, None, 0, 0)

    return run_topopt_fea(result, material, supports, loads, progress_callback=stage, **options)
