# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Calculates the designs of a study, several at the same time, and reports how far each of them is."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any

import psutil

from pylcss.cae.background.inherited_bodies import with_bodies
from pylcss.cae.background.job_process import JobCancelled, OwnProcess
from pylcss.cae.background.runner import run_job

from ..condition_payloads import ConditionPayloads
from ..load_factors import loads_of_case
from ..run_control import CancelCallback, ProgressCallback, StudyCancelled, stage
from ..settings import StudyError
from ..study_result import StudyResult
from .bodies import assemble, check_obstacles_on_grid, design_part
from .comparison import compare, summary_row
from .plan import Design, design_list
from .settings import MOST_PARALLEL_DESIGNS

if TYPE_CHECKING:
    from ..geometry_cache import GeometryCache
    from ..model import Study

# More threads than this hardly make one design faster.
_CORES_PER_DESIGN = 4
_MOST_AUTOMATIC = 6
# Memory of the program of a design without its grid, and the share of the free memory for all designs
_PROGRAM_MEMORY = 1.5 * 1024**3
_MEMORY_SHARE = 0.7
# A part with up to this many elements in its thinnest side counts as a plate. Whole elements in its thickness may
# take this many times the elements of the resolution.
_PLATE_LAYERS, _MORE_ELEMENTS = 12, 1.5

WAITING, RUNNING, FINISHED, FAILED, STOPPED = ("Waiting", "Running", "Finished", "Failed", "Stopped")


@dataclass
class DesignState:
    """How far one design is. The rows of a running study show these values."""

    name: str
    design: Design
    fingerprint: str
    state: str = WAITING
    stage: str = ""
    iteration: int = 0
    iterations: int = 0
    # Mass in g of the shape so far, and the course of its optimization
    mass: float | None = None
    course: dict[str, Any] | None = None
    # Surface of the shape so far
    outline: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    error: str = ""
    started: float = field(default=0.0, repr=False)

    @property
    def done(self) -> bool:
        return self.state in {FINISHED, FAILED, STOPPED}


# -- setup --------------------------------------------------------------------------------
def design_mesh(settings: Any, bounds: Any) -> Any:
    """The elements of all designs. An automatic size puts whole elements into the thickness of a plate.

    Otherwise a plate of 6.9 elements would be calculated with the thickness of 6, and its designs get too heavy.
    """
    from pylcss.cae.design_studio.topology_optimization.integration.execution_setup import plan_topology_voxel_mesh

    mesh = plan_topology_voxel_mesh(settings, bounds)
    thickness = float(min(mesh.source_bounds[1] - mesh.source_bounds[0]))
    layers = thickness / mesh.pitch
    if float(settings.get_property("voxel_size") or 0.0) or mesh.limited_by_memory or layers > _PLATE_LAYERS:
        return mesh
    # The equation solver needs a multiple of four.
    fitted = plan_topology_voxel_mesh(settings, bounds, thickness / (4 * math.ceil(layers / 4 - 1e-9)))
    return fitted if fitted.elements <= _MORE_ELEMENTS * mesh.elements else mesh


@dataclass(frozen=True)
class Setup:
    """What all designs share."""

    values: dict[str, Any]
    inputs: dict[str, Any]
    # Volume of the design space with its preserved bodies in mm³
    volume: float
    grid: tuple[int, int, int]
    # The corners of the grid as "min" and "max"
    bounds: dict[str, list[float]]


def prepare(study: Study, cache: GeometryCache) -> Setup:
    """Build the design space and resolve the supports and loads."""
    from pylcss.cae.design_studio.topology_optimization.integration.geometry_mapping import (
        design_domain_volume, mesh_bounds,
    )

    settings = study.solver
    part = design_part(study)
    payloads = ConditionPayloads(study, cache)
    loads = payloads.loads()
    inputs: dict[str, Any] = {
        "design_domain": cache.shape(part), "supports": payloads.supports(),
        "loads": [record for records in loads.values() for record in records]}
    if study.load_cases:
        inputs["load_cases"] = [{"name": case.name, "loads": loads_of_case(case, loads), "weight": case.weight}
                                for case in study.load_cases]
    bodies = assemble(study, cache)
    body = inputs["design_domain"] if bodies is None else bodies["body"]
    mesh = design_mesh(settings, mesh_bounds(body))
    if mesh.resource_error():
        raise StudyError(mesh.resource_error())
    if bodies is not None:
        check_obstacles_on_grid(bodies, mesh.bounds, mesh.shape)
        inputs["design_bodies"] = {name: bodies[name] for name in ("body", "preserved", "preserved_names")}
    settings.inputs = inputs
    corners = {name: [float(value) for value in corner] for name, corner in zip(("min", "max"), mesh.bounds)}
    # The free memory changes while designs run. All of them get the elements that were planned now.
    values = {**settings.topology_values(), "voxel_size": mesh.pitch}
    return Setup(values, inputs, design_domain_volume(body), mesh.shape, corners)


def job_input(setup: Setup, design: Design) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings and inputs of the topology optimization of one design."""
    from pylcss.cae.design_studio.topology_optimization.optimization.size_control import FIRST_VOLUME, DesignLimits

    values = {**setup.values, **design.choice.values}
    inputs = {**setup.inputs, "material": design.material, "manufacturing": design.choice.manufacturing}
    if design.target is None:
        values["volfrac"] = FIRST_VOLUME
        inputs["design_limits"] = DesignLimits(
            design.material["yield_strength"] / float(values["validation_yield_safety_factor"]),
            float(values["validation_displacement_limit_mm"] or 0.0))
        return values, inputs
    share = design.share_of(setup.volume)
    if share >= 1.0:
        full = setup.volume * design.material["rho"] * 1e6
        raise StudyError(f"The full design space weighs {full:,.0f} g in {design.material['name']}. Allow less mass.")
    values["volfrac"] = share
    return values, inputs


def designs_at_once(settings: Any, grid: tuple[int, int, int], count: int) -> int:
    """How many designs run at the same time."""
    from pylcss.cae.design_studio.topology_optimization.configuration.voxel_meshing import estimated_voxel_memory_bytes

    wanted = int(settings.get_property("parallel_designs") or 0)
    if wanted <= 0:
        cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        memory = _MEMORY_SHARE * psutil.virtual_memory().available / (_PROGRAM_MEMORY + estimated_voxel_memory_bytes(grid))
        wanted = min(_MOST_AUTOMATIC, cores // _CORES_PER_DESIGN, int(memory))
    return max(1, min(wanted, MOST_PARALLEL_DESIGNS, count))


# -- run ----------------------------------------------------------------------------------
class Exploration:
    """Runs the designs of a study in several processes. Threads wait for them and pass on their reports."""

    def __init__(self, setup: Setup, states: list[DesignState], at_once: int) -> None:
        self.setup, self.states, self.at_once = setup, states, at_once
        # A thread barrier on every short voxel sweep costs more than the work on a small grid.
        cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        cells = setup.grid[0] * setup.grid[1] * setup.grid[2]
        # CalculiX selects its thread count independently of the voxel solver.
        self.analysis_threads = max(1, cores // at_once)
        self.threads = max(1, min(_CORES_PER_DESIGN, self.analysis_threads, cells // 12000))
        self._waiting = [state for state in states if not state.done]
        self._changed: SimpleQueue[DesignState] = SimpleQueue()
        self._lock = threading.Lock()
        # After "end" the running designs finish with the shape that they have, after "kill" without one.
        self._end = self._kill = False

    def run(self, report: Callable[[DesignState], None], cancelled: Callable[[], bool],
            finish: Callable[[], bool]) -> None:
        """Calculate all designs. Returns after a request to finish, and raises StudyCancelled after a stop."""
        workers = [threading.Thread(target=self._work, name=f"design-{number}", daemon=True)
                   for number in range(self.at_once)]
        for worker in workers:
            worker.start()
        try:
            while any(worker.is_alive() for worker in workers) or not self._changed.empty():
                if finish():
                    self._finish_early()
                elif cancelled():
                    raise StudyCancelled()
                try:
                    report(self._changed.get(timeout=0.1))
                except Empty:
                    pass
        finally:
            self._kill = True
            for worker in workers:
                worker.join()

    def _finish_early(self) -> None:
        """Keep the finished designs. The running ones end at once, or with their last shape if there is no other."""
        self._end = True
        if any(state.state == FINISHED for state in self.states):
            self._kill = True

    def _next(self) -> DesignState | None:
        with self._lock:
            if self._end or self._kill or not self._waiting:
                return None
            return self._waiting.pop(0)

    def _work(self) -> None:
        process = OwnProcess(self.threads)
        try:
            while (state := self._next()) is not None:
                self._calculate(state, process)
                self._changed.put(state)
        finally:
            process.close()

    def _calculate(self, state: DesignState, process: OwnProcess) -> None:
        from .job import make_design

        state.state, state.stage, state.started = RUNNING, "Preparing", time.perf_counter()
        self._changed.put(state)

        def follow(info: dict[str, Any], _field: Any, step: int, total: int) -> None:
            self._follow(state, info, step, total)

        try:
            values, inputs = job_input(self.setup, state.design)
            if self.at_once > 1:
                inputs["analysis_threads"] = self.analysis_threads
            transfer = run_job(
                make_design, values, inputs, state.design.choice, progress_callback=follow,
                # A design without its first iteration has no shape to finish with.
                cancel_callback=lambda: self._kill or (self._end and not state.iteration),
                stop_callback=lambda: self._end, own_process=process)
        except JobCancelled:
            state.state = STOPPED
        except Exception as exc:  # one design that fails does not end the others
            state.state, state.error = FAILED, str(exc)
        else:
            if transfer is None:
                state.state = STOPPED
                return
            state.output = with_bodies(transfer["output"], {"design_domain": inputs["design_domain"]})
            state.output["elapsed_s"] = time.perf_counter() - state.started
            state.state = FINISHED
        finally:
            state.stage, state.outline = "", None

    def _follow(self, state: DesignState, info: dict[str, Any], step: int, total: int) -> None:
        if info.get("_preview"):
            state.outline = info["recovered_shape"]
        elif course := info.get("topology_run"):
            state.stage, state.course = "Optimizing", course
            state.iteration, state.iterations = course["iterations"], course["max_iterations"]
            if course["volume_history"]:
                state.mass = course["volume_history"][-1] * self.setup.volume * state.design.material["rho"] * 1e6
        elif info.get("stage"):
            state.stage = str(info["stage"])
        self._changed.put(state)


def explore(study: Study, cache: GeometryCache, progress: ProgressCallback | None, cancelled: CancelCallback | None,
            finish: CancelCallback | None) -> StudyResult:
    """Calculate the designs of the study that are not known yet, and compare all of them."""
    settings = study.solver
    stage(progress, "Preparing the design space")
    setup = prepare(study, cache)
    designs = design_list(study)
    states = []
    for number, design in enumerate(designs, 1):
        state = DesignState(f"Design {number}", design, design.fingerprint(study))
        known = settings.finished.get(state.fingerprint)
        if known is not None and _reusable(known):
            state.state, state.output = FINISHED, dict(known)
            _summarize(settings, state)
        states.append(state)
    missing = [state for state in states if not state.done]

    def report(state: DesignState) -> None:
        if state.state == FINISHED:
            _summarize(settings, state)
            if _reusable(state.output):
                settings.finished[state.fingerprint] = state.output
        if progress is not None:
            progress({"designs": states, "changed": state, "bounds": setup.bounds}, None,
                     sum(one.done for one in states), len(states))

    if missing:
        compare({state.name: state.output for state in states if state.output is not None})
        report(missing[0])
        at_once = designs_at_once(settings, setup.grid, len(missing))
        Exploration(setup, states, at_once).run(report, cancelled or (lambda: False), finish or (lambda: False))
    return _result(study, states)


def _summarize(settings: Any, state: DesignState) -> None:
    """Add the row with the values of a finished design to its output."""
    output = state.output
    earlier = output.get("design") or {}
    if earlier.get("name") == state.name and output.get("design_material") is state.design.material:
        return
    output["design_material"] = state.design.material
    output["design"] = summary_row(settings, state.name, state.design, output)
    output["design"].update(fingerprint=state.fingerprint, favorite=earlier.get("favorite", False))


def _reusable(output: dict[str, Any]) -> bool:
    """A failed analysis must be retried after the user fixes the solver or the mesh."""
    from .job import usable_analysis

    return not output.get("stopped") and usable_analysis(output)


def remember(settings: Any, result: StudyResult | None) -> None:
    """Keep the designs of a loaded *result*, so that the next run does not calculate them again."""
    for output in () if result is None else result.results.values():
        fingerprint = (output.get("design") or {}).get("fingerprint")
        if fingerprint and _reusable(output):
            settings.finished[fingerprint] = output


def _result(study: Study, states: list[DesignState]) -> StudyResult:
    result = StudyResult(study.kind)
    failed = [state for state in states if state.state == FAILED]
    missing = [state for state in states if state.output is None]
    for state in states:
        if state.output is not None:
            result.results[state.name] = state.output
    if not result.results:
        if not failed:
            raise StudyCancelled()
        raise StudyError("\n".join(dict.fromkeys(state.error for state in failed)))
    compare(result.results)
    result.primary["missing_designs"] = [
        {"name": state.name, "material": state.design.material["name"], "method": state.design.choice.method,
         "directions": list(state.design.choice.directions), "target": state.design.target, "unit": state.design.unit,
         "state": FAILED if state in failed else STOPPED, "error": state.error} for state in missing]
    return result


__all__ = ["DesignState", "Exploration", "Setup", "design_mesh", "designs_at_once", "explore", "job_input", "prepare", "remember"]
