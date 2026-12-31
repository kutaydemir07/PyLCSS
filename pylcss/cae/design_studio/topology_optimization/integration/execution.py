# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run a topology optimization study."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..optimization.results import TopologyOptVoxelResult
from ..optimization.voxel_solver import TopologyOptVoxelSolver
from .execution_output import course_of_run, topology_output
from .execution_setup import PreparedTopologyStudy, prepare_topology_study
from .geometry_mapping import bounds_payload
from .live_outline import design_outline, share_near

logger = logging.getLogger(__name__)

# progress(result or state, field, step, number of steps)
ProgressCallback = Callable[[dict[str, Any], np.ndarray | None, int, int], None]
CancelCallback = Callable[[], bool]

# Shortest time in seconds between two pictures of the design while a study runs
OUTLINE_INTERVAL = 1.0


class _Progress:
    """Sends the state of a run to the interface. An error there does not stop the run."""

    def __init__(self, study: PreparedTopologyStudy,
                 callback: ProgressCallback | None) -> None:
        self.study, self.callback = study, callback
        self.steps = study.problem.max_iter
        self.next_outline = 0.0

    def _send(self, content: dict[str, Any], step: int, steps: int) -> None:
        if self.callback is None:
            return
        try:
            self.callback(content, None, step, steps)
        except Exception:
            logger.debug("The progress of the topology optimization could not be shown.", exc_info=True)

    def iteration(self, step: int, result: TopologyOptVoxelResult, field: np.ndarray, share: float) -> None:
        """Send the course of the run after an iteration, and now and then the design."""
        self._send({"status_only": True, "topology_run": course_of_run(self.study.problem, result)},
                   step - 1, self.steps)
        started = time.perf_counter()
        if self.callback is None or started < self.next_outline:
            return
        solid = self.study.problem.passive_solid_mask if self.study.non_design_shapes else None
        vertices, faces = design_outline(field, self.study.problem.design_domain, share, self.study.bounds, solid)
        surface = {"vertices": vertices, "faces": faces}
        if solid is not None:
            surface["non_design"] = share_near(solid, vertices, self.study.bounds)
        self._send({"type": "topopt_voxel", "_preview": True, "visualization_mode": "Surface",
                    "recovered_shape": surface,
                    "bounds": bounds_payload(self.study.bounds)}, step - 1, self.steps)
        finished = time.perf_counter()
        self.next_outline = finished + max(OUTLINE_INTERVAL, 10.0 * (finished - started))

    def stage(self, label: str) -> None:
        self._send({"status_only": True, "stage": label}, 0, 0)


class _TopologyExecutionMixin:
    """Run the topology study."""

    def run(
        self,
        progress_callback: ProgressCallback | None = None,
        cancel_callback: CancelCallback | None = None,
        *,
        solved_result: TopologyOptVoxelResult | None = None,
        stop_callback: CancelCallback | None = None,
    ) -> dict[str, Any] | None:
        """Optimize the part and recover its geometry; None after an error or a cancellation.

        *solved_result*, the ``solver_result`` of an earlier output of these same settings, skips
        the optimization: only the geometry is made again, for example at a new retained threshold.

        *cancel_callback* ends the run without a result. *stop_callback* ends only the optimization:
        its last design is recovered and the output is marked as stopped.
        """
        self.clear_error()
        study = prepare_topology_study(self)
        if study is None:
            return None
        progress = _Progress(study, progress_callback)

        def cancelled() -> bool:
            return cancel_callback is not None and cancel_callback()

        result = solved_result
        if result is None:
            result = self._optimize(study, progress, cancelled, stop_callback)
            if result is None or cancelled():
                return None
        elif np.shape(result.density) != study.problem.shape:
            self.set_error("The solved densities do not match these settings. Run the study again.")
            return None
        logger.info("Topology optimization: %s", result.message)

        progress.stage("Building the geometry of the last design" if result.stopped else "Building the geometry")
        started = time.perf_counter()
        output = topology_output(self, study, result, progress.stage)
        output["timing"] = {"optimization_s": result.solve_time_s,
                            "recovery_s": time.perf_counter() - started}
        return output

    def _optimize(self, study: PreparedTopologyStudy, progress: _Progress, cancelled: CancelCallback,
                  stop_callback: CancelCallback | None) -> TopologyOptVoxelResult | None:
        problem = study.problem

        def stop_requested() -> bool:
            return cancelled() or (stop_callback is not None and stop_callback())

        solver = TopologyOptVoxelSolver(problem, stop_callback=stop_requested)
        started = time.perf_counter()
        try:
            result = solver.run(callback=progress.iteration)
        except InterruptedError:
            return None
        except Exception as exc:
            logger.exception("Topology optimization: solver error")
            self.set_error(str(exc))
            return None
        if result.stopped and (stop_callback is None or result.n_iter == 0):
            return None
        result.solve_time_s = time.perf_counter() - started
        return result
