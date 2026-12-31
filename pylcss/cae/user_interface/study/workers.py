# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Background threads: solve a study, build part geometry, generate meshes."""

from __future__ import annotations

import logging
import traceback
from functools import partial
from typing import Any, Callable

from PySide6 import QtCore

from pylcss.cae.studies.geometry_cache import GeometryCache
from pylcss.cae.studies.run_control import StudyCancelled
from pylcss.cae.studies.runner import run_study
from pylcss.cae.studies.settings import StudyError

logger = logging.getLogger(__name__)


def _message(exc: BaseException) -> str:
    if isinstance(exc, StudyError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


class StudyRunWorker(QtCore.QThread):
    """Runs one study; reports stages and topology iterations while it solves."""

    progress = QtCore.Signal(object, object, int, int)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, study, cache: GeometryCache, parent: QtCore.QObject | None = None,
                 *, input_file_dir: str | None = None, solved_result: Any = None, mesh_only: bool = False) -> None:
        super().__init__(parent)
        self.study = study
        self.cache = cache
        # Write the solver input to this folder instead of solving.
        self.input_file_dir = input_file_dir
        # A TopOpt solver result: rebuild its result geometry without optimizing.
        self.solved_result = solved_result
        self.mesh_only = mesh_only  # of a CFD study
        self._has_flow = False  # the CFD solver has values that can be kept
        # Stopped with its design kept; see finish_early.
        self.keep_design = False

    def finish_early(self) -> bool:
        """Stop, keeping the last design of a topology optimization, the best one of a shape or size optimization
        or the flow that a CFD run has reached.

        Other studies end without a result, and so does a second request.
        Returns whether a result is kept.
        """
        can_keep = self._has_flow if self.study.kind == "cfd" else (
            self.study.kind in {"topopt", "generative", "shape_opt", "size_opt"} and self.solved_result is None)
        self.keep_design = can_keep and not self.isInterruptionRequested()
        self.requestInterruption()
        return self.keep_design

    def stop(self) -> None:
        """End the run at once, without a result."""
        self.keep_design = False
        self.requestInterruption()

    def run(self) -> None:
        def progress(info, density, step, total):
            if isinstance(info, dict) and info.get("flow"):
                self._has_flow = info["flow"]["now"] > 0
            self.progress.emit(info, density, int(step or 0), int(total or 0))

        try:
            settings_runner = None
            cancelled = self.isInterruptionRequested
            if self.study.kind == "cfd":
                # OpenFOAM ends after the current step when the flow is kept.
                cancelled = lambda: self.isInterruptionRequested() and not self.keep_design  # noqa: E731
            if self.study.kind == "lattice":
                # Building the cells takes long, so it runs in the CAD process.
                from pylcss.cae.background.optimization_jobs import run_lattice_infill

                settings_runner = run_lattice_infill
            elif self.study.kind == "topopt":
                # The optimization runs in a separate process, so the window stays responsive and
                # Stop works at once.
                from pylcss.cae.background.optimization_jobs import run_topology_optimization

                settings_runner = partial(run_topology_optimization, keep_design=lambda: self.keep_design)
                if self.solved_result is not None:
                    settings_runner = partial(run_topology_optimization, solved_result=self.solved_result)
            elif self.study.kind in {"shape_opt", "size_opt"}:
                # The optimization runs in a separate process, so the window stays responsive.
                from pylcss.cae.background.optimization_jobs import run_shape_or_size_optimization

                settings_runner = partial(run_shape_or_size_optimization, keep_design=lambda: self.keep_design)
            result = run_study(
                self.study,
                progress_callback=progress,
                cancel_callback=cancelled,
                cache=self.cache,
                settings_runner=settings_runner,
                input_file_dir=self.input_file_dir,
                finish_callback=lambda: self.keep_design,
                mesh_only=self.mesh_only,
            )
        except StudyCancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # reported to the user, logged with its trace
            if self.isInterruptionRequested():
                self.cancelled.emit()
                return
            if not isinstance(exc, StudyError):
                logger.error("Study failed:\n%s", traceback.format_exc())
            self.failed.emit(_message(exc))
            return
        if self.isInterruptionRequested() and not self.keep_design:
            self.cancelled.emit()
            return
        self.succeeded.emit(result)


class TaskWorker(QtCore.QThread):
    """Runs one function in the background, such as building a part or a mesh."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, task: Callable[[], Any], parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            value = self._task()
        except StudyCancelled:
            self.failed.emit("Stopped.")
            return
        except Exception as exc:
            if not isinstance(exc, StudyError):
                logger.error("Background task failed:\n%s", traceback.format_exc())
            self.failed.emit(_message(exc))
            return
        self.succeeded.emit(value)
