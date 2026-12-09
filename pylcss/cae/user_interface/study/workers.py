# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Background threads: solve a study, build part geometry, generate meshes."""

from __future__ import annotations

import logging
import traceback
from functools import partial
from typing import Any, Callable

from PySide6 import QtCore

from pylcss.cae.studies.runner import GeometryCache, StudyCancelled, run_study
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
                 *, input_file_dir: str | None = None, solved_result: Any = None) -> None:
        super().__init__(parent)
        self.study = study
        self.cache = cache
        # Write the solver input to this folder instead of solving.
        self.input_file_dir = input_file_dir
        # A TopOpt solver result: rebuild its result geometry without optimizing.
        self.solved_result = solved_result

    def run(self) -> None:
        def progress(info, density, step, total):
            self.progress.emit(info, density, int(step or 0), int(total or 0))

        try:
            settings_runner = None
            if self.study.kind == "lattice":
                # Building the cells is long native work; it runs in the CAD
                # worker process so the interface stays responsive.
                from pylcss.cae.user_interface.cad.execution_workers import run_lattice_infill_job

                settings_runner = run_lattice_infill_job
            elif self.study.kind == "topopt":
                # Run SIMP optimization and surface recovery in an isolated
                # subprocess so Numba/OCCT/pyMOTO never contend on the GUI GIL
                # and Stop terminates the solve cleanly on a separate CPU pool.
                from pylcss.cae.user_interface.cad.execution_workers import run_topopt_job

                settings_runner = run_topopt_job
                if self.solved_result is not None:
                    settings_runner = partial(run_topopt_job, solved_result=self.solved_result)
            elif self.study.kind in {"shape_opt", "size_opt"}:
                # Run Nevergrad optimization, mesh morphing, and CalculiX evaluations
                # in an isolated OS worker process so the GUI stays responsive.
                from pylcss.cae.user_interface.cad.execution_workers import run_shape_opt_job

                settings_runner = run_shape_opt_job
            result = run_study(
                self.study,
                progress_callback=progress,
                cancel_callback=self.isInterruptionRequested,
                cache=self.cache,
                settings_runner=settings_runner,
                input_file_dir=self.input_file_dir,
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
        if self.isInterruptionRequested():
            self.cancelled.emit()
            return
        self.succeeded.emit(result)


class TaskWorker(QtCore.QThread):
    """Runs one callable off the GUI thread (geometry builds, meshing)."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, task: Callable[[], Any], parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            value = self._task()
        except Exception as exc:
            if not isinstance(exc, StudyError):
                logger.error("Background task failed:\n%s", traceback.format_exc())
            self.failed.emit(_message(exc))
            return
        self.succeeded.emit(value)
