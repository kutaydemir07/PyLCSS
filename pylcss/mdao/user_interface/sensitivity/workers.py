# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Background work of the Sensitivity page."""

from __future__ import annotations

import logging
import time

import numpy as np
from PySide6 import QtCore

from pylcss.mdao.batch import batch_evaluator_for
from pylcss.mdao.sensitivity import Analysis, Study, analyze

__all__ = ["AnalysisWorker", "TimingWorker"]

logger = logging.getLogger(__name__)

_TIMED_DESIGNS = 256
_LONG_EVALUATION = 30.0  # seconds after which what the first evaluation loads does not matter
_REPORT_SECONDS = 0.1


class TimingWorker(QtCore.QThread):
    """Measure the seconds per evaluation the way an analysis runs the model."""

    timed = QtCore.Signal(float)

    def __init__(self, study: Study) -> None:
        super().__init__()
        self._study = study
        self._random = np.random.default_rng(0)

    def run(self) -> None:
        try:
            seconds = self._seconds_per_evaluation(1)
            # Timing a whole array is only affordable for a quick model.
            if seconds * _TIMED_DESIGNS < 1.0:
                seconds = self._seconds_per_evaluation(_TIMED_DESIGNS)
            elif seconds < _LONG_EVALUATION and not self.isInterruptionRequested():
                seconds = min(seconds, self._seconds_per_evaluation(1))  # the first one also loads the solver
            self.timed.emit(seconds)
        except Exception:
            logger.debug("Could not time the system model.", exc_info=True)

    def _seconds_per_evaluation(self, count: int) -> float:
        study = self._study
        probability = self._random.random((len(study.inputs), count))
        inputs = {item.name: item.values(row) for item, row in zip(study.inputs, probability)}
        started = time.perf_counter()
        batch_evaluator_for(study.model).evaluate({**inputs, **study.constants}, list(study.units), count)
        return (time.perf_counter() - started) / count


class AnalysisWorker(QtCore.QThread):
    """Run one analysis; ``analysis`` or ``error`` holds the outcome once it has finished."""

    progress = QtCore.Signal(int, int)  # evaluations so far and probably needed
    shown = QtCore.Signal(object)  # an analysis that is not accurate enough yet

    def __init__(self, study: Study, earlier: Analysis | None, key: tuple | None) -> None:
        super().__init__()
        self.key = key  # of the page, for the problem that the study belongs to
        self._study = study
        self._earlier = earlier
        self._reported = 0.0
        self.analysis: Analysis | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.analysis = analyze(
                self._study, earlier=self._earlier, should_stop=self.isInterruptionRequested,
                progress=self._report, show=self.shown.emit,
            )
        except Exception as exc:
            logger.exception("The sensitivity analysis failed.")
            self.error = str(exc) or type(exc).__name__

    def _report(self, done: int, total: int) -> None:
        now = time.perf_counter()
        if done == total or now - self._reported >= _REPORT_SECONDS:
            self._reported = now
            self.progress.emit(done, total)
