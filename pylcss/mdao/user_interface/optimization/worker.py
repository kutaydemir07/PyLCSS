# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run an optimization in a background thread."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

from PySide6 import QtCore

from pylcss.mdao.optimization import OptimizationRun, Problem, Settings
from pylcss.mdao.optimization.evaluator import ModelFunction

logger = logging.getLogger(__name__)

_REPORT_INTERVAL = 0.2  # seconds


class OptimizationWorker(QtCore.QThread):
    """``progress`` carries every design of the search, in groups for fast models."""

    progress = QtCore.Signal(list)
    status = QtCore.Signal(str)
    finished = QtCore.Signal(object)
    error = QtCore.Signal(str)

    def __init__(
        self, model: ModelFunction, problem: Problem, settings: Settings, start: Sequence[float]
    ) -> None:
        super().__init__()
        self._run = OptimizationRun(
            model, problem, settings, start, self._report, self.status.emit
        )
        self._waiting: list[dict[str, Any]] = []
        self._last_report = 0.0

    @property
    def evaluations(self) -> int:
        return self._run.evaluations

    @property
    def improved_surrogates(self) -> dict[str, Any]:
        return self._run.improved_surrogates

    def run(self) -> None:
        try:
            result = self._run.solve()
        except Exception as exc:
            logger.exception("The optimization failed.")
            self.error.emit(str(exc))
        else:
            self.finished.emit(result)

    def _report(self, data: dict[str, Any], final: bool) -> None:
        self._waiting.append(data)
        now = time.monotonic()
        if final or now - self._last_report >= _REPORT_INTERVAL:
            self._last_report = now
            self.progress.emit(self._waiting)
            self._waiting = []

    def stop(self) -> None:
        """Ask the optimization to stop; the thread ends by itself."""
        self._run.stop()


__all__ = ["OptimizationWorker"]
