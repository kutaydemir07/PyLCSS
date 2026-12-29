# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Work of the Surrogates page that runs beside the window."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

from PySide6 import QtCore

__all__ = ["BackgroundTask"]

logger = logging.getLogger(__name__)


class BackgroundTask(QtCore.QThread):
    """Run ``work`` in a thread; it gets this object to report and to ask for a stop."""

    progress = QtCore.Signal(int, str)  # in percent
    loss = QtCore.Signal(dict)
    done = QtCore.Signal(object, str)  # the result, or None and an error

    def __init__(self, work: Callable[[BackgroundTask], Any]) -> None:
        super().__init__()
        self._work = work
        self.stop_flag = False

    def stopped(self) -> bool:
        return self.stop_flag

    def run(self) -> None:
        try:
            result = self._work(self)
        except Exception as exc:
            if not self.stop_flag:
                logger.exception("The work on the surrogate failed.")
            self.done.emit(None, str(exc))
        else:
            self.done.emit(result, "")
