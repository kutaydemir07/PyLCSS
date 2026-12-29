# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Keep Python's garbage collector on the GUI thread.

Automatic collection runs on whichever thread happens to allocate. In a worker
thread it can free the widgets of a closed page there, and Qt then crashes.
"""

from __future__ import annotations

import gc

from PySide6 import QtCore

__all__ = ["GuiThreadGarbageCollector"]

_INTERVAL_MS = 1000


class GuiThreadGarbageCollector(QtCore.QObject):
    """Replace automatic collection with a timer on the thread that creates this."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        gc.disable()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.collect_if_due)
        self._timer.start(_INTERVAL_MS)

    def collect_if_due(self) -> None:
        """Collect the oldest generation that is over Python's own threshold."""
        counts, thresholds = gc.get_count(), gc.get_threshold()
        for generation in (2, 1, 0):
            if counts[generation] > thresholds[generation]:
                gc.collect(generation)
                return
