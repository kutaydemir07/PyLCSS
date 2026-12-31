# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The saved times of a transient run, read from the case folder ahead of the player."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore

from pylcss.cae.solver_backends.openfoam.flow_field import FlowField
from pylcss.cae.studies.cfd import solution_at

__all__ = ["FlowTimes"]

_MOST_VALUES = 40_000_000  # points times saved times that are kept in memory


class _Reader(QtCore.QThread):
    loaded = QtCore.Signal(float, object)

    def __init__(self, payload: dict[str, Any], times: list[float], parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._payload, self._times = payload, times

    def run(self) -> None:
        for time in self._times:
            if self.isInterruptionRequested():
                return
            try:
                self.loaded.emit(time, FlowField(self._payload, solution_at(self._payload, time)))
            except Exception:  # said when the user asks for this time
                return


class FlowTimes(QtCore.QObject):
    """The flow at each saved time. The first look at a time reads it, unless it was read ahead."""

    def __init__(self, flow: FlowField, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.payload, self.times = flow.payload, [float(time) for time in flow.payload["times"]]
        self._flows = {self._key(flow.time): flow}
        self._keeps = flow.grid.GetNumberOfPoints() * len(self.times) <= _MOST_VALUES
        self._reader: _Reader | None = None

    @staticmethod
    def _key(time: float) -> str:
        return f"{time:.9g}"

    def read_ahead(self) -> None:
        missing = [time for time in self.times if self._key(time) not in self._flows]
        if self._keeps and missing and self._reader is None:
            self._reader = _Reader(self.payload, missing, self)
            self._reader.loaded.connect(lambda time, flow: self._flows.setdefault(self._key(time), flow))
            self._reader.start(QtCore.QThread.Priority.LowPriority)

    def at(self, time: float) -> FlowField:
        """Raises a StudyError when the case folder is gone."""
        found = self._flows.get(self._key(time))
        if found is None:
            found = FlowField(self.payload, solution_at(self.payload, time))
            if self._keeps:
                self._flows[self._key(time)] = found
        return found

    def stop(self) -> None:
        """End reading ahead."""
        if self._reader is not None:
            self._reader.requestInterruption()
            self._reader.wait()
            self._reader = None
