# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How an analysis page tells the window about its run and its state."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr

__all__ = ["MODEL_NOT_STARTED", "RunControl", "StepStatus", "duration_text", "slow_run_text"]

MODEL_NOT_STARTED = tr("The model has not been started yet.")

_SURROGATES = "surrogates"  # the page of the window
_LONG_RUN = 300.0  # seconds that nobody waits without having been warned


def duration_text(seconds: float) -> str:
    if seconds < 1:
        return tr("under 1 s")
    if seconds < 90:
        return tr("{count:.0f} s", count=seconds)
    if seconds < 5400:
        return tr("{count:.0f} min", count=seconds / 60)
    if seconds < 172_800:
        return tr("{count:.1f} h", count=seconds / 3600)
    return tr("{count:.0f} days", count=seconds / 86_400)


def slow_run_text(seconds: float, evaluations: int) -> str:
    """The warning before a long run, with a link to the Surrogates page; empty for a short one.

    *seconds* is the time of one evaluation.
    """
    total = seconds * evaluations
    if total <= _LONG_RUN:
        return ""
    return tr(
        "This run may take {total}, because one evaluation takes {time}. A surrogate is faster.",
        total=duration_text(total), time=tr("{seconds:.2g} s", seconds=seconds),
    ) + f' <a href="{_SURROGATES}">' + tr("Open Surrogates") + "</a>"


class StepStatus(NamedTuple):
    """One line of the step list."""

    state: str  # todo, running, done or attention
    summary: str


class RunControl(QtCore.QObject):
    """The run of one page: a start action, a stop action and one line of progress.

    A page owns one of these. The window shows the actions as its Run and Stop
    buttons and the progress beside them, so every analysis starts at one place.
    """

    changed = QtCore.Signal()

    def __init__(self, page: QtWidgets.QWidget, text: str, tip: str,
                 start: Callable[[], None], stop: Callable[[], None]) -> None:
        super().__init__(page)
        self.tip = tip
        self.run_action = QtGui.QAction(text, page)
        self.run_action.triggered.connect(lambda _checked=False: start())
        self.stop_action = QtGui.QAction(tr("Stop"), page)
        self.stop_action.setEnabled(False)
        self.stop_action.triggered.connect(lambda _checked=False: stop())
        self.blocker = ""
        self.needs_model = False
        self.text = ""
        self.value: int | None = None
        self.maximum: int | None = None
        self.set_blocker("")

    # -- whether a run can start -------------------------------------------------
    def set_blocker(self, reason: str, *, needs_model: bool = False) -> None:
        """Say why no run can start, or "" if one can.

        ``needs_model`` tells the window that starting the model solves it.
        """
        self.blocker, self.needs_model = reason, needs_model
        self.run_action.setEnabled(not reason)
        self.run_action.setToolTip(reason or self.tip)
        self.run_action.setStatusTip(reason or self.tip)
        self.changed.emit()

    @property
    def hint(self) -> str:
        """What the page itself has to say; the window explains a missing model."""
        return "" if self.needs_model or self.running else self.blocker

    # -- progress ----------------------------------------------------------------
    @property
    def running(self) -> bool:
        return bool(self.text)

    def report(self, text: str, value: int | None = None, maximum: int | None = None) -> None:
        """Start or continue the line of progress; without a value it only moves."""
        self.text, self.value, self.maximum = text or tr("Running\u2026"), value, maximum
        self.stop_action.setEnabled(True)
        self.changed.emit()

    def stopping(self, text: str = "") -> None:
        """The stop was requested; the current step still has to finish."""
        self.text, self.value, self.maximum = text or tr("Stopping\u2026"), None, None
        self.stop_action.setEnabled(False)
        self.changed.emit()

    def finish(self) -> None:
        """Remove the line of progress."""
        self.text, self.value, self.maximum = "", None, None
        self.stop_action.setEnabled(False)
        self.changed.emit()
