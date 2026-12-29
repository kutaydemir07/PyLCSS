# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The field and part lists of a result, and the event log of the CAE workbench."""

from __future__ import annotations

import logging

from collections import deque
from datetime import datetime
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.translation import english, tr, tr_name

from .result_fields import available_result_fields, result_field_name, result_part_names, shown_field, topopt_view_mode

__all__ = ["ElidedLabel", "EventLog", "ResultsPanel"]

_FIELDS_WITHOUT_VALUES = {
    "Default View", "CAD", "Recovered Surface", "Lattice", "Manufactured Mesh", "Deformed Shape", "Deformed Animation",
}


class EventLog:
    """Collects what the user did in this session and writes it to ``pylcss.log``, which helps to
    find the cause of a problem.
    """

    def __init__(self, limit: int = 500):
        self._events = deque(maxlen=limit)

    def add_event(self, event_text):
        """Record an event and write it to the log."""
        time = datetime.now().strftime("%H:%M:%S")
        self._events.append(f"[{time}] {event_text}")
        logging.getLogger(__name__).info("[%s] %s", time, english(event_text))

    def events(self):
        """Return the retained events, oldest first."""
        return list(self._events)


class ElidedLabel(QtWidgets.QLabel):
    """Single-line label that ellipsizes rather than wrapping.

    The panel is narrow. With the text cut off, each value takes one row; the tooltip shows the full text.
    """

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self._eliding = False
        self.setWordWrap(False)
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elision()

    def full_text(self):
        """The full text."""
        return self._full_text

    def sizeHint(self):
        # Ask for the untruncated width so a row that fits is never shortened.
        return QtCore.QSize(
            self.fontMetrics().horizontalAdvance(self._full_text) + 2,
            super().sizeHint().height(),
        )

    def minimumSizeHint(self):
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_elision()

    def _apply_elision(self):
        if self._eliding:
            return
        self._eliding = True
        try:
            metrics = self.fontMetrics()
            rect = self.contentsRect()
            avail_w = rect.width() if rect.width() > 0 else self.width()
            if avail_w <= 0 or metrics.horizontalAdvance(self._full_text) <= avail_w:
                shown = self._full_text
            else:
                shown = metrics.elidedText(
                    self._full_text, QtCore.Qt.ElideRight, avail_w
                )
            QtWidgets.QLabel.setText(self, shown)
        finally:
            self._eliding = False


class ResultsPanel(QtWidgets.QWidget):
    """The shown result: the list of its fields, which stands above the model, and its parts."""

    field_requested = QtCore.Signal(str)
    hidden_parts_requested = QtCore.Signal(object)
    result_received = QtCore.Signal(object)
    open_results_page_requested = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ResultsPanel")
        self.data: dict[str, Any] | None = None
        self._hidden_parts: set[str] = set()
        self._part_names: list[str] = []
        self.field_combo = QtWidgets.QComboBox()
        self.field_combo.setToolTip(tr("Result shown on the model."))
        self.field_combo.activated.connect(
            lambda index: self._on_field_chosen(self.field_combo.itemData(index)))
        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        self._parts = QtWidgets.QVBoxLayout()
        self._parts.setSpacing(3)
        layout.addRow(QtWidgets.QLabel(tr("Parts")), self._parts)

    def show_result(self, data: dict[str, Any] | None, *, notify: bool = True) -> None:
        """Show a result, or nothing for None. With ``notify=False`` the detail pages are not built
        again, for example when only the shown field has changed.
        """
        if not isinstance(data, dict):
            self.setVisible(False)
            return
        self.data = data
        self._list_fields()
        self._list_parts()
        self.setVisible(True)
        if notify:
            self.result_received.emit(data)

    def clear_results(self) -> None:
        """Forget the result when the project changes."""
        self.data = None
        self._hidden_parts.clear()
        self._show_part_boxes([])
        self.setVisible(False)

    def setVisible(self, visible: bool) -> None:  # noqa: N802 - Qt API
        """The parts are all that this panel lists, so one part leaves no empty box."""
        super().setVisible(visible and len(self._part_names) > 1)

    def display_switches_enabled(self) -> tuple[bool, bool]:
        """Whether the shown result has an undeformed outline and extreme values."""
        data = self.data
        if data is None:
            return False, False
        moves = not data.get("is_envelope") and (data.get("displacement") is not None or bool(data.get("frames")))
        return moves, self.field_combo.currentData() not in _FIELDS_WITHOUT_VALUES

    def open_detailed_results(self, tab: str = "tables") -> None:
        """Open the tables and charts of the result."""
        self.open_results_page_requested.emit(str(tab))

    # -- fields ----------------------------------------------------------------------
    def _list_fields(self) -> None:
        fields = available_result_fields(self.data)
        current = result_field_name(self.data, str(self.data.get("visualization_mode") or fields[0]))
        if self.data.get("type") == "topopt_voxel":
            current = topopt_view_mode(self.data, current)
        blocker = QtCore.QSignalBlocker(self.field_combo)
        self.field_combo.clear()
        for field in fields:
            self.field_combo.addItem(shown_field(field), field)
        self.field_combo.setCurrentIndex(max(0, self.field_combo.findData(current)))
        del blocker

    def _on_field_chosen(self, field: str) -> None:
        if self.data is not None:
            self.data["visualization_mode"] = field
        self.field_requested.emit(field)

    # -- parts -----------------------------------------------------------------------
    def _list_parts(self) -> None:
        names = result_part_names(self.data)
        if len(names) < 2:
            names = []
        if names != self._part_names:
            self._hidden_parts &= set(names)
            self._show_part_boxes(names)

    def _show_part_boxes(self, names: list[str]) -> None:
        self._part_names = list(names)
        while self._parts.count():
            box = self._parts.takeAt(0).widget()
            box.hide()
            box.deleteLater()
        for name in names:
            box = QtWidgets.QCheckBox(tr_name(name))
            box.setChecked(name not in self._hidden_parts)
            box.toggled.connect(lambda shown, part=name: self._show_part(part, shown))
            self._parts.addWidget(box)

    def _show_part(self, name: str, shown: bool) -> None:
        (self._hidden_parts.discard if shown else self._hidden_parts.add)(name)
        self.hidden_parts_requested.emit(frozenset(self._hidden_parts))
