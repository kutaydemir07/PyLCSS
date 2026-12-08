# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Spot-weld connections of a crash assembly.

One row joins two sheet parts where they overlap: welds at a pitch along the
flange, each a beam of the nugget diameter tied to both sheets, optionally
breaking at a normal or shear force.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.crash_assembly import DEFAULT_WELD_DIAMETER_MM, DEFAULT_WELD_PITCH_MM
from pylcss.cae.studies.settings import SettingsBlock

from .forms import NumberEdit

_HEADERS = ("Parts", "Pitch (mm)", "Diameter (mm)", "Normal failure (kN)",
            "Shear failure (kN)", "")
_FIELDS = (
    ("pitch_mm", 0.1, None, "Distance between neighbouring welds along the overlap."),
    ("diameter_mm", 0.1, None, "Nugget diameter; sets the beam section of each weld."),
    ("normal_failure_kN", 0.0, "None",
     "Pull-out force at which a weld breaks (tension along the weld). "
     "Empty: the weld does not break."),
    ("shear_failure_kN", 0.0, "None",
     "Shear force at which a weld breaks. Empty: the weld does not break."),
)


def _key(first: str, second: str) -> frozenset[str]:
    return frozenset((str(first).casefold(), str(second).casefold()))


class SpotWeldTable(QtWidgets.QWidget):
    """One row per welded part pair: pitch, diameter, failure forces, remove."""

    def __init__(
        self,
        block: SettingsBlock,
        part_names: Sequence[str],
        commit: Callable[[list[dict[str, Any]]], None],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.block = block
        self._part_names = [str(name) for name in part_names]
        self._commit = commit
        self._rows: list[dict[str, Any]] = []
        self._built = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._grid_host = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(0, 1)
        layout.addWidget(self._grid_host)
        self._empty = QtWidgets.QLabel(
            "No spot welds: the parts touch through contact only.")
        self._empty.setWordWrap(True)
        self._empty.setEnabled(False)
        layout.addWidget(self._empty)
        self._add = QtWidgets.QPushButton("Add Spot Welds")
        self._add.setToolTip("Weld two sheet parts where their flanges overlap.")
        self._add.clicked.connect(self._show_add_menu)
        layout.addWidget(self._add, alignment=QtCore.Qt.AlignLeft)
        self.set_value(block.get_property("spot_welds"))

    # -- value -------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        rows = [dict(row) for row in value or [] if isinstance(row, dict)]
        if self._built and rows == self._rows:
            return
        self._rows = rows
        self._rebuild()

    def _changed(self) -> None:
        self._rebuild()
        self._commit([dict(row) for row in self._rows])

    # -- rows --------------------------------------------------------------
    def _rebuild(self) -> None:
        self._built = True
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._grid_host.setVisible(bool(self._rows))
        self._empty.setVisible(not self._rows)
        self._add.setEnabled(bool(self.free_pairs()))
        if not self._rows:
            return
        for column, title in enumerate(_HEADERS):
            header = QtWidgets.QLabel(title)
            header.setEnabled(False)
            self._grid.addWidget(header, 0, column)
        for row, record in enumerate(self._rows, start=1):
            names = [str(name) for name in record.get("parts") or []]
            name = QtWidgets.QLabel(" – ".join(names))
            name.setToolTip(" and ".join(names))
            self._grid.addWidget(name, row, 0)
            for column, (key, minimum, special_zero, tooltip) in enumerate(_FIELDS, start=1):
                edit = NumberEdit(record.get(key, 0.0), minimum=minimum, special_zero=special_zero)
                edit.setToolTip(tooltip)
                edit.setFixedWidth(64)
                edit.committed.connect(
                    lambda number, r=row - 1, k=key: self._set_field(r, k, float(number)))
                self._grid.addWidget(edit, row, column)
            remove = QtWidgets.QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip("Remove these spot welds.")
            remove.clicked.connect(lambda _checked=False, r=row - 1: self._remove(r))
            self._grid.addWidget(remove, row, len(_HEADERS) - 1)

    # -- edits -------------------------------------------------------------
    def free_pairs(self) -> list[tuple[str, str]]:
        """Part pairs without spot welds yet."""
        listed = {_key(*(list(row.get("parts") or []) + ["", ""])[:2]) for row in self._rows}
        return [
            (first, second)
            for index, first in enumerate(self._part_names)
            for second in self._part_names[index + 1:]
            if _key(first, second) not in listed
        ]

    def _show_add_menu(self) -> None:
        menu = QtWidgets.QMenu(self)
        for first, second in self.free_pairs():
            action = menu.addAction(f"{first} – {second}")
            action.triggered.connect(lambda _checked=False, a=first, b=second: self.add_pair(a, b))
        menu.exec(self._add.mapToGlobal(QtCore.QPoint(0, self._add.height())))

    def add_pair(self, first: str, second: str) -> None:
        """Weld *first* to *second* with the default pitch and nugget size."""
        if _key(first, second) not in {_key(*pair) for pair in self.free_pairs()}:
            return
        self._rows.append({
            "parts": [first, second],
            "pitch_mm": DEFAULT_WELD_PITCH_MM,
            "diameter_mm": DEFAULT_WELD_DIAMETER_MM,
            "normal_failure_kN": 0.0,
            "shear_failure_kN": 0.0,
        })
        self._changed()

    def _set_field(self, row: int, name: str, value: Any) -> None:
        if self._rows[row].get(name) == value:
            return
        self._rows[row] = {**self._rows[row], name: value}
        self._changed()

    def _remove(self, row: int) -> None:
        del self._rows[row]
        self._changed()
