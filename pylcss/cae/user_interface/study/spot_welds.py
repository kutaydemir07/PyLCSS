# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The spot welds between the sheet parts of a crash study."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.crash_spot_welds import DEFAULT_WELD_DIAMETER_MM, DEFAULT_WELD_PITCH_MM
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr, tr_name

from .entries import NumberEdit
from .form_rows import FieldGrid

_FIELDS = (
    ("pitch_mm", tr("Pitch (mm)"), 0.1, None, tr("Distance between neighboring welds along the overlap.")),
    ("diameter_mm", tr("Diameter (mm)"), 0.1, None, tr("Diameter of the weld nugget.")),
    ("normal_failure_kN", tr("Normal failure force (kN)"), 0.0, tr("None"), tr("Pull-out force at which a weld breaks.")),
    ("shear_failure_kN", tr("Shear failure force (kN)"), 0.0, tr("None"), tr("Shear force at which a weld breaks.")),
)


def _pair(names: Sequence[str]) -> frozenset[str]:
    return frozenset(str(name).casefold() for name in names)


def _title(names: Sequence[str]) -> str:
    return " – ".join(tr_name(name) for name in names)


class SpotWeldEditor(QtWidgets.QWidget):
    """A block of fields for every welded pair of parts."""

    def __init__(self, block: SettingsBlock, part_names: Sequence[str],
                 commit: Callable[[list[dict[str, Any]]], None], show: Callable[[], None]) -> None:
        super().__init__()
        self._part_names = [str(name) for name in part_names]
        self._commit = commit
        self._rows: list[dict[str, Any]] | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._pairs = QtWidgets.QVBoxLayout()
        self._pairs.setSpacing(6)
        layout.addLayout(self._pairs)
        self._add = QtWidgets.QPushButton(tr("Add spot welds"))
        self._add.setToolTip(tr("Weld two parts where their flanges overlap."))
        self._add.clicked.connect(self._show_add_menu)
        layout.addWidget(self._add)
        self._show = QtWidgets.QPushButton(tr("Show in 3D"))
        self._show.setToolTip(tr("Mesh the parts and mark every spot weld."))
        self._show.clicked.connect(show)
        layout.addWidget(self._show)
        self.set_value(block.get_property("spot_welds"))

    def set_value(self, value: Any) -> None:
        rows = [dict(row) for row in value or [] if isinstance(row, dict)]
        if rows != self._rows:
            self._rows = rows
            self._rebuild()

    def _rebuild(self) -> None:
        while item := self._pairs.takeAt(0):
            item.widget().hide()
            item.widget().deleteLater()
        for row in self._rows:
            self._pairs.addWidget(self._pair_fields(row))
        self._add.setVisible(bool(self.free_pairs()))
        self._show.setVisible(bool(self._rows))

    def _pair_fields(self, row: dict[str, Any]) -> QtWidgets.QWidget:
        grid = FieldGrid()
        header = QtWidgets.QWidget()
        line = QtWidgets.QHBoxLayout(header)
        line.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLabel(_title(row.get("parts") or []))
        name.setWordWrap(True)
        line.addWidget(name, 1)
        remove = QtWidgets.QToolButton()
        remove.setText("✕")
        remove.setAutoRaise(True)
        remove.setToolTip(tr("Remove"))
        remove.clicked.connect(lambda: self._remove(row))
        line.addWidget(remove)
        grid.add_row(None, header)
        for key, label, minimum, special_zero, tooltip in _FIELDS:
            edit = NumberEdit(row.get(key, 0.0), minimum=minimum, special_zero=special_zero)
            edit.setToolTip(tooltip)
            edit.committed.connect(lambda number, key=key: self._set_field(row, key, number))
            grid.add_row(label, edit)
        return grid

    def free_pairs(self) -> list[tuple[str, str]]:
        """Pairs of parts without spot welds yet."""
        welded = {_pair(row.get("parts") or []) for row in self._rows}
        return [(first, second) for index, first in enumerate(self._part_names)
                for second in self._part_names[index + 1:] if _pair((first, second)) not in welded]

    def _show_add_menu(self) -> None:
        pairs = self.free_pairs()
        if len(pairs) == 1:
            self.add_pair(*pairs[0])
            return
        menu = QtWidgets.QMenu(self)
        for pair in pairs:
            menu.addAction(_title(pair)).triggered.connect(lambda _checked=False, pair=pair: self.add_pair(*pair))
        menu.exec(self._add.mapToGlobal(QtCore.QPoint(0, self._add.height())))

    def add_pair(self, first: str, second: str) -> None:
        """Weld *first* to *second* with the default pitch and diameter."""
        self._rows.append({
            "parts": [first, second], "pitch_mm": DEFAULT_WELD_PITCH_MM, "diameter_mm": DEFAULT_WELD_DIAMETER_MM,
            "normal_failure_kN": 0.0, "shear_failure_kN": 0.0})
        self._rebuild()
        self._save()

    def _save(self) -> None:
        self._commit([dict(row) for row in self._rows])

    def _set_field(self, row: dict[str, Any], name: str, value: float) -> None:
        # The fields stay, so that Tab goes on to the next one.
        row[name] = float(value)
        self._save()

    def _remove(self, row: dict[str, Any]) -> None:
        self._rows.remove(row)
        self._rebuild()
        self._save()
