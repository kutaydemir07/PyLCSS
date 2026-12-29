# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The product variants: their names and the limits in which they differ from the problem."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.problem import DesignProblem
from pylcss.translation import tr
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.ui_kit import (
    FlowLayout,
    OutcomeLabel,
    field_hint,
)

from .limits import short_number
from .tables import LimitsTable, fit_to_rows

__all__ = ["VariantDialog", "VariantsEditor"]

_NAME, _LIMITS = range(2)
Overrides = dict[str, dict[str, float]]  # "req_min" and "req_max" by output, where they differ


class VariantsEditor(QtWidgets.QWidget):
    """The list of the variants in the settings; it edits ``problem.requirement_sets``."""

    changed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self._problem: DesignProblem | None = None
        self.descriptions: dict[str, str] = {}  # of variants from earlier versions
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([tr("Variant"), tr("Own limits")])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        fit_to_rows(self.table)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self.table)
        self.hint = field_hint(tr("Add one variant per product, then set the limits in which it differs."))
        layout.addWidget(self.hint)
        buttons = FlowLayout()  # longer words in other languages
        self.btn_add = _button(tr("Add\u2026"), tr("Add a product variant"), self.add)
        self.btn_limits = _button(tr("Requirements\u2026"), tr("Edit the requirements of the selected variant"),
                                  self.edit_limits)
        self.btn_remove = _button(tr("Remove"), tr("Remove the selected variant"), self.remove)
        for button in (self.btn_add, self.btn_limits, self.btn_remove):
            buttons.addWidget(button)
        layout.addLayout(buttons)

    def show_problem(self, problem: DesignProblem | None) -> None:
        """List the variants of the problem."""
        self._problem = problem
        if problem is None:
            self.descriptions = {}
        self._fill()

    def _fill(self, selected: int = 0) -> None:
        sets = self._problem.requirement_sets if self._problem is not None else {}
        with QtCore.QSignalBlocker(self.table):
            self.table.setRowCount(len(sets))
            for row, (name, overrides) in enumerate(sets.items()):
                title, own = QtWidgets.QTableWidgetItem(name), QtWidgets.QTableWidgetItem(_limits_text(overrides))
                title.setToolTip(self.descriptions.get(name) or name)
                own.setToolTip(own.text())
                own.setFlags(own.flags() & ~QtCore.Qt.ItemIsEditable)
                self.table.setItem(row, _NAME, title)
                self.table.setItem(row, _LIMITS, own)
            self.table.setCurrentCell(min(selected, len(sets) - 1), _NAME)
        self.table.setVisible(bool(sets))
        self.hint.setVisible(not sets)
        self.btn_add.setEnabled(self._problem is not None)
        self.btn_limits.setEnabled(bool(sets))
        self.btn_remove.setEnabled(bool(sets))

    def _names(self) -> list[str]:
        return list(self._problem.requirement_sets)

    # -- edits -------------------------------------------------------------------------
    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Rename a variant."""
        name = self._names()[item.row()]
        new_name, sets = item.text().strip(), self._problem.requirement_sets
        if new_name and new_name not in sets:
            self._problem.requirement_sets = {new_name if old == name else old: own for old, own in sets.items()}
            if name in self.descriptions:
                self.descriptions[new_name] = self.descriptions.pop(name)
        self._fill(item.row())
        self.changed.emit()

    def _on_double_click(self, _row: int, column: int) -> None:
        if column == _LIMITS:
            self.edit_limits()

    def add(self) -> None:
        name, accepted = QtWidgets.QInputDialog.getText(self, tr("Add variant"), tr("Name of the variant:"))
        name = name.strip()
        if not accepted or not name:
            return
        if name in self._names():
            QtWidgets.QMessageBox.warning(
                self, tr("Add variant"), tr("The name '{name}' is already in use.", name=name)
            )
            return
        self._problem.add_requirement_set(name, {})
        self._fill(len(self._names()) - 1)
        self.changed.emit()

    def remove(self) -> None:
        row = self.table.currentRow()
        name = self._names()[row]
        answer = QtWidgets.QMessageBox.question(self, tr("Remove variant"), tr("Remove variant '{name}'?", name=name))
        if answer == QtWidgets.QMessageBox.Yes:
            del self._problem.requirement_sets[name]
            self.descriptions.pop(name, None)
            self._fill(row)
            self.changed.emit()

    def edit_limits(self) -> None:
        row = self.table.currentRow()
        name, sets = self._names()[row], self._problem.requirement_sets
        dialog = VariantDialog(name, self._problem.quantities_of_interest, sets[name], self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            sets[name] = dialog.overrides()
            self._fill(row)
            self.changed.emit()


class VariantDialog(QtWidgets.QDialog):
    """The limits of one variant; bold ones differ from those of the problem."""

    def __init__(
        self, name: str, quantities: Sequence[Mapping[str, Any]], overrides: Overrides,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Requirements of {variant_name}", variant_name=name))
        self.resize(560, min(620, max(300, 150 + 34 * len(quantities))))
        self._base = quantities
        self.table = LimitsTable()
        self.table.edited.connect(self._refresh)
        self.status = OutcomeLabel()
        self.btn_reset = QtWidgets.QPushButton(tr("Reset"))
        self.btn_reset.setToolTip(tr("Use the limits of the problem again"))
        self.btn_reset.clicked.connect(lambda: self._show({}))
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.btn_reset)
        bottom.addWidget(self.buttons, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.status)
        layout.addLayout(bottom)
        self._show(overrides)

    def _show(self, overrides: Overrides) -> None:
        self._own = []
        for item in self._base:
            own = overrides.get(item["name"], {})
            self._own.append(
                {**item, "min": own.get("req_min", item["min"]), "max": own.get("req_max", item["max"])}
            )
        self.table.fill(self._own, anew=True)
        self._refresh()

    def _refresh(self) -> None:
        self.table.mark_changes(self._base)
        error = self.table.first_error()
        self.status.set_outcome(error, "bad")
        self.status.setVisible(bool(error))
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(not error)

    def overrides(self) -> Overrides:
        """Only what differs; everything else follows the problem."""
        found = {}
        for item, base in zip(self._own, self._base):
            changed = {f"req_{side}": item[side] for side in ("min", "max") if item[side] != base[side]}
            if changed:
                found[item["name"]] = changed
        return found


def _limits_text(overrides: Overrides) -> str:
    signs = (("req_min", "\u2265"), ("req_max", "\u2264"))
    return listed(
        f"{output} {sign} {short_number(limits[key])}" if np.isfinite(limits[key])
        else tr("{output}: no limit", output=output)
        for output, limits in overrides.items() for key, sign in signs if key in limits
    )


def _button(text: str, tooltip: str, slot) -> QtWidgets.QPushButton:
    button = QtWidgets.QPushButton(text)
    button.setToolTip(tooltip)
    button.setAccessibleName(tooltip)
    button.clicked.connect(lambda _checked=False: slot())
    return button
