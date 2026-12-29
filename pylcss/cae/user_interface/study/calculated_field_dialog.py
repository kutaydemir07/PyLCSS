# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The dialog that defines a result field with an expression."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from PySide6 import QtWidgets

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.user_interface.cad.calculated_fields import (
    AXES,
    CalculatedField,
    available_quantities,
    check_expression,
    uses_cylinder,
)
from pylcss.cae.user_interface.study.entries import NumberEdit
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import choose, chosen
from pylcss.user_interface.common.theme_manager import make_primary, set_look

__all__ = ["CalculatedFieldDialog"]


class CalculatedFieldDialog(QtWidgets.QDialog):
    """Adds, changes or deletes a calculated field. ``fields`` holds all of them when it is accepted."""

    def __init__(self, data: Mapping[str, Any], taken: Collection[str], parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Calculated field"))
        self.setMinimumWidth(520)
        self._data, self._taken = data, taken
        self.fields: dict[str, list] = dict(data.get("calculated_fields") or {})
        self.shown = ""  # name of the field to show; empty after one was deleted

        self.name = QtWidgets.QComboBox()
        self.name.setEditable(True)
        self.name.addItems([*self.fields])
        self.name.setCurrentText(tr("Calculated field"))
        self.name.activated.connect(self._load)
        self.expression = QtWidgets.QLineEdit()
        self.expression.setPlaceholderText("TRESCA / VM")
        self.expression.textChanged.connect(self._refresh)
        insert = QtWidgets.QPushButton(tr("Insert"))
        insert.setAutoDefault(False)
        insert.setMenu(self._quantity_menu(insert))
        self.axis = QtWidgets.QComboBox()
        for axis in AXES:
            self.axis.addItem(axis, axis)
        choose(self.axis, "Z")
        self.point = [NumberEdit(0.0) for _axis in AXES]

        self._form = QtWidgets.QFormLayout()
        self._form.addRow(tr("Name"), self.name)
        self._form.addRow(tr("Expression"), _row(self.expression, insert))
        self._form.addRow(tr("Cylinder axis"), self.axis)
        self._form.addRow(tr("Point on the axis (mm)"), _row(*self.point))
        self._message = QtWidgets.QLabel()
        self._message.setWordWrap(True)
        set_look(self._message, tone="bad")

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        show = make_primary(buttons.addButton(tr("Show"), QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole))
        show.setDefault(True)
        self._delete = buttons.addButton(tr("Delete"), QtWidgets.QDialogButtonBox.ButtonRole.DestructiveRole)
        self._delete.clicked.connect(self._delete_field)
        buttons.accepted.connect(self._show_field)
        buttons.rejected.connect(self.reject)
        self.name.currentTextChanged.connect(self._refresh)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self._form)
        layout.addWidget(self._message)
        layout.addWidget(buttons)
        self._refresh()
        self.expression.setFocus()

    def _quantity_menu(self, button: QtWidgets.QPushButton) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(button)
        for title, quantities in available_quantities(self._data).items():
            group = menu.addMenu(tr(title))
            for name, meaning in quantities.items():
                group.addAction(f"{name}\t{tr(meaning)}", lambda text=name: self._insert(text))
        return menu

    def _insert(self, name: str) -> None:
        self.expression.insert(name)
        self.expression.setFocus()

    def _load(self) -> None:
        stored = self.fields.get(self.name.currentText())
        if stored is not None:
            expression, axis, point = stored
            self.expression.setText(expression)
            choose(self.axis, axis)
            for edit, value in zip(self.point, point):
                edit.set_value(value)

    def _refresh(self) -> None:
        self._message.hide()
        self._delete.setVisible(self.name.currentText() in self.fields)
        for row in (2, 3):
            self._form.setRowVisible(row, uses_cylinder(self.expression.text()))

    def _complain(self, text: str) -> None:
        self._message.setText(text)
        self._message.show()

    def _show_field(self) -> None:
        name = self.name.currentText().strip()
        field = CalculatedField(
            self.expression.text().strip(), chosen(self.axis), tuple(edit.value() for edit in self.point))
        if not name:
            self._complain(tr("Enter a name."))
        elif name in self._taken and name not in self.fields:
            self._complain(tr("The result already has a field with this name."))
        else:
            try:
                check_expression(self._data, field)
            except SolverBackendError as exc:
                self._complain(tr_message(str(exc)))
                return
            self.fields[name] = [field.expression, field.axis, list(field.point)]
            self.shown = name
            self.accept()

    def _delete_field(self) -> None:
        del self.fields[self.name.currentText()]
        self.accept()


def _row(*widgets: QtWidgets.QWidget) -> QtWidgets.QHBoxLayout:
    row = QtWidgets.QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row
