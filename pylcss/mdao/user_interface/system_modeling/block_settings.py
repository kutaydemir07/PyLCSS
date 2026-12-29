# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings of the selected block, shown in the column at the right."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.steps import nearest_step
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.choices import add_choices, choose, chosen, shown_value
from pylcss.user_interface.common.ui_kit import FormRows, SettingsColumn, field_hint

from .nodes import OBJECTIVE_MODES, CustomBlockNode, InputNode, IntermediateNode, OutputNode
from .ports import one_step

__all__ = ["BlockSettings"]


class BlockSettings(SettingsColumn):
    """Fields for one block; every change is one step to undo."""

    edit_function = QtCore.Signal(object)
    train_surrogate = QtCore.Signal(object)
    delete_requested = QtCore.Signal()
    entered = QtCore.Signal()  # Return was pressed in a field

    def __init__(self) -> None:
        super().__init__(tr("Block"))
        self.node: Any = None
        self._name: QtWidgets.QLineEdit | None = None
        self._content: QtWidgets.QWidget | None = None
        self._readers: list[Callable[[], None]] = []

    # -- which block -----------------------------------------------------------
    def show_block(self, node: Any) -> None:
        """Show the fields of a block; they apply to it as soon as they are left."""
        if node is self.node:
            self.refresh()
            return
        self.clear_block()
        self.node = node
        self._content = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(self._content)
        rows.setContentsMargins(0, 4, 0, 0)
        rows.setSpacing(10)
        form = FormRows()
        rows.addLayout(form)
        if isinstance(node, CustomBlockNode):
            self._add_function_fields(form, rows)
        else:
            self._add_variable_fields(form, rows)
        delete = QtWidgets.QPushButton(tr("Delete block"))
        delete.clicked.connect(self.delete_requested)
        rows.addSpacing(6)
        rows.addWidget(delete, 0, QtCore.Qt.AlignLeft)
        self.body.addWidget(self._content)
        self.refresh()

    def clear_block(self) -> None:
        """Forget the block, for example because it was deleted."""
        self.node = self._name = None
        self._readers = []
        if self._content is not None:
            self._content.hide()
            self._content.deleteLater()
            self._content = None

    def refresh(self) -> None:
        """Show the current values, also after undo or a rename on the canvas."""
        if self.node is None:
            return
        self.set_heading(tr_name(self.node.name()), self.node.KIND)
        for read in self._readers:
            read()

    def edit_name(self) -> None:
        """Let the person type the name of a new block at once."""
        if self._name is not None:
            self._name.setFocus()
            self._name.selectAll()

    # -- fields ----------------------------------------------------------------
    def _add_variable_fields(self, form: FormRows, rows: QtWidgets.QVBoxLayout) -> None:
        node = self.node
        self._name = name = self._text_row(form, tr("Name"), "var_name", tr("The functions use this name"))
        problem = field_hint(tr("Use letters, digits and _, and start with a letter."))
        problem.setObjectName("EntryNotice")
        problem.hide()
        rows.addWidget(problem)
        name.textChanged.connect(lambda text: problem.setVisible(not text.strip().isidentifier()))
        label = self._field(tr("Label"), tr("A longer name for the canvas, the plots and the report"))
        label.setPlaceholderText(tr_c("label", "None"))
        label.editingFinished.connect(lambda: self._change(label.text() != node.label(), node.set_label, label.text()))
        self._readers.append(lambda: _set_text(label, node.label()))
        form.addRow(tr("Label"), label)
        self._text_row(form, tr("Unit"), "unit", tr("For example mm, kN or m/s^2"), empty="-", hint=tr_c("unit", "None"))
        if isinstance(node, InputNode):
            self._text_row(form, tr("Lower bound"), "min")
            self._text_row(form, tr("Upper bound"), "max", tr("The same as the lower bound fixes the value"))
            self._text_row(form, tr_c("variable", "Step"), "step",
                           tr("Distance of the allowed values, for example 1 for a number of teeth"),
                           empty="", hint=tr("Any value"))
            largest = field_hint("")
            rows.addWidget(largest)
            self._readers.append(lambda: _show_largest_value(largest, node))
        elif isinstance(node, OutputNode):
            self._text_row(form, tr("Lower limit"), "req_min", empty="-inf", hint=tr("None"))
            self._text_row(form, tr("Upper limit"), "req_max", empty="inf", hint=tr("None"))
            objective = QtWidgets.QComboBox()
            add_choices(objective, OBJECTIVE_MODES, _objective_label)
            objective.setAccessibleName(tr("Objective"))
            objective.activated.connect(lambda _index: self._set("objective_mode", chosen(objective)))
            self._readers.append(lambda: choose(objective, str(node.get_property("objective_mode"))))
            form.addRow(tr("Objective"), objective)
        elif isinstance(node, IntermediateNode):
            self._text_row(form, tr("Start value"), "start",
                           tr("First guess if the value is part of a loop"), empty="", hint="1")

    def _add_function_fields(self, form: FormRows, rows: QtWidgets.QVBoxLayout) -> None:
        node = self.node
        self._name = name = self._field(tr("Name"))
        name.editingFinished.connect(lambda: self._rename_function(name.text()))
        self._readers.append(lambda: _set_text(name, tr_name(node.name())))
        form.addRow(tr("Name"), name)
        rows.addWidget(self._button(tr("Edit function\u2026"), self.edit_function,
                                    tr("The code, the inputs and outputs, or a CAE study")))

        use = QtWidgets.QCheckBox(tr("Use the trained surrogate"))
        use.clicked.connect(lambda checked: self._set("use_surrogate", bool(checked)))
        rows.addWidget(use)
        status = field_hint("")
        rows.addWidget(status)

        def read_surrogate() -> None:
            trained = bool(node.get_property("surrogate_model_path"))
            use.setChecked(bool(node.get_property("use_surrogate")))
            use.setVisible(trained or use.isChecked())
            text = tr_message(str(node.get_property("surrogate_status") or "")) if trained else ""
            status.setText(text)
            status.setVisible(bool(text))

        self._readers.append(read_surrogate)
        rows.addWidget(self._button(tr("Train a surrogate\u2026"), self.train_surrogate,
                                    tr("Replace a slow function by a fast approximation")))

    def _text_row(
        self, form: FormRows, label: str, key: str, tip: str = "", *, empty: str | None = None, hint: str = ""
    ) -> QtWidgets.QLineEdit:
        """A field for a text property; ``empty`` is what an empty field stands for."""
        field = self._field(label, tip)
        if empty is not None:
            field.setPlaceholderText(hint)

        def write() -> None:
            text = field.text().strip()
            if key == "var_name" and not text.isidentifier():
                _set_text(field, str(self.node.get_property(key)))
                return
            self._set(key, text or (self.node.get_property(key) if empty is None else empty))

        def read() -> None:
            value = str(self.node.get_property(key))
            _set_text(field, "" if value == empty else value)

        field.editingFinished.connect(write)
        self._readers.append(read)
        form.addRow(label, field)
        return field

    def _field(self, name: str, tip: str = "") -> QtWidgets.QLineEdit:
        field = _Field()
        field.setAccessibleName(name)
        field.setToolTip(tip)
        field.returnPressed.connect(self.entered)
        return field

    def _button(self, text: str, signal, tip: str) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setToolTip(tip)
        button.clicked.connect(lambda _checked=False: signal.emit(self.node))
        return button

    # -- writing ---------------------------------------------------------------
    def _set(self, key: str, value: Any) -> None:
        if self.node is not None:
            self._change(self.node.get_property(key) != value, self.node.set_property, key, value)

    def _rename_function(self, name: str) -> None:
        if self.node is not None:
            name = name.strip()
            self._change(name not in ("", self.node.name(), tr_name(self.node.name())), self.node.set_name, name)

    def _change(self, needed: bool, change: Callable[..., None], *values: Any) -> None:
        """Change the block in one step to undo."""
        if needed:
            with one_step(self.node.graph, tr("Change {name}", name=tr_name(self.node.name()))):
                change(*values)
        self.refresh()


class _Field(QtWidgets.QLineEdit):
    """A field that leaves undo to the canvas while nothing is typed."""

    def event(self, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.ShortcutOverride and not self.isModified() and (
            event.matches(QtGui.QKeySequence.Undo) or event.matches(QtGui.QKeySequence.Redo)
        ):
            return False
        return super().event(event)


def _objective_label(mode: object) -> str:
    return tr_c("objective", "None") if mode == OBJECTIVE_MODES[0] else shown_value(mode)


def _show_largest_value(hint: QtWidgets.QLabel, node: InputNode) -> None:
    """Say where the steps end if that is below the upper bound."""
    try:
        lower, upper, step = (float(node.get_property(name)) for name in ("min", "max", "step"))
        largest = float(nearest_step(upper, lower, upper, step))
    except (ValueError, ArithmeticError):  # no step, or one that is reported as an error
        largest = upper = 0.0
    hint.setText(tr("The largest allowed value is {value}.", value=f"{largest:.6g}"))
    hint.setVisible(not math.isclose(largest, upper, rel_tol=1e-9))


def _set_text(field: QtWidgets.QLineEdit, text: str) -> None:
    if field.text() != text and not (field.hasFocus() and field.isModified()):
        field.setText(text)
        field.setCursorPosition(0)
