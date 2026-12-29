# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Choose the outputs that an optimization improves."""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.optimization import Objective
from pylcss.translation import tr
from pylcss.user_interface.common.ui_kit import field_hint
from pylcss.user_interface.shell.icons import set_icon

from .number_field import NumberField
from .run_record import name_of

__all__ = ["ObjectiveRows", "is_objective"]

_GOALS = (tr("Minimize"), tr("Maximize"))


def is_objective(item: dict[str, Any]) -> bool:
    return bool(item.get("minimize") or item.get("maximize"))


def _set_goal(item: dict[str, Any], goal: int | None) -> None:
    item["minimize"], item["maximize"] = goal == 0, goal == 1


class ObjectiveRows(QtWidgets.QWidget):
    """One row per objective: the output, and whether it should be small or large.

    Several objectives of a weighted sum also have a weight and a scale. The rows edit
    the outputs of the shared problem in place.
    """

    edited = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self._outputs: list[dict[str, Any]] = []
        self._adding = False
        self._weighted = True
        self._shown: list[Any] = []  # what the rows were built for
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._rows = QtWidgets.QVBoxLayout()
        self._rows.setSpacing(8)
        layout.addLayout(self._rows)
        self.btn_add = QtWidgets.QPushButton(tr("+ Add objective"))
        self.btn_add.setObjectName("LinkButton")
        self.btn_add.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn_add.clicked.connect(self._add_row)
        layout.addWidget(self.btn_add, 0, QtCore.Qt.AlignLeft)
        self.lbl_empty = field_hint(tr("The quantities of interest appear here once the model has started."))
        layout.addWidget(self.lbl_empty)
        self._refresh()

    def set_outputs(self, outputs: list[dict[str, Any]]) -> None:
        """Show the objectives among ``outputs``."""
        self._outputs = outputs
        self._refresh()

    def set_weighted(self, weighted: bool) -> None:
        """Whether the solver adds the objectives up."""
        self._weighted = weighted
        self._refresh()

    def row(self, index: int) -> ObjectiveRow:
        return self._rows.itemAt(index).widget()

    def _refresh(self) -> None:
        objectives = [item for item in self._outputs if is_objective(item)]
        rows: list[dict[str, Any] | None] = list(objectives)
        room = len(objectives) < len(self._outputs)
        if room and (self._adding or not objectives):
            rows.append(None)
        weighted = self._weighted and len(objectives) > 1
        shown = [weighted, len(rows), *rows, *self._outputs]
        shown += [item["maximize"] for item in objectives]
        # New rows would take the focus from the field that is in use.
        if len(shown) == len(self._shown) and all(map(operator.is_, shown, self._shown)):
            for index in range(self._rows.count()):
                self.row(index).show_numbers()
        else:
            self._shown = shown
            self._rebuild(rows, weighted)
        self.btn_add.setVisible(bool(objectives) and len(rows) < len(self._outputs))
        self.lbl_empty.setVisible(not self._outputs)

    def _rebuild(self, items: list[dict[str, Any] | None], weighted: bool) -> None:
        while self._rows.count():
            old = self._rows.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        for item in items:
            row = ObjectiveRow(
                item,
                [other for other in self._outputs if other is item or not is_objective(other)],
                weighted=weighted and item is not None,
                removable=len(items) > 1,
            )
            row.changed.connect(self._apply)
            row.numbers_changed.connect(self.edited)
            self._rows.addWidget(row)

    def _add_row(self) -> None:
        self._adding = True
        self._refresh()

    def _apply(self) -> None:
        self._adding = False
        # Later, because the page now replaces the row that reported the change.
        _later(self, self.edited.emit)


class ObjectiveRow(QtWidgets.QWidget):
    changed = QtCore.Signal()  # needs new rows
    numbers_changed = QtCore.Signal()

    def __init__(
        self,
        item: dict[str, Any] | None,
        choices: list[dict[str, Any]],
        *,
        weighted: bool,
        removable: bool,
    ) -> None:
        super().__init__()
        self._item = item
        self._choices = choices
        self.weight: NumberField | None = None
        self.scale: NumberField | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        line = QtWidgets.QHBoxLayout()
        line.setSpacing(6)
        layout.addLayout(line)
        self.output = QtWidgets.QComboBox()
        self.output.setAccessibleName(tr("Objective"))
        self.output.setPlaceholderText(tr("Quantity of interest"))
        self.output.setMinimumWidth(100)  # otherwise the placeholder decides it
        self.output.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.output.setMinimumWidth(80)  # or the long placeholder widens the whole column
        self.output.addItems([name_of(choice) for choice in choices])
        self.output.setCurrentIndex(
            next((index for index, choice in enumerate(choices) if choice is item), -1)
        )
        self.output.activated.connect(self._choose)
        self.goal = QtWidgets.QComboBox()
        self.goal.setAccessibleName(tr("Goal"))
        self.goal.addItems(_GOALS)
        self.goal.setCurrentIndex(1 if item is not None and item.get("maximize") else 0)
        self.goal.activated.connect(self._aim)
        line.addWidget(self.output, 1)
        line.addWidget(self.goal)
        if removable:
            button = QtWidgets.QToolButton()
            set_icon(button, "ph.x")
            button.setToolTip(tr("Remove this objective"))
            button.setAccessibleName(tr("Remove this objective"))
            button.clicked.connect(self._remove)
            line.addWidget(button)
        if weighted:
            layout.addLayout(self._number_line(item))

    def _number_line(self, item: dict[str, Any]) -> QtWidgets.QLayout:
        line = QtWidgets.QHBoxLayout()
        line.setSpacing(6)
        name = item["name"]
        self.weight = NumberField(
            item.get("weight", 1.0), lambda value: Objective(name, weight=value)
        )
        self.scale = NumberField(
            item.get("scale"),
            lambda value: Objective(name, scale=value),
            empty=tr("Automatic"),
        )
        self.weight.setToolTip(tr("How much the objective counts in the weighted sum"))
        self.scale.setToolTip(
            tr("The objective is divided by this value.\n"
               "Automatic takes how much it changes over the ranges.")
        )
        for key, label, field in (
            ("weight", tr("Weight"), self.weight),
            ("scale", tr("Scale"), self.scale),
        ):
            field.setAccessibleName(label)
            field.committed.connect(lambda value, key=key: self._set_number(key, value))
            line.addWidget(QtWidgets.QLabel(label))
            line.addWidget(field, 1)
        return line

    def show_numbers(self) -> None:
        if self.weight is not None:
            self.weight.set_value(self._item.get("weight", 1.0))
            self.scale.set_value(self._item.get("scale"))

    def _choose(self, index: int) -> None:
        if self._item is not None:
            _set_goal(self._item, None)
        _set_goal(self._choices[index], self.goal.currentIndex())
        self.changed.emit()

    def _aim(self, index: int) -> None:
        if self._item is not None:
            _set_goal(self._item, index)
            self.changed.emit()

    def _remove(self) -> None:
        if self._item is not None:
            _set_goal(self._item, None)
        self.changed.emit()

    def _set_number(self, key: str, value: float | None) -> None:
        if value is None:
            self._item.pop(key, None)
        else:
            self._item[key] = value
        self.numbers_changed.emit()


def _later(owner: QtCore.QObject, call: Callable[[], None]) -> None:
    QtCore.QTimer.singleShot(0, owner, call)
