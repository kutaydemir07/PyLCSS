# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Steps of a Multi-Step FEA analysis.

Each one is a CalculiX ``*STEP``, solved in the order of the list. A support or load
acts in the steps its Target step names, or in every step when it names none;
from the second step on, every step resets the boundary conditions and loads
of the steps before and writes the ones active in it again.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.settings import SettingsBlock
from pylcss.cae.studies.solvers import THERMAL_ANALYSES
from pylcss.translation import tr
from pylcss.user_interface.common.choices import shown_value

from .entries import NumberEdit
from .form_rows import FieldGrid

# The step types to choose from; a script may add the other CalculiX step types.
STEP_LIST_TYPES = (
    "Static",
    "Dynamic",
    "Heat Transfer",
    "Coupled Thermo-Mechanical",
    "Uncoupled Thermo-Mechanical",
    "Modal",
    "Buckling",
)
# Types without a duration of their own.
UNTIMED_STEP_TYPES = frozenset({"Modal", "Buckling"})


def default_step_name(existing: list[str]) -> str:
    taken = {name.casefold() for name in existing}
    index = len(existing) + 1
    while f"step-{index}" in taken:
        index += 1
    return f"Step-{index}"


class AnalysisStepList(QtWidgets.QWidget):
    """The steps below each other, each with the settings that its type has."""

    def __init__(
        self,
        block: SettingsBlock,
        commit: Callable[[list[dict[str, Any]]], None],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.block = block
        self._commit = commit
        self._steps: list[dict[str, Any]] = []
        self._forms: list[FieldGrid] = []
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(14)
        self._add = QtWidgets.QPushButton(tr("Add step"))
        self._add.clicked.connect(self.add_step)
        self._layout.addWidget(self._add, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.set_value(block.get_property("analysis_steps"))

    # -- value -------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        steps = [dict(step) for step in value or [] if isinstance(step, dict)]
        if steps != self._steps:
            self._steps = steps
            self._rebuild()

    def value(self) -> list[dict[str, Any]]:
        return [dict(step) for step in self._steps]

    def _changed(self) -> None:
        self._rebuild()
        self._commit(self.value())

    # -- one step ------------------------------------------------------------
    def _rebuild(self) -> None:
        for form in self._forms:
            form.hide()
            form.deleteLater()
        self._forms = [self._form(index, step) for index, step in enumerate(self._steps)]
        for index, form in enumerate(self._forms):
            self._layout.insertWidget(index, form)

    def _form(self, index: int, step: dict[str, Any]) -> FieldGrid:
        step_type = str(step.get("step_type") or "Static")
        thermal = step_type in THERMAL_ANALYSES
        steady = thermal and bool(step.get("steady_state", True))
        form = FieldGrid()
        form.add_row(tr("Step {number}", number=index + 1), self._title(index, step))
        form.add_row(tr("Type"), self._type_choice(index, step_type))
        if thermal:
            form.add_row(None, self._check(index, "steady_state", tr("Steady state"), steady))
        if step_type not in UNTIMED_STEP_TYPES and not steady:
            period = NumberEdit(step.get("time_period", 1.0), minimum=0.0, unit="s")
            period.committed.connect(lambda number: self._set_period(index, number))
            form.add_row(tr("Duration (s)"), period)
        if step_type not in UNTIMED_STEP_TYPES and step_type != "Heat Transfer":
            check = self._check(index, "nlgeom", tr("Large deflection"), bool(step.get("nlgeom", False)))
            check.setToolTip(tr("CalculiX keeps it on in all later steps."))
            form.add_row(None, check)
        return form

    def _title(self, index: int, step: dict[str, Any]) -> QtWidgets.QWidget:
        """The name of the step and the buttons that move and remove it."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        name = QtWidgets.QLineEdit(str(step.get("name") or ""))
        name.setToolTip(tr("Supports and loads refer to it as their target step."))
        name.editingFinished.connect(lambda: self._rename(index, name.text()))
        layout.addWidget(name, stretch=1)
        for text, tip, action, enabled in (
            ("\u2191", tr("Move up"), self._move_up, index > 0),
            ("\u2715", tr("Remove"), self._remove, True),
        ):
            button = QtWidgets.QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.setAutoRaise(True)
            button.setEnabled(enabled)
            button.clicked.connect(lambda _checked=False, action=action: action(index))
            layout.addWidget(button)
        return row

    def _type_choice(self, index: int, step_type: str) -> QtWidgets.QComboBox:
        choice = QtWidgets.QComboBox()
        for option in dict.fromkeys((*STEP_LIST_TYPES, step_type)):
            choice.addItem(shown_value(option), option)
        choice.setCurrentIndex(choice.findData(step_type))
        if index and step_type in UNTIMED_STEP_TYPES:
            choice.setToolTip(tr("Starts from the deformed and stressed state that the steps before it leave."))
        choice.currentIndexChanged.connect(lambda _i: self._set_field(index, "step_type", choice.currentData()))
        return choice

    def _check(self, index: int, field: str, label: str, value: bool) -> QtWidgets.QCheckBox:
        check = QtWidgets.QCheckBox(label)
        check.setChecked(value)
        check.toggled.connect(lambda checked: self._set_field(index, field, bool(checked)))
        return check

    # -- edits -------------------------------------------------------------
    def add_step(self) -> None:
        names = [str(step.get("name") or "") for step in self._steps]
        try:
            period = float(self.block.get_property("time_period") or 1.0)
        except (TypeError, ValueError):
            period = 1.0
        self._steps.append(
            {
                "name": default_step_name(names),
                "step_type": "Static",
                "time_period": period if period > 0.0 else 1.0,
                "nlgeom": bool(self.block.get_property("large_deflection")),
                "steady_state": True,
            }
        )
        self._changed()

    def _rename(self, row: int, text: str) -> None:
        name = str(text).strip()
        others = {str(step.get("name") or "").casefold() for i, step in enumerate(self._steps) if i != row}
        if not name or name.casefold() in others:
            self._rebuild()  # an empty or a taken name keeps the old one
            return
        self._set_field(row, "name", name)

    def _set_period(self, row: int, number: float) -> None:
        if float(number) <= 0.0:
            self._rebuild()
            return
        self._set_field(row, "time_period", float(number))

    def _set_field(self, row: int, name: str, value: Any) -> None:
        if self._steps[row].get(name) == value:
            return
        self._steps[row] = {**self._steps[row], name: value}
        self._changed()

    def _move_up(self, row: int) -> None:
        if row <= 0:
            return
        self._steps[row - 1], self._steps[row] = self._steps[row], self._steps[row - 1]
        self._changed()

    def _remove(self, row: int) -> None:
        del self._steps[row]
        self._changed()
