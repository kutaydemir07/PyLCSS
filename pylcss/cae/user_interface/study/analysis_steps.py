# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Steps of a Multi-Step FEA analysis.

Each row is one CalculiX ``*STEP``, solved in table order. A support or load
acts in the steps its Target step names, or in every step when it names none;
from the second step on, every step resets the boundary conditions and loads
of the steps before and writes the ones active in it again.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.settings import SettingsBlock

from .forms import NumberEdit

# The step types a row offers; a script may add the other CalculiX step types.
STEP_TABLE_TYPES = (
    "Static",
    "Dynamic",
    "Heat Transfer",
    "Coupled Thermo-Mechanical",
    "Uncoupled Thermo-Mechanical",
    "Modal",
    "Buckling",
)
THERMAL_STEP_TYPES = frozenset({"Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical"})
# Types without a time period of their own.
UNTIMED_STEP_TYPES = frozenset({"Modal", "Buckling"})
_HEADERS = ("Name", "Type", "Time (s)", "NLGEOM", "Steady", "", "")


def default_step_name(existing: list[str]) -> str:
    taken = {name.casefold() for name in existing}
    index = len(existing) + 1
    while f"step-{index}" in taken:
        index += 1
    return f"Step-{index}"


class AnalysisStepTable(QtWidgets.QWidget):
    """One row per step: name, type, time period, NLGEOM, steady state."""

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
            "No steps yet. Add the steps in solve order; a support or load acts in the "
            "steps its Target step names, or in every step."
        )
        self._empty.setWordWrap(True)
        self._empty.setEnabled(False)
        layout.addWidget(self._empty)
        self._add = QtWidgets.QPushButton("Add Step")
        self._add.setToolTip("Append a step after the last one.")
        self._add.clicked.connect(self.add_step)
        layout.addWidget(self._add, alignment=QtCore.Qt.AlignLeft)
        self.set_value(block.get_property("analysis_steps"))

    # -- value -------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        steps = [dict(step) for step in value or [] if isinstance(step, dict)]
        if self._built and steps == self._steps:
            return
        self._steps = steps
        self._rebuild()

    def value(self) -> list[dict[str, Any]]:
        return [dict(step) for step in self._steps]

    def _changed(self) -> None:
        self._rebuild()
        self._commit(self.value())

    # -- rows --------------------------------------------------------------
    def _rebuild(self) -> None:
        self._built = True
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._grid_host.setVisible(bool(self._steps))
        self._empty.setVisible(not self._steps)
        if not self._steps:
            return
        for column, title in enumerate(_HEADERS):
            header = QtWidgets.QLabel(title)
            header.setEnabled(False)
            self._grid.addWidget(header, 0, column)
        for row, step in enumerate(self._steps, start=1):
            index = row - 1
            step_type = str(step.get("step_type") or "Static")

            name = QtWidgets.QLineEdit(str(step.get("name") or ""))
            name.setToolTip("The name a support or load gives as its Target step.")
            name.editingFinished.connect(lambda r=index, w=name: self._rename(r, w.text()))
            self._grid.addWidget(name, row, 0)

            kind = QtWidgets.QComboBox()
            options = list(STEP_TABLE_TYPES)
            if step_type not in options:
                options.append(step_type)
            for option in options:
                kind.addItem(option, option)
            kind.setCurrentIndex(max(0, kind.findData(step_type)))
            kind.setToolTip(
                "A Modal or Buckling step after the first one is taken about the state "
                "the steps before it left (a perturbation step)."
            )
            kind.currentIndexChanged.connect(
                lambda _i, r=index, w=kind: self._set_field(r, "step_type", w.currentData())
            )
            self._grid.addWidget(kind, row, 1)

            period = NumberEdit(step.get("time_period", 1.0), minimum=0.0)
            period.setFixedWidth(64)
            period.setEnabled(step_type not in UNTIMED_STEP_TYPES)
            period.setToolTip("Duration of the step; amplitudes in step time run over it.")
            period.committed.connect(lambda number, r=index: self._set_period(r, number))
            self._grid.addWidget(period, row, 2)

            nlgeom = QtWidgets.QCheckBox()
            nlgeom.setChecked(bool(step.get("nlgeom", False)))
            nlgeom.setEnabled(step_type not in UNTIMED_STEP_TYPES and step_type != "Heat Transfer")
            nlgeom.setToolTip("Geometric nonlinearity; once on, CalculiX keeps it in the later steps.")
            nlgeom.toggled.connect(lambda checked, r=index: self._set_field(r, "nlgeom", bool(checked)))
            self._grid.addWidget(nlgeom, row, 3)

            steady = QtWidgets.QCheckBox()
            steady.setChecked(bool(step.get("steady_state", True)))
            steady.setEnabled(step_type in THERMAL_STEP_TYPES)
            steady.setToolTip("Steady-state heat transfer; uncheck for transient time stepping.")
            steady.toggled.connect(lambda checked, r=index: self._set_field(r, "steady_state", bool(checked)))
            self._grid.addWidget(steady, row, 4)

            up = QtWidgets.QToolButton()
            up.setText("↑")
            up.setAutoRaise(True)
            up.setEnabled(index > 0)
            up.setToolTip("Solve this step one place earlier.")
            up.clicked.connect(lambda _checked=False, r=index: self._move_up(r))
            self._grid.addWidget(up, row, 5)

            remove = QtWidgets.QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip("Remove this step.")
            remove.clicked.connect(lambda _checked=False, r=index: self._remove(r))
            self._grid.addWidget(remove, row, 6)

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
