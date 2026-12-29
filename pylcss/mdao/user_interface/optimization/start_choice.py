# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Choose the design at which a search starts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.optimization.design_space import DesignSpace
from pylcss.mdao.optimization.models import Variable
from pylcss.mdao.steps import nearest_step
from pylcss.translation import tr
from pylcss.user_interface.common.choices import choose, chosen

from .number_field import NumberField
from .run_record import name_of

__all__ = ["StartChoice"]

_MIDPOINT, _LAST, _OWN = "default", "current", "own"
_VISIBLE_ROWS = 8


class StartChoice(QtWidgets.QWidget):
    """The midpoint of the ranges, the last result, or values that the user enters."""

    def __init__(self) -> None:
        super().__init__()
        self._variables: list[dict[str, Any]] = []
        self._values: dict[str, float] = {}  # entered by the user
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.combo = QtWidgets.QComboBox()
        # The panel stays as wide as it is, however long the entries are.
        self.combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setAccessibleName(tr("Starting point"))
        self.combo.addItem(tr("Midpoint of the ranges"), _MIDPOINT)
        self.combo.addItem(tr("Last result"), _LAST)
        self.combo.addItem(tr("Own values"), _OWN)
        self.combo.currentIndexChanged.connect(self._show_table)
        layout.addWidget(self.combo)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        layout.addWidget(self._scroll)
        self._show_table()

    def set_variables(self, variables: list[dict[str, Any]]) -> None:
        self._variables = variables
        known = bool(variables) and all("value" in item for item in variables)
        self.combo.model().item(self.combo.findData(_LAST)).setEnabled(known)
        if not known and chosen(self.combo) == _LAST:
            choose(self.combo, _MIDPOINT)
        self._show_table()

    def design(self, scaling_mode: str) -> np.ndarray:
        """The start in the units of the variables, inside their ranges."""
        space = self._space(scaling_mode)
        choice = chosen(self.combo)
        if choice == _MIDPOINT:
            return space.center()
        if choice == _LAST:
            values = [item["value"] for item in self._variables]
        else:
            values = self._own_values(space.center())
        return space.allowed(values)

    def stored(self) -> dict[str, Any]:
        """For a project file."""
        return {"choice": chosen(self.combo), "values": dict(self._values)}

    def restore(self, stored: Mapping[str, Any]) -> None:
        self._values = {name: float(value) for name, value in stored["values"].items()}
        choose(self.combo, stored["choice"])
        self._show_table()

    def _space(self, scaling_mode: str) -> DesignSpace:
        return DesignSpace(
            [Variable.read(item) for item in self._variables], scaling_mode
        )

    def _own_values(self, default: Sequence[float]) -> list[float]:
        return [
            self._values.get(item["name"], item.get("value", float(value)))
            for item, value in zip(self._variables, default)
        ]

    def _show_table(self) -> None:
        own = chosen(self.combo) == _OWN and bool(self._variables)
        self._scroll.setVisible(own)
        if not own:
            return
        content = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(content)
        form.setContentsMargins(0, 0, 4, 0)
        form.setVerticalSpacing(4)
        space = self._space("auto")
        values = space.allowed(self._own_values(space.center()))
        for item, value in zip(self._variables, values):
            # What is shown stays the start, also after a run has a new last result.
            self._values.setdefault(item["name"], float(value))
            field = NumberField(float(value), lambda number, item=item: _check(item, number))
            field.setAccessibleName(name_of(item))
            field.committed.connect(
                lambda number, name=item["name"]: self._values.__setitem__(name, number)
            )
            unit = item.get("unit")
            label = name_of(item) if unit in (None, "", "-") else f"{name_of(item)} ({unit})"
            form.addRow(label, field)
        self._scroll.setWidget(content)
        height = content.sizeHint().height()
        rows = max(1, len(self._variables))
        self._scroll.setFixedHeight(int(height * min(1.0, _VISIBLE_ROWS / rows)) + 2)


def _check(item: Mapping[str, Any], value: float) -> None:
    if not item["min"] <= value <= item["max"]:
        raise ValueError(f"Enter a value between {item['min']:g} and {item['max']:g}.")
    if step := item.get("step"):
        nearest = float(nearest_step(value, item["min"], item["max"], step))
        if not np.isclose(value, nearest, rtol=1e-9, atol=1e-9 * step):
            raise ValueError(f"The step is {step:g}. The nearest value is {nearest:g}.")
