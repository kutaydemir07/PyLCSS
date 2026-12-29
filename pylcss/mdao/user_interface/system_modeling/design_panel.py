# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""One design: type the inputs, evaluate the model and read every value of it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import logging
import math

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.array_run import failure_text
from pylcss.mdao.system_modeling.compilation import ModelCompilationError
from pylcss.mdao.system_modeling.single_design import DesignResult, DesignValue, SingleDesign, start_value
from pylcss.mdao.system_modeling.types import InputSpec, SystemRecord
from pylcss.mdao.system_modeling.units import convert_value, is_specified_unit
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.theme_manager import COLORS
from pylcss.user_interface.common.ui_kit import Notice, field_hint

from ..name_column import LabelDelegate, name_item
from .value_text import number_text, read_number, unit_text

__all__ = ["DesignPanel", "value_text"]

logger = logging.getLogger(__name__)

_NAME, _VALUE, _UNIT = range(3)
_MOST_ROWS = 14
_FAST = 0.3  # seconds; a model this fast follows every typed value


class _Worker(QtCore.QThread):
    """Evaluates outside the GUI thread; then ``result`` or ``error`` is set."""

    def __init__(self, design: SingleDesign, inputs: Mapping[str, float]) -> None:
        super().__init__()
        self.design, self._inputs = design, dict(inputs)
        self.result: DesignResult | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.result = self.design.evaluate(self._inputs)
        except Exception as exc:
            logger.exception("Could not evaluate the design")
            self.error = failure_text(exc)


class DesignPanel(QtWidgets.QWidget):
    """The values of one design: inputs to type, then outputs and what is between them."""

    requested = QtCore.Signal()  # by the person; :meth:`start` evaluates once the code may run
    changed = QtCore.Signal()  # the values are new or gone, or a run began or ended

    def __init__(self) -> None:
        super().__init__()
        self._design: SingleDesign | None = None
        self._inputs: list[InputSpec] = []
        self._typed: dict[str, float] = {}
        self._result: DesignResult | None = None
        self._worker: _Worker | None = None

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setAccessibleName(tr("Values of the design"))
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().hide()
        self.table.setWordWrap(False)
        self.table.setItemDelegateForColumn(_NAME, LabelDelegate(self.table))
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_NAME, QtWidgets.QHeaderView.Stretch)
        self.table.itemChanged.connect(self._on_typed)
        self.button = QtWidgets.QPushButton(tr("Evaluate"))
        self.button.clicked.connect(lambda _checked=False: self.requested.emit())
        self._state = field_hint("")
        self._problem = Notice()
        self._problem.hide()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.button)
        row.addWidget(self._state, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.table)
        layout.addLayout(row)
        layout.addWidget(self._problem)

    # -- the model ---------------------------------------------------------------
    def follow(self, systems: Sequence[SystemRecord]) -> None:
        """Take the inputs of the systems; results stay until something else is calculated."""
        try:
            design = SingleDesign(systems) if systems else None
        except (ModelCompilationError, ValueError):
            design = None
        if design == self._design:
            return
        self._design = design
        self._inputs = design.inputs if design is not None else []
        self._forget_result()

    def has_model(self) -> bool:
        """Whether the systems can be evaluated at all."""
        return self._design is not None

    @property
    def is_ready(self) -> bool:
        return self.has_model() and not self.running

    @property
    def running(self) -> bool:
        return self._worker is not None

    def inputs(self) -> dict[str, float]:
        """The typed values; an input that was not typed is in the middle of its range."""
        return {spec["name"]: self._typed.get(spec["name"], start_value(spec)) for spec in self._inputs}

    def values(self) -> dict[str, DesignValue]:
        """Every value of the last evaluation, or nothing if it does not belong to the model."""
        if self._result is None:
            return {}
        given = (DesignValue(spec["name"], str(spec.get("unit", "-")), value)
                 for spec, value in zip(self._inputs, self.inputs().values()))
        return {value.name: value for value in (*given, *self._result.values)}

    # -- a run -------------------------------------------------------------------
    def start(self) -> None:
        """Evaluate the typed inputs."""
        if not self.is_ready:
            return
        worker = self._worker = _Worker(self._design, self.inputs())
        worker.finished.connect(lambda: self._finish(worker))
        worker.finished.connect(worker.deleteLater)
        self._problem.hide()
        self._state.setText(tr("Running\u2026"))
        self.button.setEnabled(False)
        worker.start()
        self.changed.emit()

    def _finish(self, worker: _Worker) -> None:
        self._worker = None
        if worker.design != self._design:  # the model changed meanwhile
            self._forget_result()
            return
        self._result = worker.result
        self._show()
        if worker.result is not None:
            self._state.setText(_duration(worker.result.seconds))
        else:
            self._state.setText("")
            self._problem.show_lines([tr_message(worker.error)])
        self.changed.emit()

    def _forget_result(self) -> None:
        self._result = None
        self._state.setText("")
        self._problem.hide()
        self._show()
        self.changed.emit()

    # -- the table ---------------------------------------------------------------
    def _show(self) -> None:
        self.button.setEnabled(self.is_ready)
        results = self._result.values if self._result is not None else ()
        groups = [
            (tr("Design variables"), [DesignValue(spec["name"], str(spec.get("unit", "-")), value,
                                        float(spec["min"]), float(spec["max"]), spec.get("label", ""))
                            for spec, value in zip(self._inputs, self.inputs().values())]),
            (tr("Quantities of interest"), [value for value in results if not value.inner]),
            (tr("Intermediate variables"), [value for value in results if value.inner]),
        ]
        row, titles = self.table.currentRow(), {}
        with QtCore.QSignalBlocker(self.table):
            self.table.clearSpans()
            self.table.setRowCount(0)
            for title, values in groups:
                if values:
                    titles[title] = self._add_title(title)
                for value in values:
                    self._add_value(value, editable=title == groups[0][0])
            if 0 <= row < self.table.rowCount():
                self.table.setCurrentCell(row, _VALUE)
            elif results:
                self.table.scrollToItem(titles[groups[1][0]], QtWidgets.QAbstractItemView.PositionAtTop)
        rows = min(self.table.rowCount(), _MOST_ROWS)
        height = sum(self.table.rowHeight(row) for row in range(rows))
        self.table.setFixedHeight(height + 2 * self.table.frameWidth())

    def _add_title(self, title: str) -> QtWidgets.QTableWidgetItem:
        row = self.table.rowCount()
        self.table.insertRow(row)
        item = QtWidgets.QTableWidgetItem(title)
        item.setFlags(QtCore.Qt.ItemIsEnabled)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.table.setItem(row, _NAME, item)
        self.table.setSpan(row, _NAME, 1, 3)
        return item

    def _add_value(self, value: DesignValue, *, editable: bool) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = name_item(value.name, value.label)
        number = QtWidgets.QTableWidgetItem(number_text(value.value, 5))
        number.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        limits = _limits_text(value)
        for item in (name, number):
            item.setToolTip("\n".join(filter(None, (value.name, value.label, limits))))
        if not value.is_kept:
            number.setForeground(QtGui.QColor(COLORS["danger"]))
        plain = QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable
        name.setFlags(plain)
        number.setFlags(plain | QtCore.Qt.ItemIsEditable if editable else plain)
        unit = QtWidgets.QTableWidgetItem(unit_text(value.unit))
        unit.setFlags(plain)
        for column, item in enumerate((name, number, unit)):
            self.table.setItem(row, column, item)

    def _on_typed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Take a typed input; a fast model that ran before runs again at once."""
        name = self.table.item(item.row(), _NAME).text()
        value = read_number(item.text())
        again = value is not None and self._result is not None and self._result.seconds < _FAST
        if value is not None:
            self._typed[name] = value
        if again:
            self.start()
        elif value is not None:
            self._forget_result()
        else:
            self._show()


def value_text(value: DesignValue, unit: str) -> str:
    """The value as a card shows it, in the unit of that card."""
    if is_specified_unit(unit) and is_specified_unit(value.unit):
        value = replace(value, value=convert_value(value.value, value.unit, unit))
    return f"{number_text(value.value, 5)} {unit_text(unit)}".rstrip()


def _limits_text(value: DesignValue) -> str:
    lower, upper = (number_text(limit) for limit in (value.lower, value.upper))
    if math.isfinite(value.lower) and math.isfinite(value.upper):
        return tr("{lower} to {upper}", lower=lower, upper=upper)
    if math.isfinite(value.upper):
        return f"\u2264 {upper}"
    return f"\u2265 {lower}" if math.isfinite(value.lower) else ""


def _duration(seconds: float) -> str:
    return tr("{time} ms", time=f"{seconds * 1000:.2g}") if seconds < 1 else tr("{time} s", time=f"{seconds:.2g}")
