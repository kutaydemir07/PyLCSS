# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The tables below the plots: ranges of the design variables and limits of the outputs.

The shared ``DesignProblem`` is the only place where they live. The tables are a view on
it: a valid edit is written at once, an invalid one stays in its cell, marked, and blocks
new runs until it is corrected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.user_interface.name_column import LabelDelegate, name_item
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS

from .limits import check_range, number_text, range_text, read_number, short_number

__all__ = ["InputsTable", "LimitsTable", "OutputsTable", "fit_to_rows"]

_INVALID_BRUSH = QtGui.QColor(229, 83, 75, 110)
_ROW_HEIGHT = 30
_READ_ONLY = QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEnabled
_BAR = QtCore.Qt.UserRole  # what the range bar of a cell shows


def fit_to_rows(table: QtWidgets.QTableWidget, most: int = 8) -> None:
    """Make a table in the settings as tall as its rows; more than *most* scroll."""
    table.setSizeAdjustPolicy(QtWidgets.QAbstractItemView.AdjustToContents)
    table.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    # Set here, because the style changes the height of the rows only once they are shown.
    table.verticalHeader().setDefaultSectionSize(_ROW_HEIGHT)
    table.setMinimumHeight(0)
    table.setMaximumHeight((most + 1) * _ROW_HEIGHT)


class LimitsTable(QtWidgets.QTableWidget):
    """Name, unit and two limits of the variables or outputs of a problem."""

    edited = QtCore.Signal()  # the problem was changed, or a cell cannot be used

    NAME, UNIT, MIN, MAX = range(4)
    _finite = False  # whether both limits need a number

    def __init__(self, limits: Sequence[str] | None = None, more: Sequence[str] = ()) -> None:
        headers = [tr("Name"), tr("Unit"), *(limits or (tr("Lower limit"), tr("Upper limit"))), *more]
        super().__init__(0, len(headers))
        self.items: list[dict[str, Any]] = []
        self._messages: dict[tuple[int, int], str] = {}
        self.setHorizontalHeaderLabels(headers)
        self.verticalHeader().hide()
        self.setItemDelegateForColumn(self.NAME, LabelDelegate(self))
        self.setTextElideMode(QtCore.Qt.ElideMiddle)  # names often differ only at the end
        self.setStyleSheet("QHeaderView::section, QTableView::item { padding: 4px 6px; }")
        header = self.horizontalHeader()
        header.setMinimumSectionSize(40)
        header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.NAME, QtWidgets.QHeaderView.Stretch)
        if not self._finite:
            for column in (self.MIN, self.MAX):
                self.horizontalHeaderItem(column).setToolTip(tr("An empty limit means no limit."))
        self.itemChanged.connect(self._on_item_changed)

    # -- cells that cannot be used -----------------------------------------------------
    def first_error(self) -> str:
        """Why no run can start, or an empty string."""
        for (row, column), message in self._messages.items():
            header = self.horizontalHeaderItem(column).text().lower()
            return f"{self.item(row, self.NAME).text()}, {header}: {message}"
        return ""

    def _mark(self, row: int, column: int, message: str, *, blocks: bool = True) -> None:
        """Highlight a cell with an error text, or clear the highlight."""
        item = self.item(row, column)
        with QtCore.QSignalBlocker(self):
            item.setBackground(_INVALID_BRUSH if message else QtGui.QBrush())
            item.setToolTip(message)
        if message and blocks:
            self._messages[row, column] = message
        else:
            self._messages.pop((row, column), None)

    # -- problem to table --------------------------------------------------------------
    def fill(self, items: list[dict[str, Any]], *, anew: bool = False) -> None:
        """Show the problem; cells that wait for a correction stay, unless it is another problem."""
        if anew:
            self._messages.clear()
        self.items = items
        with QtCore.QSignalBlocker(self):
            self.setRowCount(len(items))
            for row, item in enumerate(items):
                self._show_name(row, item)
                self._show(row, self.UNIT, item.get("unit") or "-")
                if not any((row, column) in self._messages for column in (self.MIN, self.MAX)):
                    for column, key in ((self.MIN, "min"), (self.MAX, "max")):
                        self._show(row, column, _limit_text(item[key]), editable=True)
                self._fill_row(row, item)

    def _show_name(self, row: int, item: Mapping[str, Any]) -> None:
        name = item.get("display_name") or item["name"]
        cell = name_item(name, item.get("label") or "")
        cell.setToolTip(cell.toolTip() or name)
        cell.setFlags(_READ_ONLY)
        self.setItem(row, self.NAME, cell)

    def _fill_row(self, row: int, item: dict[str, Any]) -> None:
        """Show what only this kind of table has."""

    def _show(self, row: int, column: int, text: str, *, editable: bool = False) -> QtWidgets.QTableWidgetItem:
        """Create or update one cell; an unchanged cell is left alone."""
        item = self.item(row, column)
        if item is None:
            item = QtWidgets.QTableWidgetItem()
            self.setItem(row, column, item)
        if item.text() != text:
            item.setText(text)
        item.setFlags(_READ_ONLY | QtCore.Qt.ItemIsEditable if editable else _READ_ONLY)
        return item

    def mark_changes(self, base: Sequence[Mapping[str, Any]]) -> None:
        """Print the limits in bold that differ from those of *base*."""
        with QtCore.QSignalBlocker(self):
            for row, (item, original) in enumerate(zip(self.items, base)):
                for column, key in ((self.MIN, "min"), (self.MAX, "max")):
                    cell = self.item(row, column)
                    _set_bold(cell, item[key] != original[key])
                    if (row, column) not in self._messages:
                        text = _limit_text(original[key]) or tr("none")
                        cell.setToolTip(tr("Limit of the problem: {limit}", limit=text))

    # -- table to problem --------------------------------------------------------------
    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() in (self.MIN, self.MAX):
            self._read_limits(item.row())
            self.edited.emit()
        else:
            self._read_cell(item.row(), item.column())

    def _read_cell(self, row: int, column: int) -> None:
        """Take over an edit in a column that only this kind of table has."""

    def _read_limits(self, row: int) -> None:
        """Take over one lower/upper pair, or mark what is wrong with it."""
        columns = (self.MIN, self.MAX)
        values, errors = check_range(*(self.item(row, column).text() for column in columns), finite=self._finite)
        for side, column in enumerate(columns):
            self._mark(row, column, errors.get(side, ""))
        if values is None:
            return
        item = self.items[row]
        item["min"], item["max"] = values
        with QtCore.QSignalBlocker(self):
            for column, value in zip(columns, values):
                self._show(row, column, _limit_text(value), editable=True)


class InputsTable(LimitsTable):
    """The design range and the solution range of every design variable."""

    box_edited = QtCore.Signal(int, float, float)  # row, low, high
    held = QtCore.Signal(int, object)  # row, and the range to keep or None

    STEP, SOL_MIN, SOL_MAX, HOLD, RANGE = range(4, 9)
    _finite = True

    def __init__(self) -> None:
        super().__init__(
            (tr("Design min"), tr("Design max")),
            (tr("Step"), tr("Solution min"), tr("Solution max"), tr("Hold"), tr("Range")),
        )
        self.horizontalHeaderItem(self.HOLD).setToolTip(
            tr("Keep this range in the next run and compute only the others.")
        )
        self.horizontalHeader().setSectionResizeMode(self.RANGE, QtWidgets.QHeaderView.Fixed)
        self.setColumnWidth(self.RANGE, 110)
        self.setItemDelegateForColumn(self.RANGE, _RangeBar(self))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        # The bars must not squeeze the names.
        self.setColumnHidden(self.RANGE, event.size().width() < 600)
        super().resizeEvent(event)

    def _fill_row(self, row: int, item: dict[str, Any]) -> None:
        step = item.get("step")
        self._show(row, self.STEP, number_text(float(step)) if step else "")

    def fill(self, items: list[dict[str, Any]], *, anew: bool = False) -> None:
        super().fill(items, anew=anew)
        self.setColumnHidden(self.STEP, not any(item.get("step") for item in items))

    def show_boxes(
        self,
        boxes: Sequence[tuple[str, str, np.ndarray]],
        held: Sequence[bool],
        *,
        editable: bool,
        common: bool = False,
        spread: np.ndarray | None = None,
    ) -> None:
        """Show the name, color and ranges of the boxes on the plots, or the *common* ranges of variants.

        A range that is NaN is not known. *spread* holds the smallest and largest value that
        other seeds gave for each side.
        """
        for column, own, shared in ((self.SOL_MIN, tr("Solution min"), tr("Common min")),
                                    (self.SOL_MAX, tr("Solution max"), tr("Common max"))):
            self.horizontalHeaderItem(column).setText(shared if common else own)
        with QtCore.QSignalBlocker(self):
            for row, item in enumerate(self.items):
                ranges = [
                    (name, color, *map(float, bounds[row])) for name, color, bounds in boxes
                    if bounds[row, 0] <= bounds[row, 1]
                ]
                differ = len({(low, high) for _name, _color, low, high in ranges}) > 1
                sides = None if spread is None else spread[row]
                self._show_solution(row, ranges, differ, editable, sides)
                hold = self._show(row, self.HOLD, "")
                # Boxes that differ leave no single range to hold.
                hold.setFlags(QtCore.Qt.ItemIsUserCheckable if differ
                              else QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
                hold.setCheckState(QtCore.Qt.Checked if held[row] else QtCore.Qt.Unchecked)
                hold.setToolTip(self.horizontalHeaderItem(self.HOLD).toolTip())
                self._show(row, self.RANGE, "").setData(_BAR, (item["min"], item["max"], ranges, sides))

    def _show_solution(
        self, row: int, ranges: list[tuple], differ: bool, editable: bool, spread: np.ndarray | None
    ) -> None:
        for side, column in enumerate((self.SOL_MIN, self.SOL_MAX)):
            text = tr("varies") if differ else short_number(ranges[0][2 + side]) if ranges else ""
            cell = self._show(row, column, text, editable=editable)
            self._mark(row, column, "", blocks=False)
            _set_bold(cell, bool(ranges) and not differ)
            if differ:
                cell.setToolTip("\n".join(
                    f"{name}: {range_text(low, high)}" for name, _color, low, high in ranges))
            elif spread is not None:
                low, high = spread[2 * side:2 * side + 2]
                cell.setToolTip(tr("All seeds: {range}", range=range_text(low, high)))

    def _read_cell(self, row: int, column: int) -> None:
        if column == self.HOLD:
            wanted = self.item(row, column).checkState() == QtCore.Qt.Checked
            self.held.emit(row, tuple(self._solution(row)) if wanted else None)
        elif column in (self.SOL_MIN, self.SOL_MAX):
            self._read_solution(row, column)

    def _solution(self, row: int) -> list[float]:
        """The range that the row shows; without one, the design range."""
        low, high, ranges, _spread = self.item(row, self.RANGE).data(_BAR)
        return [ranges[0][2], ranges[0][3]] if ranges else [low, high]

    def _read_solution(self, row: int, column: int) -> None:
        """Take over one side of the box, or mark what is wrong with it."""
        item, side, sides = self.items[row], column - self.SOL_MIN, self._solution(row)
        try:
            sides[side] = read_number(self.item(row, column).text())
            if not item["min"] <= sides[side] <= item["max"]:
                raise ValueError(tr("Outside the design range {low} to {high}.",
                                    low=number_text(item["min"]), high=number_text(item["max"])))
            if sides[0] > sides[1]:
                raise ValueError(tr("The lower side of the box is above the upper side."))
        except ValueError as exc:
            self._mark(row, column, str(exc), blocks=False)
        else:
            self.box_edited.emit(row, *sides)


class OutputsTable(LimitsTable):
    """The limits and the objective of every output, and which values the box allows."""

    GOAL, WEIGHT, LOWEST, HIGHEST = range(4, 8)

    def __init__(self) -> None:
        super().__init__(more=(tr("Objective"), tr("Weight"), tr("Lowest in box"), tr("Highest in box")))
        for column in (self.LOWEST, self.HIGHEST):
            self.horizontalHeaderItem(column).setToolTip(tr("Of the designs with which the box was tested"))
        self.setItemDelegateForColumn(self.GOAL, _WholeCell(self))
        self.show_reached(None)

    def fill(self, items: list[dict[str, Any]], *, anew: bool = False) -> None:
        super().fill(items, anew=anew)
        objectives = sum(bool(item.get("minimize") or item.get("maximize")) for item in items)
        weights = any(column == self.WEIGHT for _row, column in self._messages)
        self.setColumnHidden(self.WEIGHT, objectives < 2 and not weights)

    def _fill_row(self, row: int, item: dict[str, Any]) -> None:
        goal = self.cellWidget(row, self.GOAL)
        if goal is None:
            goal = _GoalChoice()
            goal.addItems(["-", tr("Minimize"), tr("Maximize")])
            goal.setAccessibleName(tr("Objective"))
            goal.activated.connect(lambda index, row=row: self._choose_goal(row, index))
            self.setCellWidget(row, self.GOAL, goal)
        goal.setCurrentIndex(1 if item.get("minimize") else 2 if item.get("maximize") else 0)
        if (row, self.WEIGHT) not in self._messages:
            self._show(row, self.WEIGHT, number_text(float(item.get("weight", 1.0))), editable=True)

    def show_reached(self, reached: np.ndarray | None) -> None:
        """Show the smallest and largest value of every output in the box."""
        with QtCore.QSignalBlocker(self):
            for side, column in enumerate((self.LOWEST, self.HIGHEST)):
                self.setColumnHidden(column, reached is None)
                for row in range(self.rowCount()):
                    self._show(row, column, "" if reached is None else short_number(float(reached[row, side])))

    def _choose_goal(self, row: int, index: int) -> None:
        self.items[row]["minimize"], self.items[row]["maximize"] = index == 1, index == 2
        self.edited.emit()

    def _read_cell(self, row: int, column: int) -> None:
        if column != self.WEIGHT:
            return
        message = ""
        try:
            weight = read_number(self.item(row, column).text())
            if not 0.0 <= weight < float("inf"):
                raise ValueError(tr("Enter a weight of zero or more."))
            self.items[row]["weight"] = weight
        except ValueError as exc:
            message = str(exc)
        self._mark(row, column, message)
        self.edited.emit()


class _GoalChoice(QtWidgets.QComboBox):
    """A list box that looks like its cell."""

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet("QComboBox { border: none; background: transparent; padding: 0 6px; }")


class _WholeCell(QtWidgets.QStyledItemDelegate):
    """Without the padding of the cells, which would shift and cut a widget in one."""

    def updateEditorGeometry(self, editor, option, index) -> None:  # noqa: N802 - Qt API
        editor.setGeometry(option.rect)


def _limit_text(value: float) -> str:
    """Text for a limit, which is empty where there is none."""
    return number_text(float(value)) if np.isfinite(value) else ""


def _set_bold(cell: QtWidgets.QTableWidgetItem, bold: bool) -> None:
    font = cell.font()
    font.setBold(bold)
    cell.setFont(font)


class _RangeBar(QtWidgets.QStyledItemDelegate):
    """Draws the design range as a gray line and every box in it, one below the other."""

    _TALLEST = 6.0  # of one bar

    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex) -> None:
        super().paint(painter, option, index)
        data = index.data(_BAR)
        if data is None or not data[1] > data[0]:
            return
        low, high, ranges, spread = data
        area = QtCore.QRectF(option.rect).adjusted(6, 4, -6, -4)
        height = min(self._TALLEST, (area.height() + 1.0) / max(1, len(ranges)) - 1.0)
        top = area.center().y() - (len(ranges) * (height + 1.0) - 1.0) / 2.0 if ranges else area.center().y() - height / 2.0

        def place(value: float) -> float:
            return area.left() + min(max((value - low) / (high - low), 0.0), 1.0) * area.width()

        colors = COLORS
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        for number in range(max(1, len(ranges))):
            row = QtCore.QRectF(area.left(), top + number * (height + 1.0), area.width(), height)
            painter.setBrush(QtGui.QColor(colors["border"]))
            painter.drawRoundedRect(row, height / 2.0, height / 2.0)
            if not ranges:
                break
            _name, color, first, last = ranges[number]
            start, end = place(first), place(last)
            painter.setBrush(QtGui.QColor(color or colors["text_main"]))
            painter.drawRoundedRect(QtCore.QRectF(start, row.top(), max(2.0, end - start), height), height / 2.0, height / 2.0)
        if spread is not None:
            painter.setPen(QtGui.QPen(QtGui.QColor(colors["text_dim"]), 1.0))
            for first, last in (sides for sides in (spread[:2], spread[2:]) if sides[0] < sides[1]):
                y = area.center().y() + self._TALLEST
                painter.drawLine(QtCore.QPointF(place(first), y), QtCore.QPointF(place(last), y))
        painter.restore()
