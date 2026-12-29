# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The tables of the Sensitivity page. Ctrl+C copies the selected cells for a spreadsheet."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.sensitivity import SobolResult
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, series_color

from ..name_column import LabelDelegate, name_item
from .labels import index_text, trend_label

__all__ = ["HeatTable", "IndexTable"]

_LEAST_NAME_WIDTH = 110
_NUMBER = QtCore.Qt.ItemDataRole.UserRole
_SELECTION = QtCore.QItemSelectionModel.SelectionFlag


class _ResultTable(QtWidgets.QTableWidget):
    """A table that is only read."""

    def __init__(self) -> None:
        super().__init__()
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setTabKeyNavigation(False)  # Tab leaves the table
        copy = QtGui.QAction(tr("Copy"), self)
        copy.setShortcut(QtGui.QKeySequence.Copy)
        copy.setShortcutContext(QtCore.Qt.WidgetShortcut)
        copy.triggered.connect(self.copy_selection)
        copy_all = QtGui.QAction(tr("Copy the whole table"), self)
        copy_all.triggered.connect(self.copy_all)
        self.addActions([copy, copy_all])
        self.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)

    def copy_selection(self) -> None:
        cells = self.selectedIndexes()
        if cells:
            self._copy(sorted({cell.row() for cell in cells}), sorted({cell.column() for cell in cells}))

    def copy_all(self) -> None:
        self._copy(range(self.rowCount()), range(self.columnCount()))

    def _copy(self, rows: Sequence[int], columns: Sequence[int]) -> None:
        def text(item: QtWidgets.QTableWidgetItem | None) -> str:
            return item.text().replace("\n", " ") if item is not None else ""

        named = not self.verticalHeader().isHidden()
        lines = [([""] if named else []) + [text(self.horizontalHeaderItem(column)) for column in columns]]
        lines += [
            ([text(self.verticalHeaderItem(row))] if named else []) + [text(self.item(row, column)) for column in columns]
            for row in rows
        ]
        QtWidgets.QApplication.clipboard().setText("\n".join("\t".join(line) for line in lines))


class _NumberItem(QtWidgets.QTableWidgetItem):
    """A cell that sorts by its number."""

    def __init__(self, text: str, number: float) -> None:
        super().__init__(text)
        self.setData(_NUMBER, float(number))

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        return self.data(_NUMBER) < other.data(_NUMBER)


class IndexTable(_ResultTable):
    """The indices of every input on one output."""

    input_chosen = QtCore.Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.labels: dict[str, str] = {}  # of the inputs
        self.setColumnCount(5)
        self.setItemDelegateForColumn(0, LabelDelegate(self))
        self.setHorizontalHeaderLabels([
            tr("Design variable"), tr("Total order (ST)"), tr("First order (S1)"), tr("Interactions (ST \u2212 S1)"), tr("Trend"),
        ])
        self.horizontalHeaderItem(1).setToolTip(tr("\u00b1 is half the width of the 95% confidence interval."))
        self.horizontalHeaderItem(2).setToolTip(tr("\u00b1 is half the width of the 95% confidence interval."))
        self.horizontalHeaderItem(4).setToolTip(tr("Mean of the quantity of interest while the design variable increases"))
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.verticalHeader().setVisible(False)
        header = self.horizontalHeader()
        header.setMinimumSectionSize(90)
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Fixed)
        header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.currentCellChanged.connect(self._on_current_changed)

    def show_result(self, result: SobolResult) -> None:
        trends = result.effects.trends if result.effects is not None else None
        self.setColumnHidden(4, trends is None)
        with QtCore.QSignalBlocker(self):
            self.setSortingEnabled(False)
            self.setRowCount(len(result.inputs))
            for index, name in enumerate(result.inputs):
                cells = [
                    name_item(name, self.labels.get(name, "")),
                    _NumberItem(index_text(result.total[index], result.total_spread[index]), result.total[index]),
                    _NumberItem(index_text(result.first[index], result.first_spread[index]), result.first[index]),
                    _NumberItem(index_text(result.total[index] - result.first[index]),
                                result.total[index] - result.first[index]),
                    QtWidgets.QTableWidgetItem(trend_label(trends[index]) if trends else ""),
                ]
                cells[0].setData(_NUMBER, index)
                for column, cell in enumerate(cells):
                    self.setItem(index, column, cell)
            self.setSortingEnabled(True)
            self.sortByColumn(1, QtCore.Qt.DescendingOrder)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        """The names take the room that is left. A stretched column would not shrink with the window."""
        super().resizeEvent(event)
        others = sum(self.columnWidth(column) for column in range(1, self.columnCount()))
        self.setColumnWidth(0, max(self.viewport().width() - others, _LEAST_NAME_WIDTH))

    def choose(self, index: int) -> None:
        """Select the row of an input."""
        with QtCore.QSignalBlocker(self):
            for row in range(self.rowCount()):
                if self.item(row, 0).data(_NUMBER) == index:
                    self.setCurrentCell(row, max(self.currentColumn(), 0), _SELECTION.ClearAndSelect | _SELECTION.Rows)

    def _on_current_changed(self, row: int, _column: int, previous: int, _previous_column: int) -> None:
        if row >= 0 and row != previous:
            self.input_chosen.emit(self.item(row, 0).data(_NUMBER))


class _CellFrame(QtWidgets.QStyledItemDelegate):
    """Marks the chosen cell with a frame, because its color is the information."""

    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex) -> None:
        chosen = bool(option.state & QtWidgets.QStyle.State_Selected)
        option.state &= ~(QtWidgets.QStyle.State_Selected | QtWidgets.QStyle.State_HasFocus)
        super().paint(painter, option, index)
        if chosen:
            painter.setPen(QtGui.QPen(QtGui.QColor(COLORS["text_main"]), 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(option.rect.adjusted(1, 1, -1, -1))


def _luminance(color: QtGui.QColor) -> float:
    """Relative luminance of WCAG; black and white text are equally readable at 0.18."""
    linear = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in color.getRgbF()[:3]]
    return float(np.dot(linear, (0.2126, 0.7152, 0.0722)))


class HeatTable(_ResultTable):
    """Shares of variance as colored cells: the darker the color, the larger the share."""

    cell_chosen = QtCore.Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setShowGrid(False)
        self.setItemDelegate(_CellFrame(self))
        self.horizontalHeader().setMinimumSectionSize(48)
        self.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.currentCellChanged.connect(self._on_current_changed)

    def show_shares(self, rows: Sequence[str], columns: Sequence[str], shares: np.ndarray, tips: Sequence[Sequence[str]]) -> None:
        with QtCore.QSignalBlocker(self):
            self.clear()
            self.setRowCount(len(rows))
            self.setColumnCount(len(columns))
            self.setVerticalHeaderLabels(list(rows))
            self.setHorizontalHeaderLabels(list(columns))
            for column, name in enumerate(columns):
                self.horizontalHeaderItem(column).setToolTip(name)
            for row in range(len(rows)):
                for column in range(len(columns)):
                    share = shares[row, column]
                    item = QtWidgets.QTableWidgetItem(f"{max(share, 0.0):.2f}" if np.isfinite(share) else "")
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
                    item.setToolTip(tips[row][column])
                    if np.isfinite(share):
                        self._paint(item, share)
                    else:
                        item.setFlags(QtCore.Qt.NoItemFlags)
                    self.setItem(row, column, item)
            self._fit_columns()

    def _paint(self, item: QtWidgets.QTableWidgetItem, share: float) -> None:
        strength = float(np.clip(share, 0.0, 1.0)) ** 0.7
        empty, full = self.palette().base().color().getRgb()[:3], QtGui.QColor(series_color(0)).getRgb()[:3]
        color = QtGui.QColor(*(round(low + strength * (high - low)) for low, high in zip(empty, full)))
        item.setBackground(color)
        if share < 0.005:
            item.setForeground(QtGui.QColor(COLORS["text_disabled"]))
        else:
            item.setForeground(QtGui.QColor("#ffffff" if _luminance(color) < 0.18 else "#000000"))

    def _fit_columns(self) -> None:
        """Share the width among the columns, or scroll if the names need more."""
        header = self.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        needed = header.length()
        room = self.viewport().width()
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch if needed <= room else QtWidgets.QHeaderView.ResizeToContents
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit_columns()

    def choose(self, row: int, column: int) -> None:
        with QtCore.QSignalBlocker(self):
            self.setCurrentCell(row, column)

    def _on_current_changed(self, row: int, column: int, _previous: int, _previous_column: int) -> None:
        if row >= 0 and column >= 0:
            self.cell_chosen.emit(row, column)
