# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The table with the values of one design."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import N_, tr
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.language import KeptDelegate
from pylcss.user_interface.common.theme_manager import COLORS

from ..name_column import LabelDelegate, name_item
from .result_rows import ResultRow, short_value

__all__ = ["COLUMNS", "DesignTable", "cell_texts", "copy_selection"]

COLUMNS = (N_("Quantity"), N_("Start"), N_("Result"), N_("Unit"), N_("Limits"), N_("Remark"))
_NAME, _START, _RESULT, _LIMITS, _REMARK = 0, 1, 2, 4, 5
_PLACE = QtCore.Qt.UserRole + 1
_BAR_HEIGHT = 3


def cell_texts(row: ResultRow) -> list[str]:
    values = [
        value if isinstance(value, str) else short_value(value) if np.isfinite(value) else "-"
        for value in (row.start, row.value)
    ]
    return [row.quantity, *values, row.unit, row.limits, row.note]


class DesignTable(QtWidgets.QTableWidget):
    def __init__(self, empty_text: str) -> None:
        super().__init__(0, len(COLUMNS))
        self.setHorizontalHeaderLabels([tr(name) for name in COLUMNS])
        header = self.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        header.setHighlightSections(False)
        header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setItemDelegateForColumn(_NAME, LabelDelegate(self))
        self.setItemDelegateForColumn(_LIMITS, _PlaceDelegate(self))
        self._rows: list[ResultRow] = []
        self._empty = EmptyStateOverlay(self.viewport(), empty_text, lambda: not self._rows)

    def show_rows(self, rows: Sequence[ResultRow]) -> None:
        self._rows = list(rows)
        self.clearSpans()
        self.setRowCount(len(rows))
        self.setColumnHidden(_START, all(row.start == "" for row in rows))
        danger = QtGui.QColor(COLORS["danger"])
        for index, row in enumerate(rows):
            for column, text in enumerate(cell_texts(row)):
                item = name_item(text, row.label) if column == _NAME else QtWidgets.QTableWidgetItem(text)
                if row.header:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setFlags(QtCore.Qt.ItemIsEnabled)
                if row.violated and column in (_NAME, _RESULT, _REMARK):
                    item.setForeground(danger)
                if column == _LIMITS:
                    item.setData(_PLACE, row.place)
                self.setItem(index, column, item)
            if row.header:
                self.setSpan(index, 0, 1, len(COLUMNS))
        self._fit_last_column()
        self._empty.refresh()

    def _fit_last_column(self) -> None:
        """The last column fills the table, but is never too narrow for its text."""
        header = self.horizontalHeader()
        others = sum(header.sectionSize(column) for column in range(_REMARK))
        needed = self.sizeHintForColumn(_REMARK)
        header.setStretchLastSection(others + needed <= self.viewport().width())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit_last_column()

    def show_theme(self) -> None:
        self.show_rows(self._rows)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.matches(QtGui.QKeySequence.Copy):
            copy_selection(self)
        else:
            super().keyPressEvent(event)


def copy_selection(table: QtWidgets.QTableWidget) -> None:
    """Copy the selected cells as a spreadsheet reads them."""
    cells = {(index.row(), index.column()): index.data() for index in table.selectedIndexes()}
    if not cells:
        return
    rows = sorted({row for row, _column in cells})
    columns = sorted({column for _row, column in cells})
    QtWidgets.QApplication.clipboard().setText(
        "\n".join("\t".join(cells.get((row, column)) or "" for column in columns) for row in rows)
    )


class _PlaceDelegate(KeptDelegate):
    """Draws where a design variable lies between its bounds, below the text."""

    def paint(self, painter, option, index) -> None:
        place = index.data(_PLACE)
        if place is None:
            super().paint(painter, option, index)
            return
        text = QtWidgets.QStyleOptionViewItem(option)
        text.displayAlignment = QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop
        super().paint(painter, text, index)
        colors = COLORS
        area = option.rect.adjusted(6, 0, -6, -4)
        track = QtCore.QRectF(area.left(), area.bottom() - _BAR_HEIGHT, area.width(), _BAR_HEIGHT)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(colors["border"]))
        painter.drawRoundedRect(track, 1.5, 1.5)
        painter.setBrush(QtGui.QColor(colors["focus"]))
        center = QtCore.QPointF(track.left() + place * track.width(), track.center().y())
        painter.drawEllipse(center, 3.5, 3.5)
        painter.restore()

    def sizeHint(self, option, index) -> QtCore.QSize:  # noqa: N802 - Qt API
        size = super().sizeHint(option, index)
        if index.data(_PLACE) is not None:
            size.setHeight(size.height() + 6)
        return size
