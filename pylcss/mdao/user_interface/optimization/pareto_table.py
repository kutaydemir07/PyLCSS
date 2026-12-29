# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The table of all Pareto-optimal designs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr

from .design_table import copy_selection
from .result_rows import short_value

__all__ = ["ParetoTable"]

_VALUE = QtCore.Qt.UserRole
_ARROW = 14  # pixels


class ParetoTable(QtWidgets.QTableWidget):
    """One row per design; a click on a title sorts by that column."""

    picked = QtCore.Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setShowGrid(False)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.itemSelectionChanged.connect(self._on_selection)

    def show_designs(self, titles: Sequence[str], values: np.ndarray) -> None:
        with QtCore.QSignalBlocker(self):
            self.setSortingEnabled(False)
            self.clear()
            self.setColumnCount(len(titles) + 1)
            self.setHorizontalHeaderLabels([tr("Design"), *titles])
            self.setRowCount(len(values))
            for row, design in enumerate(values):
                self.setItem(row, 0, _Number(str(row + 1), row))
                for column, value in enumerate(design, start=1):
                    self.setItem(row, column, _Number(short_value(value), float(value)))
            self.resizeColumnsToContents()
            for column in range(self.columnCount()):  # room for the arrow
                self.setColumnWidth(column, self.columnWidth(column) + _ARROW)
            self.sortItems(0)
            self.setSortingEnabled(True)

    def chosen(self) -> int | None:
        """The number of the selected design, from 0."""
        rows = self.selectionModel().selectedRows()
        return self.item(rows[0].row(), 0).data(_VALUE) if rows else None

    def choose(self, design: int) -> None:
        """Select a design without a signal."""
        with QtCore.QSignalBlocker(self):
            for row in range(self.rowCount()):
                if self.item(row, 0).data(_VALUE) == design:
                    self.setCurrentCell(row, 0)
                    self.scrollToItem(self.item(row, 0))
                    return

    def _on_selection(self) -> None:
        design = self.chosen()
        if design is not None:
            self.picked.emit(design)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.matches(QtGui.QKeySequence.Copy):
            copy_selection(self)
        else:
            super().keyPressEvent(event)


class _Number(QtWidgets.QTableWidgetItem):
    """Sorts by its value, not by its text."""

    def __init__(self, text: str, value: float) -> None:
        super().__init__(text)
        self.setData(_VALUE, value)

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        return self.data(_VALUE) < other.data(_VALUE)
