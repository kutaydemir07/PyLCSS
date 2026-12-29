# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The tab with the evaluated designs, and their CSV file."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtWidgets

from pylcss.translation import N_, tr, tr_n
from pylcss.user_interface.common.file_saving import save_file, with_ending

from .limits import short_number, with_unit

__all__ = ["DataPage", "SampleTableModel"]


class SampleTableModel(QtCore.QAbstractTableModel):
    """Read-only view on sample arrays; cells are formatted only when painted."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._headers: list[str] = []
        self._columns: list[np.ndarray] = []
        self._order = np.zeros(0, dtype=int)
        self._sorted_by = (-1, QtCore.Qt.AscendingOrder)

    def set_samples(
        self,
        samples: Mapping[str, np.ndarray] | None,
        variables: Sequence[Mapping[str, Any]] = (),
        quantities: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Show ``samples``; ``None`` empties the table."""
        self.beginResetModel()
        self._headers, self._columns = [], []
        self._order = np.zeros(0, dtype=int)
        if samples is not None:
            for items, values in (
                (variables, samples["points"]),
                (quantities, samples["qoi_values"]),
            ):
                for item, column in zip(items, np.asarray(values), strict=True):
                    self._headers.append(with_unit(item["name"], item))
                    self._columns.append(column)
            good = np.asarray(samples["is_good"], dtype=bool).ravel()
            self._headers.append(N_("Good design"))
            self._columns.append(np.where(good, N_("Yes"), N_("No")))
            self._order = self._sorted_rows(good.size)
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        """All shown rows at full precision, in the order shown."""
        return pd.DataFrame(
            {
                header: column[self._order]
                for header, column in zip(self._headers, self._columns)
            }
        )

    def rowCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        return 0 if parent.isValid() else self._order.size

    def columnCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._columns)

    def data(
        self, index: QtCore.QModelIndex, role: int = QtCore.Qt.DisplayRole
    ) -> Any:
        if not index.isValid():
            return None
        if role == QtCore.Qt.TextAlignmentRole:
            return QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        if role != QtCore.Qt.DisplayRole:
            return None
        value = self._columns[index.column()][self._order[index.row()]]
        return tr(str(value)) if isinstance(value, str) else short_number(float(value))

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.DisplayRole,
    ) -> Any:
        if role != QtCore.Qt.DisplayRole:
            return None
        if orientation == QtCore.Qt.Horizontal:
            return tr(self._headers[section])
        return section + 1

    def sort(
        self, column: int, order: QtCore.Qt.SortOrder = QtCore.Qt.AscendingOrder
    ) -> None:
        self.beginResetModel()
        self._sorted_by = (column, order)
        self._order = self._sorted_rows(self._order.size)
        self.endResetModel()

    def _sorted_rows(self, count: int) -> np.ndarray:
        column, order = self._sorted_by
        if not 0 <= column < len(self._columns):
            return np.arange(count)
        # Failed evaluations hold NaN, which NumPy sorts last.
        rows = np.argsort(self._columns[column], kind="stable")
        return rows[::-1] if order == QtCore.Qt.DescendingOrder else rows


class DataPage(QtWidgets.QWidget):
    """A click on a column header sorts the designs; the file has them in the same order."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.lbl_count = QtWidgets.QLabel()
        self.btn_export = QtWidgets.QPushButton(tr("Export as CSV\u2026"))
        self.btn_export.clicked.connect(self.export)
        row.addWidget(self.lbl_count)
        row.addStretch(1)
        row.addWidget(self.btn_export)
        layout.addLayout(row)
        self.model = SampleTableModel(self)
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.model)
        self.table.horizontalHeader().setSortIndicator(-1, QtCore.Qt.AscendingOrder)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table)
        self._allowed, self._reason = True, ""

    def show_samples(self, problem, samples: Mapping[str, np.ndarray] | None) -> None:
        """Show the designs of the plots; None empties the table."""
        if samples is None:
            self.model.set_samples(None)
            self.lbl_count.setText(tr("No designs evaluated yet."))
        else:
            self.model.set_samples(samples, problem.design_variables, problem.quantities_of_interest)
            good = int(np.count_nonzero(samples["is_good"]))
            self.lbl_count.setText(tr_n("{count} design, {good} good", "{count:,} designs, {good:,} good",
                                        samples["is_good"].size, good=good))
        header = self.table.horizontalHeader()
        for column in range(header.count()):
            header.resizeSection(column, max(90, header.sectionSizeHint(column) + 8))
        self._refresh_button()

    def allow_export(self, allowed: bool, reason: str) -> None:
        self._allowed, self._reason = allowed, reason
        self._refresh_button()

    def _refresh_button(self) -> None:
        self.btn_export.setEnabled(self._allowed and self.model.rowCount() > 0)
        self.btn_export.setToolTip(self._reason)

    def export(self) -> None:
        """Write the rows of the table at full precision."""
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export CSV"), "designs.csv", tr("CSV files (*.csv)")
        )
        if path:
            # The byte-order mark makes Excel read units such as °C correctly.
            save_file(self, with_ending(path, ".csv"),
                      lambda path: self.model.frame().to_csv(path, index=False, encoding="utf-8-sig"))
