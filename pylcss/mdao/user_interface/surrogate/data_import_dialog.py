# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Dialog that finds the inputs and outputs of a function in a table."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import pandas as pd
from PySide6 import QtWidgets

from pylcss.mdao.surrogate_modeling.data_importer import (
    TableSamples,
    assign_columns,
    numeric_columns,
    same_name,
    take_samples,
)
from pylcss.translation import tr, tr_c, tr_message, tr_n
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.ui_kit import FormRows, Notice, show_percent

__all__ = ["DataImportDialog"]

_SHOWN_ROWS = 5


class DataImportDialog(QtWidgets.QDialog):
    """Every input and output of the function gets a column; ``samples`` is the result."""

    def __init__(
        self,
        table: pd.DataFrame,
        filename: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._table = table
        self._inputs, self._outputs = tuple(inputs), tuple(outputs)
        self.samples: TableSamples | None = None
        self.setWindowTitle(tr("Load samples from {filename}", filename=filename))
        self.resize(760, 560)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._preview())
        self.columns: dict[str, QtWidgets.QComboBox] = {}
        layout.addWidget(self._assignment(), 1)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(tr("Rows only for testing")))
        self.spin_test = QtWidgets.QSpinBox()
        self.spin_test.setRange(0, 50)
        self.spin_test.setSingleStep(5)
        show_percent(self.spin_test)
        self.spin_test.setSpecialValueText(tr_c("rows", "None"))
        self.spin_test.setToolTip(
            tr("Without them, cross-validation measures the accuracy: every row is predicted "
               "by a model that did not see it.")
        )
        self.spin_test.valueChanged.connect(self._update)
        row.addWidget(self.spin_test)
        row.addStretch()
        layout.addLayout(row)

        self.lbl_notice = Notice()
        layout.addWidget(self.lbl_notice)
        self.lbl_summary = QtWidgets.QLabel()
        layout.addWidget(self.lbl_summary)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        self.btn_load = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self.btn_load.setText(tr("Load"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update()

    def _preview(self) -> QtWidgets.QTableWidget:
        rows = self._table.head(_SHOWN_ROWS)
        preview = QtWidgets.QTableWidget(*rows.shape)
        preview.setHorizontalHeaderLabels([str(name) for name in rows.columns])
        preview.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for row, values in enumerate(rows.itertuples(index=False)):
            for column, value in enumerate(values):
                text = f"{value:.6g}" if isinstance(value, float) else str(value)
                text = "\u2014" if pd.isna(value) else text
                preview.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        height = preview.horizontalHeader().sizeHint().height()
        height += sum(preview.rowHeight(row) for row in range(len(rows)))
        preview.setFixedHeight(height + preview.horizontalScrollBar().sizeHint().height())
        preview.verticalHeader().setVisible(False)
        return preview

    def _assignment(self) -> QtWidgets.QWidget:
        """One list box with the columns for each input and output."""
        found = assign_columns(self._table, self._inputs, self._outputs)
        names = numeric_columns(self._table)
        content = QtWidgets.QWidget()
        sides = QtWidgets.QHBoxLayout(content)
        for title, ports in ((tr("Inputs"), self._inputs), (tr("Outputs"), self._outputs)):
            box = QtWidgets.QGroupBox(title)
            form = FormRows()
            box.setLayout(form)
            for port in ports:
                columns = QtWidgets.QComboBox()
                columns.addItems(names)
                columns.setPlaceholderText(tr("Choose a column"))
                columns.setCurrentIndex(names.index(found[port]) if port in found else -1)
                columns.currentIndexChanged.connect(self._update)
                self.columns[port] = columns
                form.addRow(port, columns)
            sides.addWidget(box, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _update(self) -> None:
        """Read the samples with these columns, or say what is wrong with them."""
        chosen = {port: box.currentText() for port, box in self.columns.items()}
        different = [
            f"{column} \u2192 {port}"
            for port, column in chosen.items()
            if column and not same_name(column, port)
        ]
        notice = (
            tr("Check the columns with other names: {pairs}", pairs=escape(", ".join(different)))
            if different
            else ""
        )
        self.samples = None
        try:
            self.samples = take_samples(
                self._table,
                self._chosen(chosen, self._inputs),
                self._chosen(chosen, self._outputs),
                self.spin_test.value() / 100,
            )
        except ValueError as exc:
            notice = tr_message(exc)
        self.lbl_notice.setText(notice)
        self.lbl_notice.setVisible(bool(notice))
        self.lbl_summary.setText(_summary(self.samples) if self.samples else "")
        self.btn_load.setEnabled(self.samples is not None)

    def _chosen(self, chosen: dict[str, str], ports: Sequence[str]) -> list[str]:
        columns = list(chosen.values())
        for port in ports:
            if not chosen[port]:
                raise ValueError(f"Choose a column for {port}.")
            if columns.count(chosen[port]) > 1:
                raise ValueError(f"The column {chosen[port]} is chosen twice.")
        return [chosen[port] for port in ports]


def _summary(samples: TableSamples) -> str:
    lines = [tr_n("{count:,} row to train", "{count:,} rows to train", len(samples.X))]
    if len(samples.X_test):
        lines.append(tr_n("{count:,} row to test", "{count:,} rows to test", len(samples.X_test)))
    if samples.left_out:
        lines.append(
            tr_n(
                "{count:,} row without all numbers left out",
                "{count:,} rows without all numbers left out",
                samples.left_out,
            )
        )
    return listed(lines)
