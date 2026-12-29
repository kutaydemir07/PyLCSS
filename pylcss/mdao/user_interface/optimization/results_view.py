# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The result of a run: the best design, and all designs of a Pareto front."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.optimization import OptimizationResult
from pylcss.translation import in_english, tr, tr_c, tr_message, tr_n
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.ui_kit import Notice, OutcomeLabel

from .charts import FrontChart
from .design_table import COLUMNS, DesignTable
from .pareto_table import ParetoTable
from .result_rows import (
    ResultRow,
    design_rows,
    front_columns,
    front_values,
    run_rows,
    titled,
)
from .run_record import RunSnapshot, name_of

__all__ = ["ResultsView"]


class ResultsView(QtWidgets.QWidget):
    """Shows one result, marks it when it is outdated, and exports it.

    ``design_chosen`` says that the user picked another design of the Pareto front, which
    ``result`` then holds.
    """

    report_requested = QtCore.Signal()
    design_chosen = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self._run: RunSnapshot | None = None
        self.result: OptimizationResult | None = None
        self.status = ("", "")  # how the run ended, and its tone
        self.outdated = False
        self._build()
        self.reset()

    def _build(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(8)
        self.lbl_outdated = Notice(tr("The model or a setting changed. Run again to update."))
        layout.addWidget(self.lbl_outdated)

        heading = QtWidgets.QHBoxLayout()
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        self.lbl_status = OutcomeLabel()
        texts.addWidget(self.lbl_status)
        self.lbl_message = QtWidgets.QLabel()
        self.lbl_message.setObjectName("FieldHint")
        self.lbl_message.setWordWrap(True)
        self.lbl_message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        texts.addWidget(self.lbl_message)
        heading.addLayout(texts, 1)
        self.btn_report = QtWidgets.QPushButton(tr("Export report (PDF)\u2026"))
        self.btn_report.clicked.connect(self.report_requested)
        self.btn_export = QtWidgets.QPushButton(tr("Export as CSV\u2026"))
        self.btn_export.clicked.connect(self._export_design)
        for button in (self.btn_report, self.btn_export):
            heading.addWidget(button, 0, QtCore.Qt.AlignTop)
        layout.addLayout(heading)

        self.table = DesignTable(tr("Run the optimization to see the best design here."))
        self.front_chart = FrontChart("")
        self.front_chart.picked.connect(self._pick)
        self._top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._top.addWidget(self.front_chart)
        self._top.addWidget(self.table)
        self._top.setSizes([450, 500])
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        splitter.addWidget(self._top)
        splitter.addWidget(self._build_front())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        for part in (self._top, splitter):
            part.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

    def _build_front(self) -> QtWidgets.QWidget:
        self._front_panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self._front_panel)
        layout.setContentsMargins(0, 4, 0, 0)
        header = QtWidgets.QHBoxLayout()
        self.lbl_front = QtWidgets.QLabel()
        self.lbl_front.setObjectName("GroupTitle")
        header.addWidget(self.lbl_front, 1)
        self.btn_export_front = QtWidgets.QPushButton(tr("Export designs as CSV\u2026"))
        self.btn_export_front.clicked.connect(self._export_front)
        header.addWidget(self.btn_export_front)
        layout.addLayout(header)
        self.front_table = ParetoTable()
        self.front_table.picked.connect(self._pick)
        layout.addWidget(self.front_table, 1)
        return self._front_panel

    # -- content -------------------------------------------------------------------
    def reset(self) -> None:
        """Forget the shown result."""
        self._run = self.result = None
        self.outdated = False
        self.table.show_rows([])
        self._show_front()
        self.set_status("", "")

    def begin(self, run: RunSnapshot) -> None:
        """Prepare for the results of a run that was just started."""
        self.reset()
        self._run = run
        self.set_status(tr("Best design so far"), "")

    def show_live(self, report: Mapping[str, Any]) -> None:
        """Show a design while the solver is running."""
        self.table.show_rows(design_rows(self._run, report["design"], report["limit_sizes"]))

    def show_result(self, result: OptimizationResult, status: tuple[str, str]) -> None:
        self.result = result
        self.table.show_rows(self._rows())
        self._show_front()
        self.set_status(*status)

    def set_status(self, text: str, tone: str) -> None:
        self.status = (text, tone)
        self._refresh_state()

    def set_outdated(self, outdated: bool) -> None:
        """Mark the shown result when the problem has changed since the run."""
        self.outdated = outdated and self._run is not None
        self._refresh_state()

    def _refresh_state(self) -> None:
        text, tone = self.status
        self.lbl_status.set_outcome(text, "" if self.outdated else tone)
        self.lbl_status.setVisible(bool(text))
        message = "" if self.result is None else tr_message(self.result.message)
        self.lbl_message.setText(message)
        self.lbl_message.setVisible(bool(message))
        self.lbl_outdated.setVisible(self.outdated)
        found = self.result is not None and bool(self.result.objectives)
        for button in (self.btn_report, self.btn_export, self.btn_export_front):
            button.setVisible(found)
            button.setEnabled(not self.outdated)

    def _rows(self) -> list[ResultRow]:
        result = self.result
        rows = []
        if result.objectives:
            # A Pareto front does not improve one start design.
            start = None if self._run.pareto else result.start
            rows = design_rows(
                self._run, vars(result), result.limit_sizes, start, result.objective_scales
            )
        return [*rows, ResultRow(tr_c("results", "Run"), header=True), *run_rows(self._run, result)]

    # -- Pareto front --------------------------------------------------------------
    def _front_table(self) -> tuple[list[str], np.ndarray]:
        titles = [titled(item) for _field, item in front_columns(self._run)]
        return titles, front_values(self._run, self.result.pareto_front)

    def _show_front(self) -> None:
        front = self.result.pareto_front if self.result is not None else None
        self._front_panel.setVisible(bool(front))
        self.front_chart.setVisible(bool(front))
        if not front:
            return
        titles, values = self._front_table()
        self.lbl_front.setText(
            tr_n("{count} Pareto-optimal design", "{count} Pareto-optimal designs", len(front))
        )
        self.front_table.show_designs(titles, values)
        names = [name_of(item) for _field, item in front_columns(self._run)]
        self.front_chart.set_columns(list(zip(names, titles)))
        self.front_chart.show_designs(values)
        self.front_chart.fit()
        for index, design in enumerate(front):
            if np.array_equal(design["x"], self.result.x):
                self.front_table.choose(index)
                self.front_chart.choose(index)

    def _pick(self, index: int) -> None:
        """Show another design of the front as the result."""
        design = self.result.pareto_front[index]
        if np.array_equal(design["x"], self.result.x):
            return
        self.front_table.choose(index)
        self.front_chart.choose(index)
        self.result = self.result.with_design(design)
        self.table.show_rows(self._rows())
        self.design_chosen.emit()

    # -- export --------------------------------------------------------------------
    def _export_design(self) -> None:
        # The file is the same in every language, and has all digits.
        with in_english():
            rows = [
                (row.quantity, row.start, row.value, row.unit, row.limits, row.note)
                for row in self._rows()
            ]
        header = list(COLUMNS)
        if self._run.pareto:  # has no start design
            header, rows = [header[0], *header[2:]], [(row[0], *row[2:]) for row in rows]
        self._save_csv("optimization_result.csv", header, rows)

    def _export_front(self) -> None:
        with in_english():
            titles, values = self._front_table()
            header = [tr("Design"), *titles]
        rows = [[number, *design] for number, design in enumerate(values.tolist(), start=1)]
        self._save_csv("pareto_designs.csv", header, rows)

    def _save_csv(self, name: str, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export CSV"), name, tr("CSV files (*.csv)")
        )
        if not path:
            return

        def write(path: Path) -> None:
            # Excel needs the byte order mark to read units such as mm\u00b2.
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerows(rows)

        save_file(self, with_ending(path, ".csv"), write)
