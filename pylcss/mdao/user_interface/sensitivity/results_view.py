# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The results of the Sensitivity page: one output with its charts, and all outputs side by side."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.sensitivity import SobolResult
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import choose
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.ui_kit import Notice, PageTabs, field_hint
from pylcss.user_interface.report import printed_number

from .charts import ChartCard, EffectChart, InfluenceChart
from .labels import index_text, influence_title, output_label
from .tables import HeatTable, IndexTable

__all__ = ["ResultsView"]


class ResultsView(QtWidgets.QWidget):
    """Shows results; it does not calculate and does not know the problem."""

    output_changed = QtCore.Signal()
    link_clicked = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._results: Mapping[str, SobolResult] = {}
        self._errors: Mapping[str, str] = {}
        self._units: Mapping[str, str] = {}  # of the inputs
        self._input: str | None = None  # chosen by a click; otherwise the strongest is shown

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(8)
        self.banner = Notice()
        self.banner.linkActivated.connect(self.link_clicked)
        self.banner.setVisible(False)
        layout.addWidget(self.banner)
        layout.addWidget(self._build_header())
        area = QtWidgets.QWidget()
        area_layout = QtWidgets.QVBoxLayout(area)
        area_layout.setContentsMargins(0, 0, 0, 0)
        area_layout.addWidget(self._build_result())
        layout.addWidget(area, 1)
        self._empty = EmptyStateOverlay(area, "", lambda: self.result is None)
        self.clear("")

    def _build_header(self) -> QtWidgets.QWidget:
        self.header = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(self.header)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(10)
        self.combo_outputs = QtWidgets.QComboBox()
        self.combo_outputs.setMinimumWidth(200)
        self.combo_outputs.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.combo_outputs.setAccessibleName(tr("Quantity of interest"))
        self.combo_outputs.currentIndexChanged.connect(self._show_output)
        self.lbl_status = field_hint("")
        self.btn_report = QtWidgets.QPushButton(tr("Export report (PDF)\u2026"))
        self.btn_export = QtWidgets.QPushButton(tr("Export\u2026"))
        self.btn_export.setToolTip(tr("Save the indices as a CSV or JSON file"))
        row.addWidget(self.combo_outputs)
        row.addStretch(1)
        row.addWidget(self.btn_report)
        row.addWidget(self.btn_export)
        rows.addLayout(row)
        rows.addWidget(self.lbl_status)
        return self.header

    def _build_result(self) -> QtWidgets.QWidget:
        self.influence = InfluenceChart()
        self.influence.input_chosen.connect(self._choose_input)
        self.influence_card = ChartCard(self.influence)
        self.effect = EffectChart()
        self.effect_card = ChartCard(self.effect)
        self.pairs = HeatTable()
        self.pairs.cell_chosen.connect(lambda row, _column: self._choose_input(self._pair_rows[row]))
        self.overview = HeatTable()
        self.overview.cell_chosen.connect(self._on_overview_cell)
        self.tabs = PageTabs()
        self.tabs.addTab(self.effect_card, tr("Main effect"))
        self.tabs.addTab(self.pairs, tr("Interactions"))
        self.tabs.addTab(self.overview, tr("All quantities of interest"))

        charts = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        charts.addWidget(self.influence_card)
        charts.addWidget(self.tabs)
        charts.setSizes([520, 480])
        self.table = IndexTable()
        self.table.input_chosen.connect(self._choose_input)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.split.addWidget(charts)
        self.split.addWidget(self.table)
        self.split.setSizes([460, 220])
        for splitter in (charts, self.split):
            splitter.setHandleWidth(9)
            splitter.setChildrenCollapsible(False)
            splitter.setStyleSheet("QSplitter::handle { background: transparent; }")
        return self.split

    def show_theme(self) -> None:
        """Fill the tables again, whose cells have colors of their own."""
        if self._results:
            self._write_overview()
            self._show_output()

    # -- what is shown -------------------------------------------------------------
    @property
    def output(self) -> str | None:
        """The output on display."""
        return self.combo_outputs.currentData()

    @property
    def result(self) -> SobolResult | None:
        return self._results.get(self.output)

    def clear(self, text: str) -> None:
        """Show no result, and *text* instead."""
        self._input = None
        self.show_results({}, {}, None, ())
        self._empty.set_text(text)

    def show_results(self, results: Mapping[str, SobolResult], errors: Mapping[str, str], output: str | None,
                     inputs: Sequence[Mapping[str, Any]]) -> None:
        """Show the results of all outputs, and *output* in detail if it has one."""
        self._results, self._errors = results, errors
        self._units = {item["name"]: item["unit"] for item in inputs}
        self.table.labels = {item["name"]: item.get("label", "") for item in inputs}
        with QtCore.QSignalBlocker(self.combo_outputs):
            self.combo_outputs.clear()
            for name in (*results, *errors):
                self.combo_outputs.addItem(output_label(name, results[name].unit if name in results else ""), name)
            if output not in results and results:
                output = next(iter(results))
            choose(self.combo_outputs, output)
        self.header.setVisible(self.combo_outputs.count() > 0)
        self.tabs.setTabVisible(2, len(results) > 1)
        self._write_overview()
        self._show_output()

    def show_state(self, banner: str, *, exportable: bool) -> None:
        """Say what is wrong with the result, and whether it can be exported."""
        self.banner.setText(banner)
        self.banner.setVisible(bool(banner))
        for button in (self.btn_report, self.btn_export):
            button.setEnabled(exportable)

    def _show_output(self, _index: int = 0) -> None:
        result = self.result
        self.split.setVisible(result is not None)
        self.lbl_status.setText("" if result is None else _summary(result))
        if result is None:
            if self.output is not None:
                self._empty.set_text(tr("No result for {output}.", output=self.output)
                                     + f"\n{tr_message(self._errors[self.output])}")
        else:
            self.influence_card.title.setText(influence_title(result))
            self.influence.show_result(result)
            self.table.show_result(result)
            self.tabs.setTabVisible(0, result.effects is not None)
            self.tabs.setTabVisible(1, result.second is not None and len(result.influential) > 1)
            self._write_pairs(result)
            self._mark_input()
        self._empty.refresh()
        self.output_changed.emit()

    # -- the chosen input ------------------------------------------------------------
    def _choose_input(self, index: int) -> None:
        self._input = self.result.inputs[index]
        self._mark_input()

    def _mark_input(self) -> None:
        """Show the chosen input in every chart and table."""
        result = self.result
        index = result.inputs.index(self._input) if self._input in result.inputs else int(result.order[0])
        name = result.inputs[index]
        self.influence.choose(index)
        self.table.choose(index)
        self.effect_card.title.setText(tr("{output} over {input}", output=self.output, input=name))
        self.effect.show_effect(result, index, output_label(name, self._units.get(name, "")),
                                output_label(self.output, result.unit))
        if self.output in self._overview_columns:
            self.overview.choose(self._overview_rows.index(name), self._overview_columns.index(self.output))

    def _write_pairs(self, result: SobolResult) -> None:
        if result.second is None:
            return
        self._pair_rows = [int(index) for index in result.influential]  # S2 is never larger than ST
        names = [result.inputs[index] for index in self._pair_rows]
        grid = np.ix_(self._pair_rows, self._pair_rows)
        shares, spreads = result.second[grid], result.second_spread[grid]
        self.pairs.show_shares(names, names, shares, [
            [f"{one}, {two}: S2 {index_text(shares[row, column], spreads[row, column])}" if row != column else ""
             for column, two in enumerate(names)] for row, one in enumerate(names)
        ])

    def _write_overview(self) -> None:
        """ST of every input on every output, the inputs with the largest mean first."""
        self._overview_columns = list(self._results)
        self._overview_rows: list[str] = []
        if not self._results:
            return
        results = list(self._results.values())
        total = np.column_stack([result.total for result in results])
        spread = np.column_stack([result.total_spread for result in results])
        order = np.argsort(-total.mean(axis=1), kind="stable")
        self._overview_rows = [results[0].inputs[index] for index in order]
        self.overview.show_shares(self._overview_rows, self._overview_columns, total[order], [
            [f"{output}, {name}: ST {index_text(total[index, column], spread[index, column])}"
             for column, output in enumerate(self._overview_columns)]
            for name, index in zip(self._overview_rows, order)
        ])

    def _on_overview_cell(self, row: int, column: int) -> None:
        self._input = self._overview_rows[row]
        if self._overview_columns[column] == self.output:
            self._mark_input()
        else:
            choose(self.combo_outputs, self._overview_columns[column])


def _summary(result: SobolResult) -> str:
    """Size and spread of the output, and how far to trust the indices."""
    facts = []
    if np.isfinite(result.mean):
        unit = "" if result.unit == "-" else f" {result.unit}"
        facts.append(tr("Mean {mean}", mean=printed_number(result.mean) + unit))
        facts.append(tr("Standard deviation {deviation}", deviation=printed_number(result.deviation, digits=3) + unit))
    if np.isfinite(result.lowest):
        facts.append(tr("Range {low} to {high}", low=printed_number(result.lowest),
                        high=printed_number(result.highest) + unit))
    facts.append(tr("Indices \u00b1{uncertainty:.2g}", uncertainty=max(result.uncertainty, 0.001)))
    if result.failed_runs:
        facts.append(tr("{failed:,} of {all:,} evaluations failed", failed=result.failed_runs, all=result.model_runs))
    return "   ".join(facts)
