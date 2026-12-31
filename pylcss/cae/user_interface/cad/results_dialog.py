# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Detailed results of a study: tables, graphs and a summary of the run. The shown field, load case
and increment can be changed here too, and the tables can be saved as CSV.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.user_interface.common.theme_manager import COLORS, series_color, set_look

from pylcss.translation import in_english, tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.choices import add_choices, choose, shown_value
from pylcss.cae.user_interface.cad.fea_probe import ProbeReading
from pylcss.cae.user_interface.study.mesh_summary import quality_rows
from pylcss.cae.user_interface.study.result_tables import ResultTables, write_result_tables
from pylcss.user_interface.common.file_saving import save_file
from .crash_curves_panel import CrashCurvesPanel
from .crash_tables import crash_check_rows, crash_measures, crash_part_rows, spot_weld_rows
from .optimization_chart import TrialChart
from .optimization_run import (
    OptimizationRun,
    comparison_columns,
    comparison_rows,
    trial_columns,
    trial_rows,
    variable_columns,
    variable_rows,
)
from .result_presentation import (
    analysis_label, format_number, is_fea, result_metric_sections,
    result_notices, result_state_rows, run_status, unit_text,
)

try:
    import pyqtgraph as pg
    _HAVE_PYQTGRAPH = True
except Exception:
    _HAVE_PYQTGRAPH = False

logger = logging.getLogger(__name__)

__all__ = ["DetailedResultsWidget"]

def _has_tables(data: dict[str, Any]) -> bool:
    """Whether the window shows the tables of the report instead of its own."""
    return is_fea(data) or data.get("type") in {"topopt_voxel", "cfd"}


def _fmt(value: Any, unit: str = "") -> str:
    """Return a value as text."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    return f"{format_number(v)} {unit_text(unit)}".strip()


class DetailedResultsWidget(QtWidgets.QWidget):
    """Tables, graphs and summary of a result."""

    case_requested = QtCore.Signal(str)
    calculated_field_requested = QtCore.Signal()
    close_requested = QtCore.Signal()
    crash_time_requested = QtCore.Signal(float)  # ms, picked in a crash chart
    export_pdf_requested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self._data: Dict[str, Any] = {}
        self._probe: ProbeReading | None = None

        self._init_ui()

    def apply_theme(self, _theme_name: str):
        """Draw the tables and charts again in the colors of the theme."""
        if _has_tables(self._data):
            self._fea_tables.show_result(self._data, self._probe)
        elif not self._results_container.isHidden():
            selected_tables = self._subtabs_tables.tabText(self._subtabs_tables.currentIndex())
            selected_graphs = self._subtabs_graphs.tabText(self._subtabs_graphs.currentIndex())
            self._populate_tables()
            if self.crash_curves is not None:
                self._populate_crash_curves(True)
            elif self._tabs.isTabVisible(self._tabs.indexOf(self._tab_graphs)):
                self._populate_graphs()
            self._populate_summary()
            for tabs, title in ((self._subtabs_tables, selected_tables), (self._subtabs_graphs, selected_graphs)):
                for index in range(tabs.count()):
                    if tabs.tabText(index) == title:
                        tabs.setCurrentIndex(index)
                        break

    def _init_ui(self):
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(14, 10, 14, 10)
        main_layout.setSpacing(8)

        # Shown without results
        self._empty_container = QtWidgets.QWidget()
        empty_layout = QtWidgets.QVBoxLayout(self._empty_container)
        empty_layout.setAlignment(QtCore.Qt.AlignCenter)
        empty_layout.setSpacing(12)

        lbl_empty_title = QtWidgets.QLabel(tr("No results yet"))
        lbl_empty_title.setObjectName("PageTitle")
        lbl_empty_title.setAlignment(QtCore.Qt.AlignCenter)

        lbl_empty_desc = QtWidgets.QLabel(
            tr("Run the study to see its tables and charts here.")
        )
        lbl_empty_desc.setObjectName("FieldHint")
        lbl_empty_desc.setAlignment(QtCore.Qt.AlignCenter)

        empty_layout.addStretch(1)
        empty_layout.addWidget(lbl_empty_title)
        empty_layout.addWidget(lbl_empty_desc)
        empty_layout.addStretch(1)

        # Shown with results
        self._results_container = QtWidgets.QWidget()
        res_layout = QtWidgets.QVBoxLayout(self._results_container)
        res_layout.setContentsMargins(0, 0, 0, 0)
        res_layout.setSpacing(10)

        # -- 1. Header: what is shown and what can be done with it ----------
        top_bar = QtWidgets.QWidget()
        title_layout = QtWidgets.QHBoxLayout(top_bar)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(10)

        self._lbl_title = QtWidgets.QLabel(tr("Results"))
        self._lbl_title.setObjectName("PageTitle")
        title_layout.addWidget(self._lbl_title)

        title_layout.addSpacing(12)
        title_layout.addWidget(self._build_pickers())
        title_layout.addStretch(1)
        self._btn_calculated_field = QtWidgets.QPushButton(tr("Calculated field…"))
        self._btn_calculated_field.clicked.connect(self.calculated_field_requested)
        export = QtWidgets.QPushButton(tr("Export"))
        export_menu = QtWidgets.QMenu(export)
        export_menu.addAction(tr("Report (PDF)…"), self._on_export_pdf_clicked)
        export_menu.addAction(tr("Tables (CSV)…"), self._export_csv)
        self._export_curves = export_menu.addAction(
            tr("Crash curves (CSV)…"), lambda: self.crash_curves.export_csv())
        self._export_chart = export_menu.addAction(
            tr("Picture of the chart…"), lambda: self.crash_curves.save_picture())
        export_menu.addAction(tr("Copy summary"), self._copy_summary)
        export.setMenu(export_menu)
        close = QtWidgets.QPushButton(tr("Close"))
        close.setAccessibleName(tr("Close tables and charts"))
        close.clicked.connect(self.close_requested)
        for button in (self._btn_calculated_field, export, close):
            title_layout.addWidget(button)

        res_layout.addWidget(top_bar)

        # -- tabs: tables, graphs, summary ----------------------------------
        self._tabs = QtWidgets.QTabWidget()
        self._tabs.setObjectName("MainResultsTabs")
        self._tab_tables = QtWidgets.QWidget()
        self._tab_graphs = QtWidgets.QWidget()
        self._tab_summary = QtWidgets.QWidget()

        self._init_tables_tab()
        self._init_graphs_tab()
        self._init_summary_tab()

        self._tabs.addTab(self._tab_summary, tr("Overview"))
        self._tabs.addTab(self._tab_tables, tr("Details"))
        self._tabs.addTab(self._tab_graphs, tr("Trends"))
        res_layout.addWidget(self._tabs, stretch=1)
        self._fea_tables = ResultTables()
        res_layout.addWidget(self._fea_tables, stretch=1)

        main_layout.addWidget(self._empty_container)
        main_layout.addWidget(self._results_container)

        self._empty_container.setVisible(True)
        self._results_container.setVisible(False)

    # -- Tables --------------------------------------------------------
    def _build_pickers(self) -> QtWidgets.QWidget:
        """Pickers of the load case and the increment."""
        pickers = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(pickers)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        def picker(label: str) -> tuple[QtWidgets.QWidget, QtWidgets.QComboBox]:
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(QtWidgets.QLabel(label))
            combo = QtWidgets.QComboBox()
            combo.setAccessibleName(label)
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
            combo.setMaximumWidth(220)
            row_layout.addWidget(combo)
            layout.addWidget(row)
            row.hide()
            return row, combo

        self._case_row, self._case_combo = picker(tr("Load case"))
        self._case_combo.currentTextChanged.connect(self.case_requested.emit)
        return pickers

    def _init_tables_tab(self):
        layout = QtWidgets.QVBoxLayout(self._tab_tables)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self._subtabs_tables = QtWidgets.QTabWidget()
        self._subtabs_tables.setObjectName("SubTabs")
        layout.addWidget(self._subtabs_tables)

    def _init_graphs_tab(self):
        layout = QtWidgets.QVBoxLayout(self._tab_graphs)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self._subtabs_graphs = QtWidgets.QTabWidget()
        self._subtabs_graphs.setObjectName("SubTabs")
        layout.addWidget(self._subtabs_graphs)

        self._no_graphs_label = QtWidgets.QLabel(tr("This result has no graphs."))
        self._no_graphs_label.setAlignment(QtCore.Qt.AlignCenter)
        self._no_graphs_label.setObjectName("FieldHint")
        layout.addWidget(self._no_graphs_label)
        self.crash_curves: CrashCurvesPanel | None = None  # in place of the graphs

    def _init_summary_tab(self):
        layout = QtWidgets.QVBoxLayout(self._tab_summary)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._summary_content = QtWidgets.QWidget()
        self._summary_content.setMaximumWidth(1120)
        self._summary_layout = QtWidgets.QVBoxLayout(self._summary_content)
        self._summary_layout.setContentsMargins(0, 0, 0, 0)
        self._summary_layout.setSpacing(8)
        scroll.setWidget(self._summary_content)
        scroll.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        layout.addWidget(scroll)

    # -- Tables --------------------------------------------------------
    @classmethod
    def _create_table(
        cls,
        columns: List[str],
        rows: List[List[Any]],
    ) -> QtWidgets.QTableWidget:
        table = QtWidgets.QTableWidget()
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.setRowCount(len(rows))
        table.setShowGrid(False)
        table.setFrameShape(QtWidgets.QFrame.NoFrame)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(30)

        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                item = QtWidgets.QTableWidgetItem(str(val))
                item.setToolTip(str(val))
                if c_idx > 0 and not (columns[-1] == tr("Meaning") and c_idx == len(columns) - 1) and any(char.isdigit() for char in str(val)):
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                else:
                    item.setTextAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
                table.setItem(r_idx, c_idx, item)

        table.resizeColumnsToContents()
        for c in range(len(columns)):
            w = table.columnWidth(c)
            table.setColumnWidth(c, max(w + 24, 120))
        table.horizontalHeader().setStretchLastSection(True)
        if columns[-1] == tr("Meaning"):
            table.setColumnWidth(0, 220)
            table.setColumnWidth(1, 140)
            table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
            table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        return table

    # -- Fill with a result --------------------------------------------
    def update_result(self, data: Optional[Dict[str, Any]], probe: ProbeReading | None = None):
        """Show a result."""
        self._data = dict(data) if isinstance(data, dict) else {}
        self._probe = probe

        if not self._data:
            self._empty_container.setVisible(True)
            self._results_container.setVisible(False)
            return

        self._empty_container.setVisible(False)
        self._results_container.setVisible(True)

        rtype = self._data.get("type", "unknown").lower()
        is_crash = rtype == "crash" or self._data.get("backend") == "OpenCourant"
        title = analysis_label(self._data)
        self._lbl_title.setText(tr("{analysis} results", analysis=title))

        self._fea_tables.setVisible(_has_tables(self._data))
        self._tabs.setVisible(not _has_tables(self._data))
        self._populate_crash_curves(is_crash)
        # The settings panel already sums up a crash.
        self._tabs.setTabVisible(self._tabs.indexOf(self._tab_summary), not is_crash)
        self._btn_calculated_field.setVisible(is_fea(self._data) and self._data.get("type") != "modal")
        if _has_tables(self._data):
            self._fea_tables.show_result(self._data, self._probe)
            return
        self._populate_tables()
        if not is_crash:
            self._populate_graphs()
            self._populate_summary()

    def _populate_crash_curves(self, is_crash: bool) -> None:
        """Show the curves of a crash in the tab of the graphs; the chart and the moment stay."""
        before, self.crash_curves = self.crash_curves, None
        if before is not None:
            before.hide()
            before.deleteLater()
        raw_history = (self._data.get("histories") or {}).get("raw") or {}
        has_curves = is_crash and len(raw_history.get("time_ms", [])) >= 2
        self._export_curves.setVisible(has_curves)
        self._export_chart.setVisible(has_curves)
        self._subtabs_graphs.setHidden(is_crash)
        index = self._tabs.indexOf(self._tab_graphs)
        self._tabs.setTabText(index, tr("Crash curves") if is_crash else tr("Trends"))
        if is_crash:
            self._no_graphs_label.hide()
            self._tabs.setTabVisible(index, has_curves)
        if has_curves:
            self.crash_curves = CrashCurvesPanel(self._data)
            self.crash_curves.time_requested.connect(self.crash_time_requested)
            if before is not None:
                self.crash_curves.setCurrentIndex(before.currentIndex())
                if before.time_ms is not None:
                    self.crash_curves.set_playback_time(before.time_ms)
            self._tab_graphs.layout().addWidget(self.crash_curves)

    def set_crash_time(self, time_ms: float) -> None:
        """Mark the moment that the animation shows."""
        if self.crash_curves is not None:
            self.crash_curves.set_playback_time(time_ms)

    def set_load_cases(self, names, active):
        names = list(names)
        blocker = QtCore.QSignalBlocker(self._case_combo)
        if names != [self._case_combo.itemData(i) for i in range(self._case_combo.count())]:
            self._case_combo.clear()
            add_choices(self._case_combo, names, tr_message)
        if active:
            choose(self._case_combo, active)
        self._case_row.setVisible(len(names) > 1)
        del blocker

    def select_tab(self, tab_name: str):
        """Show a tab by its name; older names work too."""
        if tab_name in {"probe", "mesh_convergence"}:
            self._fea_tables.select(tr("Probe") if tab_name == "probe" else tr("Mesh convergence"))
            return
        widgets = {"tables": self._tab_tables, "details": self._tab_tables, "crash_checks": self._tab_tables,
                   "graphs": self._tab_graphs, "trends": self._tab_graphs,
                   "crash_curves": self._tab_graphs}
        widget = widgets.get(str(tab_name).lower(), self._tab_summary)
        index = self._tabs.indexOf(widget)
        if not self._tabs.isTabVisible(index):
            widget = next(tab for tab in (self._tab_summary, self._tab_tables)
                          if self._tabs.isTabVisible(self._tabs.indexOf(tab)))
        self._tabs.setCurrentWidget(widget)
        if tab_name == "crash_checks":
            for index in range(self._subtabs_tables.count()):
                if self._subtabs_tables.tabText(index) == tr("Solution checks"):
                    self._subtabs_tables.setCurrentIndex(index)
                    break

    # -- tables ----------------------------------------------------
    def _add_optimization_tables(self, stored):
        run = OptimizationRun(stored)
        for name, columns, rows in (
            (tr("Baseline and selected design"), comparison_columns(), comparison_rows(run)),
            (tr("Design variables"), variable_columns(run), variable_rows(run)),
            (tr("Trials"), trial_columns(run), trial_rows(run)),
        ):
            self._subtabs_tables.addTab(self._create_table(columns, rows), name)

    def _populate_tables(self):
        while self._subtabs_tables.count():
            w = self._subtabs_tables.widget(0)
            self._subtabs_tables.removeTab(0)
            if w is not None:
                w.deleteLater()

        data = self._data
        rtype = data.get("type", "")
        shape_opt = data.get("shape_opt") or {}
        if shape_opt:
            self._add_optimization_tables(shape_opt)
        verification = data.get("cad_verification") or shape_opt.get("verification") or {}
        responses = verification.get("scoped_responses") or data.get("scoped_responses") or []
        if responses:
            rows = [
                [tr_name(row["case"]), tr_name(row["scope"]), tr(row["response"]), _fmt(row["value"], row["unit"]),
                 _fmt(row["limit"], row["unit"]), _fmt(row["limit"] - row["value"], row["unit"])]
                for row in responses
            ]
            self._subtabs_tables.addTab(self._create_table(
                [tr("Case"), tr("Selection"), tr("Response"), tr("Value"), tr("Limit"), tr("Margin")],
                rows,
            ), tr("Regional limits"))
        if verification.get("results"):
            rows = [[tr_name(row["case"]), _fmt(row["stress_mpa"], "MPa"), _fmt(row["peak_stress_mpa"], "MPa"),
                     _fmt(row["displacement_mm"], "mm"), _fmt(row["mass_kg"], "kg"), row["untied_nodes"]]
                    for row in verification["results"]]
            self._subtabs_tables.addTab(self._create_table(
                [tr("Case"), tr("Stress metric"), tr("Maximum stress"), tr("Displacement"), tr("Mass"), tr("Untied nodes")],
                rows,
            ), tr("Verification FEA"))

        cases = data.get("case_comparison") or []
        if len(cases) > 1:
            rows = [[tr_message(case["name"]), _fmt(case.get("peak_stress_mpa"), "MPa"),
                     _fmt(case.get("peak_displacement_mm"), "mm"), _fmt(case.get("min_safety_factor"))]
                    for case in cases]
            table = self._create_table(
                [tr("Case"), tr("Stress"), tr("Disp."), tr("Yield safety factor")],
                rows,
            )
            table.setWordWrap(True)
            table.setTextElideMode(QtCore.Qt.ElideNone)
            header = table.horizontalHeader()
            header.setStretchLastSection(False)
            header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
            table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
            for col, meaning in enumerate((tr("Maximum von Mises stress"), tr("Maximum displacement"), tr("Minimum yield safety factor")), 1):
                header.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeToContents)
                table.horizontalHeaderItem(col).setToolTip(meaning)
            for row, case in enumerate(cases):
                table.item(row, 0).setToolTip(tr_message(case["name"]))
            for col, key, pick in (
                (1, "peak_stress_mpa", max),
                (2, "peak_displacement_mm", max),
                (3, "min_safety_factor", min),
            ):
                values = [case[key] for case in cases if case.get(key) is not None]
                if values:
                    governing = pick(values)
                    for row, case in enumerate(cases):
                        if case.get(key) == governing:
                            item = table.item(row, col)
                            font = item.font()
                            font.setBold(True)
                            item.setFont(font)
                            item.setToolTip(tr("Worst value of all load cases"))
            self._subtabs_tables.addTab(table, tr("Load cases"))

        for title, rows in result_metric_sections(data):
            self._subtabs_tables.addTab(
                self._create_table([tr("Result"), tr("Value"), tr("Meaning")], rows), title
            )

        # 1. Parts of an assembly
        components = data.get("components")
        if isinstance(components, list) and components:
            cols = [tr("Component"), tr("Material"), tr("Elements"), tr("Maximum stress (MPa)"), tr("Yield safety factor")]
            rows = []
            for comp in components:
                if not isinstance(comp, dict):
                    continue
                name = tr_name(comp.get("name", "Part"))
                mat = shown_value(comp.get("material", "—"))
                elem = f"{int(comp.get('elements', 0)):,}" if comp.get("elements") is not None else "—"
                stress = _fmt(comp.get("peak_stress_mpa"), "MPa")
                fos_val = comp.get("yield_safety_factor")
                fos_str = _fmt(fos_val)
                rows.append([name, mat, elem, stress, fos_str])
            self._subtabs_tables.addTab(self._create_table(cols, rows), tr("Components"))

        # 2. Connections between parts
        connections = data.get("connections")
        if isinstance(connections, list) and connections:
            cols = [tr("Component pair"), tr("Connection type"), tr("Search tolerance"), tr("Bounding box gap"), tr("Defined by")]
            rows = []
            for conn in connections:
                if not isinstance(conn, dict):
                    continue
                pair = f"{tr_name(conn.get('component_a', '?'))} ↔ {tr_name(conn.get('component_b', '?'))}"
                tol = _fmt(conn.get("search_tolerance_mm"), "mm")
                status = (tr("User defined") if conn.get("review_status") == "user_defined"
                          else tr("Automatic (review)"))
                rows.append([pair, tr_message(conn.get("label") or "Bonded"), tol,
                             _fmt(conn.get("bounding_box_gap_mm"), "mm"), status])
            self._subtabs_tables.addTab(self._create_table(cols, rows), tr("Assembly interfaces"))
        missed_nodes = (data.get("tie_diagnostics") or {}).get("missed_solver_node_ids")
        if missed_nodes:
            self._subtabs_tables.addTab(self._create_table(
                [tr("CalculiX node")], [[str(node)] for node in missed_nodes],
            ), tr("Untied nodes"))

        # 4. Reactions: force and moment of each support, then the total.
        rx = data.get("reaction_force")
        if rx is not None:
            try:
                rx_arr = np.asarray(rx, dtype=float).reshape(-1)
                if rx_arr.size >= 3:
                    mx_arr = np.asarray(data.get("reaction_moment", [np.nan] * 3), dtype=float).reshape(-1)
                    cols = [tr("Support"), tr("FX (N)"), tr("FY (N)"), tr("FZ (N)"), tr("|F| (N)"),
                            tr("MX (N·mm)"), tr("MY (N·mm)"), tr("MZ (N·mm)"), tr("|M| (N·mm)")]

                    def numbers(values):
                        return ["—" if v is None or not np.isfinite(v) else format_number(float(v)) for v in values]

                    rows = []
                    for reaction in data.get("support_reactions") or []:
                        if not isinstance(reaction, dict):
                            continue
                        force = [reaction.get("fx"), reaction.get("fy"), reaction.get("fz"), reaction.get("resultant_n")]
                        moment = [reaction.get("mx_centroid"), reaction.get("my_centroid"),
                                  reaction.get("mz_centroid"), reaction.get("resultant_moment_centroid_nmm")]
                        name = tr_name(reaction.get("name") or "Support")
                        if reaction.get("shared_dofs"):
                            name += " *"
                        rows.append([name] + numbers(force) + numbers(moment))
                    total_moment = list(mx_arr[:3]) + [float(np.linalg.norm(mx_arr[:3]))] if mx_arr.size >= 3 else [None] * 4
                    rows.append([tr("Total")] + numbers(list(rx_arr[:3]) + [float(np.linalg.norm(rx_arr[:3]))])
                                + numbers(total_moment))
                    table = self._create_table(cols, rows)
                    for col in range(5, 9):
                        table.horizontalHeaderItem(col).setToolTip(
                            tr("Each support: moment about the centroid of its nodes. "
                               "Total: moment about the global origin.")
                        )
                    if any(isinstance(r, dict) and r.get("shared_dofs") for r in data.get("support_reactions") or []):
                        table.setToolTip(tr("* Shares nodes with another support. Only the sum of "
                                            "their reactions is defined, not the share of each "
                                            "support."))
                    self._subtabs_tables.addTab(table, tr("Reactions"))
            except Exception:
                logger.debug("Could not build the reaction table.", exc_info=True)

        # 4e. Increments and iterations (.sta, .cvg)
        conv_hist = data.get("convergence_history")
        if isinstance(conv_hist, list) and conv_hist and isinstance(conv_hist[0], dict):
            ch_cols = [tr("Step"), tr("Inc"), tr("Att"), tr("Iters"), tr("Total time"), tr("Increment time")]
            ch_rows = [
                [
                    str(row.get("step", "")),
                    str(row.get("increment", row.get("inc", ""))),
                    str(row.get("attempt", row.get("att", ""))),
                    str(row.get("iterations", row.get("iters", ""))),
                    format_number(float(row.get("total_time", 0.0))),
                    format_number(float(row.get("inc_time", 0.0))),
                ]
                for row in conv_hist
            ]
            self._subtabs_tables.addTab(self._create_table(ch_cols, ch_rows), tr("Convergence"))

        # 5. Mesh quality
        quality = data.get("mesh_quality")
        mesh_obj = data.get("mesh")
        if quality is None and mesh_obj is not None:
            quality = getattr(mesh_obj, "quality_report", None)
        rows = [list(row) for row in quality_rows(quality)] if isinstance(quality, dict) else []
        if rows:
            cols = [tr("Quantity"), tr("Value")]
            self._subtabs_tables.addTab(self._create_table(cols, rows), tr("Mesh quality"))

        # 6. Crash results
        if rtype == "crash":
            measures = [[measure.title, measure.text] for measure in crash_measures(data)]
            for title, (cols, rows) in (
                (tr("Crash results"), ([tr("Quantity"), tr("Value")], measures)),
                (tr("Parts"), crash_part_rows(data)),
                (tr("Spot welds"), spot_weld_rows(data)),
                (tr("Solution checks"), crash_check_rows(data)),
            ):
                if rows:
                    self._subtabs_tables.addTab(self._create_table(cols, rows), title)

        # If there is no other table
        if self._subtabs_tables.count() == 0:
            cols = [tr("Quantity"), tr("Value")]
            rows = []
            for key, label in (("peak_stress_nodal", tr("Maximum stress")), ("peak_displacement", tr("Maximum displacement")),
                               ("compliance", tr("Compliance")), ("volume", tr("Volume")), ("mass", tr("Mass"))):
                if data.get(key) is not None:
                    rows.append([label, _fmt(data[key])])
            if not rows:
                rows = [[tr("Result status"), run_status(data)]]
            self._subtabs_tables.addTab(self._create_table(cols, rows), tr("General metrics"))

    # -- graphs --------------------------------------------------------
    def _populate_graphs(self):
        while self._subtabs_graphs.count():
            w = self._subtabs_graphs.widget(0)
            self._subtabs_graphs.removeTab(0)
            if w is not None:
                w.deleteLater()

        if not _HAVE_PYQTGRAPH:
            self._no_graphs_label.setVisible(True)
            self._no_graphs_label.setText(tr("Charts unavailable."))
            self._tabs.setTabVisible(self._tabs.indexOf(self._tab_graphs), False)
            return

        data = self._data
        has_any_plot = False
        if len((data.get("shape_opt") or {}).get("history") or []) > 1:
            chart = TrialChart()
            chart.show_run(OptimizationRun(data["shape_opt"]))
            self._subtabs_graphs.addTab(chart, tr("Trials"))
            has_any_plot = True

        # 3. Bar chart of the parts
        components = data.get("components")
        if isinstance(components, list) and len(components) >= 2:
            names = [str(c.get("name", f"P{idx+1}")) for idx, c in enumerate(components)]
            stresses = [float(c.get("peak_stress_mpa") or 0.0) for c in components]
            if any(s > 0 for s in stresses):
                p_bar = pg.PlotWidget(background=COLORS["chart_bg"])
                self._configure_plot(p_bar, tr("Assembly component"), tr("Maximum von Mises stress (MPa)"))
                p_bar.showGrid(x=False, y=True, alpha=0.25)
                x = np.arange(len(stresses))
                bar_item = pg.BarGraphItem(
                    x=x, height=stresses, width=0.6,
                    brush=series_color(0)
                )
                p_bar.addItem(bar_item)
                ax = p_bar.getAxis("bottom")
                ax.setTicks([list(enumerate(names))])
                self._subtabs_graphs.addTab(p_bar, tr("Component stresses"))
                has_any_plot = True

        self._no_graphs_label.setVisible(not has_any_plot)
        self._tabs.setTabVisible(self._tabs.indexOf(self._tab_graphs), has_any_plot)

    def _configure_plot(self, plot, xlabel: str = "", ylabel: str = ""):
        """Set the axes and grid of a plot as in MDAO."""
        ink = COLORS["chart_fg"]
        plot.showGrid(x=True, y=True, alpha=0.3)
        plot.setLabel("bottom", xlabel, color=ink)
        plot.setLabel("left", ylabel, color=ink)
        for ax_name in ("left", "bottom"):
            ax = plot.getAxis(ax_name)
            ax.setPen(ink)
            ax.setTextPen(ink)
            # Units are already in the label; an automatic "(x0.001)" prefix would contradict them.
            ax.enableAutoSIPrefix(False)
        plot.addLegend(offset=(10, 10), labelTextColor=ink)

    # -- summary -------------------------------------------------------
    def _add_overview_section(self, title, rows):
        group = QtWidgets.QGroupBox(title)
        grid = QtWidgets.QGridLayout(group)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 2)
        for index, row in enumerate(rows):
            label, value = row[:2]
            meaning = row[2] if len(row) > 2 else ""
            key_widget = QtWidgets.QLabel(label)
            key_widget.setWordWrap(True)
            key_widget.setToolTip(meaning)
            value_widget = QtWidgets.QLabel(value)
            value_widget.setWordWrap(True)
            value_widget.setToolTip(meaning)
            set_look(value_widget, strong=True)
            value_widget.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            value_widget.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(key_widget, index, 0)
            grid.addWidget(value_widget, index, 1)
        self._summary_layout.addWidget(group)
        group.show()

    def _populate_performance_overview(self):
        data = self._data
        sections = result_metric_sections(data)
        metrics = {label: (value, meaning) for _, rows in sections for label, value, meaning in rows}
        preferred = (tr("Mass"), tr("Maximum von Mises stress"), tr("Maximum displacement"),
                     tr("Minimum yield safety factor"), tr("Structural compliance"))
        highlights = [label for label in preferred if label in metrics][:4]
        if highlights:
            cards = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(cards)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(24)
            for index, label in enumerate(highlights):
                value, meaning = metrics[label]
                card = QtWidgets.QWidget()
                layout = QtWidgets.QVBoxLayout(card)
                layout.setContentsMargins(0, 0, 0, 6)
                layout.setSpacing(0)
                title_widget = QtWidgets.QLabel(label)
                title_widget.setObjectName("FieldHint")
                title_widget.setWordWrap(True)
                title_widget.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom)
                layout.addWidget(title_widget, 1)
                value_widget = QtWidgets.QLabel(value)
                value_widget.setObjectName("ResultHighlightValue")
                value_widget.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                layout.addWidget(value_widget)
                card.setToolTip(meaning)
                grid.addWidget(card, 0, index)
                grid.setColumnStretch(index, 1)
            self._summary_layout.addWidget(cards)
            cards.show()

        self._add_overview_section(tr("Run status"), result_state_rows(data))
        for title, rows in sections:
            # The cards above already show the highlighted values.
            rows = [row for row in rows if row[0] not in highlights]
            if rows:
                self._add_overview_section(title, rows)
        for notice in result_notices(data):
            label = QtWidgets.QLabel(notice)
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self._summary_layout.addWidget(label)
            label.show()
        elapsed = data.get("solver_elapsed_s")
        if elapsed is None and isinstance(data.get("timing"), dict):
            elapsed = sum(float(value or 0) for value in data["timing"].values())
        if elapsed is not None:
            self._add_overview_section(tr("Run time"), [(tr("Elapsed time"), _fmt(elapsed, "s"))])
        self._summary_layout.addStretch(1)

    def _populate_summary(self):
        while self._summary_layout.count():
            item = self._summary_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        data = self._data
        if data.get("type") in {"fea", "external_solver"}:
            self._populate_performance_overview()
            return
        # Run
        meta_group = QtWidgets.QGroupBox(tr_c("results", "Run"))
        meta_grid = QtWidgets.QGridLayout(meta_group)
        meta_grid.setContentsMargins(10, 8, 10, 8)
        meta_rows = [
            (tr("Analysis"), shown_value(data["analysis_type"]) if data.get("analysis_type") else analysis_label(data)),
            *result_state_rows(data),
        ]
        elapsed = data.get("solver_elapsed_s")
        if elapsed is None and isinstance(data.get("timing"), dict):
            elapsed = sum(float(value or 0.0) for value in data["timing"].values())
        if elapsed is not None:
            meta_rows.append((tr("Runtime"), _fmt(elapsed, "s")))
        for idx, (lbl, val) in enumerate(meta_rows):
            k = QtWidgets.QLabel(lbl)
            k.setObjectName("FieldHint")
            v = QtWidgets.QLabel(val)
            set_look(v, strong=True)
            v.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            meta_grid.addWidget(k, idx, 0)
            meta_grid.addWidget(v, idx, 1)
        self._summary_layout.addWidget(meta_group)


        self._summary_layout.addStretch(1)

    # -- export and clipboard -------------------------------------------
    def _on_export_pdf_clicked(self):
        self.export_pdf_requested.emit()

    def _export_csv(self):
        """Write all tables to CSV files."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, tr("Choose a folder for the CSV files")
        )
        if folder:
            save_file(self, folder, self._write_csv_files)

    def _write_csv_files(self, folder: Path) -> None:
        # A file reads the same whatever language the program has.
        if _has_tables(self._data):
            with in_english():
                write_result_tables(self._data, self._probe, folder)
        else:
            shown = self._subtabs_tables.currentIndex()
            with in_english():
                self._populate_tables()
                self._write_tables(folder)
            self._populate_tables()
            self._subtabs_tables.setCurrentIndex(shown)

    def _write_tables(self, folder: Path) -> None:
        for tab_idx in range(self._subtabs_tables.count()):
            tab_title = self._subtabs_tables.tabText(tab_idx).replace(" ", "_").lower()
            widget = self._subtabs_tables.widget(tab_idx)
            if not isinstance(widget, QtWidgets.QTableWidget):
                continue

            with (folder / f"result_{tab_title}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(widget.horizontalHeaderItem(col).text() for col in range(widget.columnCount()))
                for row in range(widget.rowCount()):
                    cells = [widget.item(row, col) for col in range(widget.columnCount())]
                    writer.writerow(cell.text() if cell else "" for cell in cells)

    def _copy_summary(self):
        """Copy the main results to the clipboard."""
        data = self._data
        lines = [
            tr("PyLCSS {type} simulation results", type=data.get('type', 'CAE').upper()),
            "=" * 40,
            *(f"{label}: {value}" for label, value in result_state_rows(data)),
        ]
        rtype = str(data.get("type", "")).lower()
        if rtype == "crash":
            lines.extend(f"{measure.title}: {measure.text}" for measure in crash_measures(data))
        else:
            for title, rows in result_metric_sections(data):
                lines.extend(["", title, *(f"{label}: {value}" for label, value, _ in rows)])
            lines.extend(result_notices(data))
        text = "\n".join(lines)
        QtGui.QGuiApplication.clipboard().setText(text)
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), tr("Summary copied to the clipboard."))
