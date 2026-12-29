# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The Results page of an analysis, a crash run and a size or shape optimization."""

from __future__ import annotations

import html
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.crash.evaluation import crash_result_filters
from pylcss.cae.studies.mesh_convergence import followed_results, refinement_problem
from pylcss.cae.user_interface.cad.crash_tables import crash_measures
from pylcss.cae.user_interface.cad.optimization_run import OptimizationRun
from pylcss.cae.user_interface.cad.result_presentation import crash_status_rows
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import add_choices, choose, chosen
from pylcss.user_interface.common.ui_kit import Notice, field_hint

from . import layouts
from .fea_answers import FeaAnswers, stress_doubt
from .form_rows import FieldGrid, SectionPanel
from .forms import SettingsForm
from .mesh_convergence_view import better_level, size_text
from .page_base import Page, show_rows, value_rows
from .shape_opt_results import OptimizationOverview, OptimizationResults, can_export_solid, design_actions


def _singular_design_note(payload: dict[str, Any]) -> str:
    """Warn when a stress that has no limit decided an optimized design."""
    if not payload.get("singular_peak") or not OptimizationRun(payload["shape_opt"]).limits_peak_stress:
        return ""
    return html.escape(tr(
        "The maximum von Mises stress is at a support or a sharp inner edge, where it grows with every mesh "
        "refinement. This value decided the design. Take the stress from the nodes away from supports, or "
        "model the real fillet.")) + f"<br><a href='solver'>{tr('Open optimization settings')}</a>"


class ResultsPage(Page):
    """The answer of the study on top, then the 3D view, the checks and the files."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Results"))
        # The workbench puts its settings of the 3D view (field, color scale, markers) here.
        self.display_index = self.body.count()
        self.cases = self.answers = self.optimization = self.crash_status = None
        result = workbench.result
        if result is None:
            if workbench.live_run is not None:
                self.optimization = OptimizationOverview()
                self.body.addWidget(self.optimization)
                self.show_run(workbench.live_run)
            else:
                self.body.addWidget(field_hint(tr("Run the study to see results.")))
            return
        payload = (result.case(workbench.active_case) if workbench.active_case else result.primary) or {}
        if len(result.results) > 1:
            self._add_cases(result.results)
        self._add_answer(payload)
        self.stress_notice = Notice()
        self.stress_notice.linkActivated.connect(lambda step: workbench._select((step, None)))
        self.body.addWidget(self.stress_notice)
        self.warnings = Notice()
        self.warnings.show_lines(map(tr_message, result.warnings))
        self.body.addWidget(self.warnings)
        self.update_summary(payload)
        self.body.addWidget(field_hint(
            tr("Elapsed time {elapsed_s:.1f} s", elapsed_s=result.elapsed_s) if self.study.kind == "crash"
            else tr("Solved in {elapsed_s:.1f} s.", elapsed_s=result.elapsed_s)))
        self._add_tables(payload)
        self._add_stress_checks(payload)
        self._add_files(payload)

    # -- sections ------------------------------------------------------------------------

    def _add_cases(self, results) -> None:
        form = FieldGrid()
        self.cases = QtWidgets.QComboBox()
        add_choices(self.cases, results, tr_message)
        choose(self.cases, self.workbench.active_case or next(iter(results)))
        self.cases.currentIndexChanged.connect(lambda _index: self.workbench.show_case(chosen(self.cases)))
        form.add_row(tr("Load case"), self.cases)
        self.body.addWidget(form)
        self.display_index = self.body.count()

    def _add_answer(self, payload: dict[str, Any]) -> None:
        if self.study.kind == "fea":
            self.answers = FeaAnswers(refinable=not refinement_problem(self.study))
            self.answers.check_requested.connect(self.workbench.run_mesh_convergence)
            self.answers.modes.mode_chosen.connect(lambda field: self.workbench.viewer.set_result_field(field))
            self.body.addWidget(self.answers)
            return  # The settings of the 3D view stay above the answers.
        if self.study.kind == "crash":
            status, summary = SectionPanel(tr("Run status")), SectionPanel(tr("Summary"))
            self.crash_status, self.crash_values = value_rows(status), value_rows(summary)
            self.body.addWidget(status)
            self.display_index = self.body.count()
            self.body.addWidget(summary)
            return
        self.optimization = OptimizationResults(payload)
        self.body.addWidget(self.optimization)
        self.display_index = self.body.count()

    def _button(self, text: str, action) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda _checked=False: action())
        self.body.addWidget(button)
        return button

    def _add_tables(self, payload: dict[str, Any]) -> None:
        workbench = self.workbench
        if self.study.kind != "crash":
            self._button(tr("Open tables"), lambda: workbench.results.open_detailed_results("overview"))
            return
        histories = (payload.get("histories") or {}).get("raw") or {}
        if len(histories.get("time_ms", [])) >= 2:
            self._button(tr("Crash curves"), lambda: workbench.show_result_tables("crash_curves"))
        self._button(tr("Open checks and tables"), lambda: workbench.show_result_tables("crash_checks"))
        if crash_result_filters(payload) is not None:
            filters = SettingsForm(self.study.solver, layouts.crash_filter_layout(self.study))
            filters.changed.connect(lambda *_: workbench.refilter_crash_results())
            self.body.addWidget(filters)

    def _add_stress_checks(self, payload: dict[str, Any]) -> None:
        """Other meshes for an analysis, the stress of the first design for an optimization."""
        workbench = self.workbench
        if self.study.kind == "fea" and not payload.get("is_envelope") and followed_results(payload):
            self._add_mesh_convergence(payload)
        if payload.get("_baseline_contour") and payload.get("stress") is not None:
            compare = QtWidgets.QPushButton(tr("Show baseline stress"))
            compare.setCheckable(True)
            compare.setToolTip(tr("Both designs use the same color scale and the undeformed geometry."))

            def compare_toggled(baseline: bool) -> None:
                compare.setText(tr("Show selected design stress") if baseline else tr("Show baseline stress"))
                workbench.show_optimization_stress(baseline)

            compare.toggled.connect(compare_toggled)
            self.body.addWidget(compare)

    def _add_mesh_convergence(self, payload: dict[str, Any]) -> None:
        workbench, record = self.workbench, payload.get("mesh_convergence")
        level = better_level(record) if record else None
        if level is not None and workbench.has_finer_runs():
            size = size_text(record["levels"][level]["size_mm"])
            self._button(tr("Use the {size} mesh", size=size), lambda: workbench.use_finer_mesh(level))
        check, problem = self._button(tr("Mesh convergence…"), workbench.run_mesh_convergence), refinement_problem(self.study)
        check.setEnabled(not problem)
        check.setToolTip(tr_message(problem) if problem
                         else tr("Solves other meshes to find the error that comes from the mesh."))

    def _add_files(self, payload: dict[str, Any]) -> None:
        workbench, run = self.workbench, payload.get("shape_opt")
        exports = QtWidgets.QMenu(self)
        exports.setToolTipsVisible(True)
        if run:
            for button in design_actions(workbench, run):
                self.body.addWidget(button)
            if can_export_solid(run):
                exports.addAction(tr("Design as STEP…"), workbench.export_shape_opt_step)
            if run.get("has_morphed_meshes"):
                exports.addAction(tr("Design as STL…"), workbench.export_shape_opt_stl)
        exports.addAction(tr("Result fields…"), workbench.export_results).setToolTip(
            tr("Save the result fields and the summary as JSON or HDF5."))
        exports.addAction(tr("Report (PDF)…"), workbench.export_report_pdf).setToolTip(
            tr("Save a PDF report with 3D views, setup, tables and charts."))
        export = QtWidgets.QPushButton(tr("Export"))
        export.setMenu(exports)
        self.body.addWidget(export)

    # -- content -------------------------------------------------------------------------

    def show_run(self, run) -> None:
        """The best design so far of an optimization that still runs."""
        if self.optimization is not None and self.workbench.result is None:
            self.optimization.show_run(run, running=True)

    def refresh_actions(self) -> None:
        """Nothing on this page depends on what runs."""

    def update_summary(self, payload: dict[str, Any] | None) -> None:
        payload = payload if isinstance(payload, dict) else {}
        if self.cases is not None:
            with QtCore.QSignalBlocker(self.cases):
                choose(self.cases, self.workbench.active_case or chosen(self.cases))
        note = ""
        if self.answers is not None:
            self.answers.show_result(payload)  # with its own note
        elif self.crash_status is not None:
            show_rows(self.crash_status, crash_status_rows(payload))
            show_rows(self.crash_values, [(measure.title, measure.text) for measure in crash_measures(payload)])
        elif self.optimization is not None and payload.get("shape_opt"):
            self.optimization.show_payload(payload)
            # The maximum that the notes are about does not count for the other stress measures.
            if payload["shape_opt"].get("stress_metric") in {None, "Peak Nodal"}:
                note = _singular_design_note(payload) or stress_doubt(payload, tr("Refine the mesh"))
        self.stress_notice.setText(note)
        self.stress_notice.setVisible(bool(note))


__all__ = ["ResultsPage"]
