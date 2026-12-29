# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The Results page of a topology optimization and of a lattice."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6 import QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.design_studio.topology_optimization.geometry.export_formats import topopt_export_formats
from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
    lattice_generation_unavailable_reason,
    topology_source,
)
from pylcss.cae.design_studio.topology_optimization.verification.fea_analysis import topopt_fea_unavailable_reason
from pylcss.cae.user_interface.cad.result_fields import density_preview_values
from pylcss.cae.user_interface.lattice.optimization_form import LatticeGenerationForm
from pylcss.cae.user_interface.lattice.results import is_lattice, lattice_sections
from pylcss.cae.user_interface.study.forms import SectionPanel
from pylcss.cae.user_interface.study.page_base import Page, either, show_rows, value_rows
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.ui_kit import Notice, OutcomeLabel, field_hint

from .overview import DesignOverview
from .results import cad_text, fea_rows, fea_state
from .threshold import RetainedThreshold
from .verification_form import VerificationForm


class TopologyResultsPage(Page):
    """The design, then the steps after the optimization: threshold, CAD body or lattice, FEA, export."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Results"))
        # The workbench puts its settings of the 3D view (field, color scale) here.
        self.display_index = self.body.count()
        self.overview = self.threshold = None
        self._payload: dict[str, Any] = {}
        result = workbench.result
        if result is None:
            if workbench.live_run is not None:
                self.overview = DesignOverview()
                self.body.addWidget(self.overview)
                self.show_run(workbench.live_run)
            else:
                self.body.addWidget(field_hint(
                    tr("Generate the lattice to see results.") if self.study.kind == "lattice"
                    else tr("Run the study to see results.")))
            return
        self._payload = result.case(workbench.active_case) or result.primary or {}
        self._elapsed_s = result.elapsed_s
        self._optimized = self.study.kind == "topopt"
        self._lattice = is_lattice(self._payload)
        self._add_design()
        self.warnings = Notice()
        self.body.addWidget(self.warnings)
        self.display_index = self.body.count()
        if self._optimized:
            self._add_threshold()
            self._add_geometry()
            self._add_verification()
        self._add_files()
        self.update_summary(self._payload)

    # -- sections ------------------------------------------------------------------------

    def _add_design(self) -> None:
        if self._optimized:
            self.overview = DesignOverview()
            self.body.addWidget(self.overview)
        for title, rows in [] if self._optimized else lattice_sections(self._payload):
            section = SectionPanel(title)
            show_rows(value_rows(section), rows)
            self.body.addWidget(section)

    def _add_threshold(self) -> None:
        densities = density_preview_values(self._payload)
        if densities is None:
            return
        self.threshold = RetainedThreshold(self._payload, densities)
        self.threshold.previewed.connect(self.workbench.preview_topology_density)
        self.threshold.applied.connect(self.workbench.apply_retained_threshold)
        self.body.addWidget(self.threshold)

    def _add_geometry(self) -> None:
        """The CAD body of a solid design, or the cells of a lattice design."""
        self.lattice = None
        if self._lattice:
            self.lattice = LatticeGenerationForm(self.study.solver, self._payload)
            self.lattice.changed.connect(self._store_setting)
            self.lattice.generate.clicked.connect(lambda: self.workbench.run_topology_job("lattice"))
            self.body.addWidget(self.lattice)
        self.cad_section = SectionPanel(tr("Envelope of the lattice") if self._lattice else tr("CAD body"))
        self.build_cad = QtWidgets.QPushButton()
        self.build_cad.setToolTip(tr("Create a CAD body with smooth faces for STEP export and FEA."))
        self.build_cad.clicked.connect(lambda: self.workbench.run_topology_job("cad"))
        self.cad_status = field_hint("")
        self.cad_section.body_layout.addWidget(self.cad_status)
        self.cad_section.body_layout.addWidget(self.build_cad)
        self.body.addWidget(self.cad_section)

    def _add_verification(self) -> None:
        self.fea_section = SectionPanel(tr("FEA verification"))
        self.fea_outcome = OutcomeLabel()
        self.fea_section.body_layout.addWidget(self.fea_outcome)
        self.fea_values = value_rows(self.fea_section)
        self.verify_fea = QtWidgets.QPushButton(tr("Verify with FEA"))
        self.verify_fea.clicked.connect(lambda: self.workbench.run_topology_job("fea"))
        self.fea_section.body_layout.addWidget(self.verify_fea)
        self.body.addWidget(self.fea_section)
        self.fea_settings = VerificationForm(self.study.solver, self._payload)
        self.fea_settings.changed.connect(self.workbench._set_modified)
        self.fea_settings.changed.connect(lambda: self.update_summary(self._payload))
        self.body.addWidget(self.fea_settings)

    def _add_files(self) -> None:
        workbench = self.workbench
        tables = QtWidgets.QPushButton(tr("Open tables"))
        tables.clicked.connect(lambda: workbench.results.open_detailed_results("overview"))
        self.body.addWidget(tables)
        exports = QtWidgets.QMenu(self)
        exports.setToolTipsVisible(True)
        self.export_geometry = exports.addAction(tr("Geometry…"), lambda: workbench.run_topology_job("export"))
        if self._optimized:
            exports.addAction(tr("Result fields…"), workbench.export_results).setToolTip(
                tr("Save the result fields and the summary as JSON or HDF5."))
        exports.addAction(tr("Report (PDF)…"), workbench.export_report_pdf).setToolTip(
            tr("Save a PDF report with 3D views, setup, tables and charts."))
        export = QtWidgets.QPushButton(tr("Export"))
        export.setMenu(exports)
        self.body.addWidget(export)

    # -- content -------------------------------------------------------------------------

    def show_run(self, run: Mapping[str, Any]) -> None:
        if self.overview is not None and self.workbench.result is None:
            self.overview.show_run(run)

    def update_summary(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict) or self.workbench.result is None:
            return
        self._payload = payload
        if self._optimized:
            self.overview.show_result(topology_source(payload), self._elapsed_s)
        warnings = [*(payload.get("warnings") or []), *((payload.get("cad_reconstruction") or {}).get("warnings") or [])]
        if payload.get("fea_analysis_error"):
            warnings.append(payload["fea_analysis_error"])
        self.warnings.show_lines(map(tr_message, warnings))
        self.refresh_actions()

    def refresh_actions(self) -> None:
        """What can be done now with the result, and how far the steps after the run are."""
        if not self._payload:
            return
        payload, jobs = self._payload, self.workbench.topology_jobs
        busy = self.workbench._execution_is_active() or jobs.running()
        formats = topopt_export_formats(payload)
        self.export_geometry.setEnabled(not busy and bool(formats))
        self.export_geometry.setToolTip(tr("Save the result geometry as {formats}.", formats=either(
            tr("STEP solid of triangles") if name == "FSTEP" else tr("CalculiX mesh") if name == "INP" else name
            for name in formats)))
        if not self._optimized:
            return
        if self.threshold is not None:
            self.threshold.set_busy(busy)
        generated = bool(payload.get("generated_lattice"))
        missing = lattice_generation_unavailable_reason(payload) if self._lattice else ""
        if self.lattice is not None:
            self.lattice.show_result(payload)
            self.lattice.generate.setEnabled(not busy and not missing)
            self.lattice.generate.setToolTip(tr_message(missing))
        self._refresh_cad(payload, busy, offered=not self._lattice or bool(missing and not generated))
        self._refresh_verification(payload, busy, offered=not self._lattice or generated)

    def _refresh_cad(self, payload: Mapping[str, Any], busy: bool, *, offered: bool) -> None:
        built = built_cad(payload) is not None
        self.cad_section.setVisible(offered)
        self.cad_status.setText(cad_text(payload))
        self.cad_status.setVisible(bool(self.cad_status.text()))
        self.build_cad.setText(tr("Draw again") if built else tr("Build CAD"))
        self.build_cad.setVisible(not built or bool(payload.get("_cad_display_error")))
        self.build_cad.setEnabled(not busy)

    def _refresh_verification(self, payload: Mapping[str, Any], busy: bool, *, offered: bool) -> None:
        self.fea_section.setVisible(offered)
        self.fea_settings.setVisible(offered)
        text, tone = fea_state(payload)
        self.fea_outcome.set_outcome(text, tone)
        self.fea_outcome.setVisible(bool(text))
        show_rows(self.fea_values, fea_rows(payload))
        # Without a CAD body, this step builds it first.
        missing = topopt_fea_unavailable_reason(payload) if self._lattice or built_cad(payload) is not None else ""
        self.verify_fea.setEnabled(not busy and not missing)
        self.verify_fea.setToolTip(
            tr_message(missing) or tr("Linear FEA of the result geometry for every load case."))

    def _store_setting(self, name: str, value) -> None:
        """Save a setting of a step after the optimization, whose result stays valid."""
        self.study.solver.set_property(name, value)
        self.workbench._set_modified()


__all__ = ["TopologyResultsPage"]
