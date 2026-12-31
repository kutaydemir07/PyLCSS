# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Results page of a generative study: the values of one design and what can be done with it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6 import QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.design_studio.topology_optimization.verification.fea_analysis import topopt_fea_unavailable_reason
from pylcss.cae.studies.study_items import OBSTACLE
from pylcss.cae.user_interface.cad.result_presentation import fea_result, metric_value
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.page_base import show_rows, value_rows
from pylcss.cae.user_interface.topology.convergence_chart import ConvergenceChart
from pylcss.cae.user_interface.topology.results import fea_state
from pylcss.cae.user_interface.topology.results_page import TopologyResultsPage
from pylcss.cae.user_interface.topology.verification_form import VerificationForm
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.theme_manager import set_look
from pylcss.user_interface.common.ui_kit import Notice, OutcomeLabel, field_hint
from pylcss.user_interface.shell import set_icon

from .cards import state_text
from .designs import ShownDesign
from .values import (
    BEST_NAMES, BY_KEY, STATE_TONES, cost_rows, described, material_name, method_text, reason_texts, target_text,
    value_rows_of,
)


class DesignPanel(QtWidgets.QWidget):
    """What one design is, whether it meets the requirements, and its values."""

    def __init__(self) -> None:
        super().__init__()
        self.name = QtWidgets.QLabel()
        set_look(self.name, strong=True)
        self.star = QtWidgets.QToolButton()
        self.star.setCheckable(True)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(self.name, 1)
        head.addWidget(self.star)
        self.about = field_hint("")
        self.mass = QtWidgets.QLabel()
        self.mass.setObjectName("ResultHighlightValue")
        self.outcome = OutcomeLabel()
        self.best = field_hint("")
        self.reasons = Notice()
        self.values = SectionPanel(tr("Values"))
        self._value_rows = value_rows(self.values)
        self.cases = SectionPanel(tr("Load cases"))
        self._case_rows = value_rows(self.cases)
        self.cost = SectionPanel(tr("Cost per part"))
        self._cost_rows = value_rows(self.cost)
        self.course = SectionPanel(tr("Convergence"), collapsed=True)
        self.chart = ConvergenceChart(compact=True)
        self.course.body_layout.addWidget(self.chart)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(head)
        for widget in (self.about, self.mass, self.outcome, self.best, self.reasons, self.cases,
                       self.values, self.cost, self.course):
            layout.addWidget(widget)

    def show_design(self, design: ShownDesign) -> None:
        row = design.row
        self.name.setText(design.title)
        self.about.setText(described(row) if row else ", ".join(filter(None, (
            material_name(design.material), method_text(design.method, design.directions),
            target_text(design.target, design.target_unit)))))
        self.mass.setText(BY_KEY["mass_g"].text(design.values()))
        self.mass.setVisible(bool(self.mass.text()))
        self.outcome.set_outcome(state_text(design), STATE_TONES.get(design.state, ""))
        self.show_favorite(design)
        self.best.setText("\n".join(BEST_NAMES[label] for label in row["best"]) if row else "")
        self.best.setVisible(bool(self.best.text()))
        self.reasons.show_lines(reason_texts(row) if row else [tr_message(design.error)] if design.error else [])
        self.values.setVisible(row is not None)
        cases = (row or {}).get("case_values", ())
        self.cases.setVisible(len(cases) > 1)
        if len(cases) > 1:
            show_rows(self._case_rows, [
                (tr_name(case["name"]),
                 " · ".join(BY_KEY[key].text(case).replace(" ", "\u00a0")
                            for key in ("stress_mpa", "displacement_mm")),
                 tr("Design stress and maximum displacement"))
                for case in cases])
        self.cost.setVisible(bool(row and cost_rows(row)))
        if row is not None:
            show_rows(self._value_rows, [entry for entry in value_rows_of(row) if entry[0] != BY_KEY["mass_g"].name])
            show_rows(self._cost_rows, cost_rows(row))
        run = design.output if design.output is not None else design.course
        if run:
            self.chart.show_run(run)
        self.course.setVisible(bool(run) and not self.chart.isHidden())

    def show_favorite(self, design: ShownDesign) -> None:
        favorite = bool(design.row and design.row["favorite"])
        self.star.setVisible(design.finished)
        self.star.setChecked(favorite)
        set_icon(self.star, "ph.star-fill" if favorite else "ph.star")
        text = tr("Remove from the favorites") if favorite else tr("Add to the favorites")
        self.star.setToolTip(text)
        self.star.setAccessibleName(text)


class DesignResultsPage(TopologyResultsPage):
    """The page beside all designs, and beside one design in the 3D view."""

    def __init__(self, workbench) -> None:
        self.design: ShownDesign | None = None
        self.panel = DesignPanel()
        self.switch = QtWidgets.QPushButton()
        self.fea_section = None
        super().__init__(workbench)

    # -- parts ------------------------------------------------------------------------------------
    def _add_run(self) -> None:
        if self.workbench.live_run is None:
            self.body.addWidget(field_hint(tr("Run the study to see its designs.")))
            return
        self.progress = field_hint("")
        self.body.addWidget(self.progress)
        self._add_design()
        self.show_run(self.workbench.live_run)

    def _add_design(self) -> None:
        self.overview = None
        self.switch.clicked.connect(lambda *_: self.workbench.switch_design_view())
        self.panel.star.clicked.connect(lambda *_: self.workbench.explorer.toggle_favorite(self.design))
        self.body.addWidget(self.switch)
        self.obstacles = QtWidgets.QCheckBox(tr("Show the obstacles"))
        self.obstacles.setChecked(self.workbench.obstacles_shown)
        self.obstacles.toggled.connect(self.workbench.show_obstacles)
        self.body.addWidget(self.obstacles)
        self.body.addWidget(self.panel)

    def _add_threshold(self) -> None:
        """The threshold belongs to the design that was checked with an FEA, so it is not changed afterwards."""

    def _add_verification(self) -> None:
        self.fea_section = SectionPanel(tr("FEA verification"))
        self.fea_outcome = OutcomeLabel()
        self.fea_section.body_layout.addWidget(self.fea_outcome)
        self.fea_values = value_rows(self.fea_section)
        self.verify_fea = QtWidgets.QPushButton(tr("Repeat the FEA"))
        self.verify_fea.clicked.connect(lambda: self.workbench.run_topology_job("fea"))
        self.fea_section.body_layout.addWidget(self.verify_fea)
        self.body.addWidget(self.fea_section)
        self.fea_settings = VerificationForm(self.study.solver, self._payload, limits=False)
        self.fea_settings.changed.connect(self.workbench._set_modified)
        self.fea_settings.changed.connect(lambda: self.update_summary(self._payload))
        self.body.addWidget(self.fea_settings)

    # -- content ----------------------------------------------------------------------------------
    def show_run(self, run: Mapping[str, Any]) -> None:
        if self.workbench.result is None and self.workbench.live_run is not None:
            states = run["designs"]
            done = sum(state.done for state in states)
            self.progress.setText(tr("{done} of {total} designs calculated", done=done, total=len(states)))

    def show_design(self, design: ShownDesign | None) -> None:
        """Show a design that is finished, running or failed."""
        self.design = design
        self.panel.setVisible(design is not None)
        self._show_switch()
        if design is not None:
            self.panel.show_design(design)
        finished = design is not None and design.output is not None and self.workbench.result is not None
        for index in range(self.body.indexOf(self.panel) + 1, self.body.count()):
            widget = self.body.itemAt(index).widget()
            if widget is not None and widget is not self.workbench.results:
                widget.setVisible(finished)
        if finished:
            self.update_summary(design.output)

    def _show_switch(self) -> None:
        in_view = self.workbench.design_in_view
        self.switch.setText(tr("All designs") if in_view else tr("Show in 3D"))
        set_look(self.switch, primary=not in_view)
        self.switch.setVisible(in_view or bool(self.design and self.design.output is not None))
        self.obstacles.setVisible(in_view and any(part.role == OBSTACLE for part in self.study.parts))

    def update_summary(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict) or self.workbench.result is None:
            return
        self._payload = payload
        self.fea_settings.result = payload
        reasons = (payload.get("design") or {}).get("reasons") or ()
        # An unfinished design has many flaws, and none of them says more than that it is unfinished.
        warnings = [] if payload.get("stopped") else [
            text for text in [*(payload.get("warnings") or []),
                              *((payload.get("cad_reconstruction") or {}).get("warnings") or [])]
            if text not in reasons]
        if payload.get("fea_analysis_error") and payload["fea_analysis_error"] not in reasons:
            warnings.append(payload["fea_analysis_error"])
        self.warnings.show_lines(map(tr_message, warnings))
        self.refresh_actions()

    def refresh_actions(self) -> None:
        if self.fea_section is not None:
            super().refresh_actions()

    def _refresh_verification(self, payload: Mapping[str, Any], busy: bool, *, offered: bool) -> None:
        state = payload.get("fea_analysis_status")
        text, tone = fea_state(payload) if state != "completed" else ("", "")
        self.fea_outcome.set_outcome(text, tone)
        self.fea_outcome.setVisible(bool(text))
        show_rows(self.fea_values, _fea_rows(payload))
        missing = topopt_fea_unavailable_reason(payload) if built_cad(payload) is not None else ""
        self.verify_fea.setText(tr("Repeat the FEA") if fea_result(payload) else tr("Verify with FEA"))
        self.verify_fea.setEnabled(not busy and not missing)
        self.verify_fea.setToolTip(tr_message(missing) or tr(
            "Linear FEA of the CAD body for every load case, with the mesh settings below."))


def _fea_rows(payload: Mapping[str, Any]) -> list[tuple[str, ...]]:
    """What the FEA was made with. Its results are among the values of the design."""
    analysis = fea_result(payload)
    if not analysis:
        return []
    of_surface = analysis.get("source") == "topopt_surface_fea"
    rows = [(tr("Geometry"), tr("Smooth surface") if of_surface else tr("CAD body"))]
    if analysis.get("mesh") is not None:
        rows.append((tr("Elements"), f"{analysis['mesh'].t.shape[1]:,}"))
    distances = analysis.get("unchecked_distances_mm")
    if distances:
        rows.append((tr("Stress exclusions"), tr("Supports {supports}, edges {edges}",
                     supports=metric_value(distances[0], "mm"), edges=metric_value(distances[1], "mm"))))
    if analysis.get("load_case"):
        rows.append((tr("Load case shown"), tr_name(analysis["load_case"])))
    return rows


__all__ = ["DesignResultsPage"]
