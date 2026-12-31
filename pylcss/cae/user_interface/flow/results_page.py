# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The Results page of a CFD study: the numbers, the view of the flow, and the files."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.forms import SettingsForm
from pylcss.cae.user_interface.study.page_base import Page, show_rows, value_rows
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.ui_kit import Notice, field_hint

from .layouts import view_layout
from .scene import FlowScene
from .texts import by_interest, ended_text, main_rows, quantity_name

__all__ = ["FlowResultsPage"]

_LISTED = 8


class FlowResultsPage(Page):
    display_index = 1  # where the hidden panel of the other studies sits

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Results"))
        self.values = SectionPanel(tr("Main results"))
        self._values = value_rows(self.values)
        self.view_form: SettingsForm | None = None
        self.finish: QtWidgets.QPushButton | None = None
        result = workbench.result
        if result is None:
            self._prepare_run()
            return
        payload = result.primary or {}
        rows = main_rows(payload)
        show_rows(self._values, rows)
        self.body.addWidget(self.values)
        self.notice = Notice()
        self.notice.show_lines(map(tr_message, payload.get("warnings") or ()))
        self.body.addWidget(self.notice)
        self.body.addWidget(field_hint(ended_text(payload)))
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        tables = QtWidgets.QPushButton(tr("Tables and charts"))
        tables.clicked.connect(lambda: workbench.show_result_tables())
        buttons.addWidget(tables, 1)
        buttons.addWidget(self._export_button())
        self.body.addLayout(buttons)
        self.plane_values = SectionPanel(tr("On the cut plane"))
        self._plane_rows = value_rows(self.plane_values)
        self.plane_values.hide()
        self.body.addWidget(self.plane_values)

    # -- while the solver runs -------------------------------------------------------------
    def _prepare_run(self) -> None:
        self.waiting = field_hint(tr("Run the study to see results."))
        self.body.addWidget(self.waiting)
        self.body.addWidget(self.values)
        self.values.hide()
        self.finish = QtWidgets.QPushButton(tr("Finish now"))
        self.finish.setToolTip(tr("Ends the run after this iteration and keeps the result."))
        self.finish.clicked.connect(self.workbench.stop_study)
        self.body.addWidget(self.finish)
        self.finish.hide()
        if self.workbench.live_run is not None:
            self.show_run(self.workbench.live_run)

    def show_run(self, run: Mapping[str, Any]) -> None:
        """The values that the solver has reached."""
        if self.finish is None:
            return
        now = (tr("Iteration {step} of at most {total}", step=int(run["now"]), total=int(run["end"])) if run["steady"]
               else tr("{now} of {end} s", now=format_number(run["now"]), end=format_number(run["end"])))
        self.waiting.setText(now)
        rows = [(quantity_name(item), f"{format_number(float(item['values'][-1, 1]))} {item['unit']}".rstrip())
                for item in by_interest(run["quantities"]) if len(item["values"])]
        show_rows(self._values, rows[:_LISTED])
        self.values.setVisible(bool(rows))
        self.finish.setVisible(run["now"] > 0)

    def refresh_actions(self) -> None:
        """Nothing on this page depends on what else runs."""

    def update_summary(self, _payload: Mapping[str, Any] | None) -> None:
        """The numbers do not depend on the drawn field."""

    # -- the view --------------------------------------------------------------------------
    def show_scene(self, scene: FlowScene) -> None:
        """Offer the settings of the drawn flow."""
        if self.view_form is not None:
            self.view_form.deleteLater()
        self.view_form = SettingsForm(scene.view, view_layout(scene.flow))
        self.view_form.changed.connect(lambda name, _value: self._view_changed(scene, name))
        self.body.insertWidget(self.body.indexOf(self.plane_values), self.view_form)
        self.align_label_columns()
        self.show_plane(scene)

    def _view_changed(self, scene: FlowScene, name: str) -> None:
        if name == "field" and scene.view.get_property("scale") == "Automatic":
            low, high, _note = scene.limits()
            scene.view.update({"low": float(f"{low:.4g}"), "high": float(f"{high:.4g}")})
            self.view_form.refresh_values(skip=name)
        self.workbench.change_flow_view(name)
        self.show_plane(scene)

    def show_plane(self, scene: FlowScene) -> None:
        """What passes the cut plane, and the mean values on it."""
        values = scene.plane_values()
        rows = []
        if values:
            rows = [(tr("Mean velocity"), f"{format_number(values['speed'])} m/s"),
                    (tr("Mean pressure"), f"{format_number(values['pressure'])} Pa")]
            if "temperature" in values:
                rows.append((tr("Mean temperature"), f"{format_number(values['temperature'])} °C"))
            rows += [(tr("Volume flow"), f"{format_number(3600.0 * values['flow'])} m³/h"),
                     (tr("Area"), f"{format_number(values['area'])} mm²")]
        show_rows(self._plane_rows, rows)
        self.plane_values.setVisible(bool(rows))
        if scene.problem:
            self.workbench.statusBar().showMessage(scene.problem, 10000)

    # -- files -----------------------------------------------------------------------------
    def _export_button(self) -> QtWidgets.QPushButton:
        workbench = self.workbench
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addAction(tr("Report (PDF)…"), workbench.export_report_pdf).setToolTip(
            tr("Save a PDF report with 3D views, setup, tables and charts."))
        menu.addAction(tr("Monitored values (CSV)…"), workbench.export_flow_history).setToolTip(
            tr("Every monitored value and residual over the iterations or the time."))
        menu.addAction(tr("Flow field (VTU)…"), workbench.export_results).setToolTip(
            tr("The cells with all fields, for ParaView and other programs."))
        menu.addAction(tr("Open the case folder"), workbench.open_flow_case).setToolTip(
            tr("The OpenFOAM files of this run."))
        button = QtWidgets.QPushButton(tr("Export"))
        button.setMenu(menu)
        return button

    def shown(self) -> None:
        if self.workbench.result is not None:
            # The page is on the screen first; a large result takes a moment to draw.
            QtCore.QTimer.singleShot(0, self, self.workbench.show_flow_result)
