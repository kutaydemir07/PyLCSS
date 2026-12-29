# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The results page of a shape or size optimization, during the run and after it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.shape_optimization import DIMENSION_KINDS
from pylcss.cae.user_interface.cad.optimization_chart import TrialChart
from pylcss.cae.user_interface.cad.optimization_run import DesignVariable, OptimizationRun, Response
from pylcss.cae.user_interface.cad.result_presentation import format_number, metric_value
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.language import listed, sentences
from pylcss.user_interface.common.theme_manager import COLORS, series_color
from pylcss.user_interface.common.ui_kit import OutcomeLabel

from .form_rows import SectionPanel


class _RangeBar(QtWidgets.QWidget):
    """The range of a variable with its baseline (line) and its selected value (dot)."""

    def __init__(self, variable: DesignVariable) -> None:
        super().__init__()
        self._variable = variable
        self.setMinimumWidth(56)
        self.setFixedHeight(16)
        self.setToolTip(tr("{low} to {high}", low=format_number(variable.low),
                           high=metric_value(variable.high, variable.unit)))

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        variable, colors = self._variable, COLORS
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        left, width, middle = 6.0, self.width() - 12.0, self.height() / 2

        def place(value: float) -> float:
            return left + width * min(1.0, max(0.0, (value - variable.low) / ((variable.high - variable.low) or 1.0)))

        painter.setPen(QtGui.QPen(QtGui.QColor(colors["border"]), 3))
        painter.drawLine(QtCore.QPointF(left, middle), QtCore.QPointF(left + width, middle))
        painter.setPen(QtGui.QPen(QtGui.QColor(colors["text_dim"]), 2))
        baseline = place(variable.baseline)
        painter.drawLine(QtCore.QPointF(baseline, middle - 5), QtCore.QPointF(baseline, middle + 5))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(series_color(0)))
        painter.drawEllipse(QtCore.QPointF(place(variable.selected), middle), 4.5, 4.5)


class _Grid(QtWidgets.QWidget):
    """A small table; the first column wraps, so that no value is cut off."""

    def __init__(self, columns: Sequence[str] = ()) -> None:
        super().__init__()
        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(7)
        self._grid.setColumnStretch(0, 1)
        for column, name in enumerate(columns):
            label = QtWidgets.QLabel(name)
            label.setObjectName("FieldHint")
            label.setAlignment(self._side(column))
            self._grid.addWidget(label, 0, column)

    @staticmethod
    def _side(column: int) -> QtCore.Qt.AlignmentFlag:
        side = QtCore.Qt.AlignmentFlag.AlignRight if column else QtCore.Qt.AlignmentFlag.AlignLeft
        return side | QtCore.Qt.AlignmentFlag.AlignVCenter

    def add(self, name: str, cells: Sequence[str | QtWidgets.QWidget]) -> None:
        row = self._grid.rowCount()
        label = QtWidgets.QLabel(name)
        label.setWordWrap(True)
        label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self._grid.addWidget(label, row, 0)
        for column, cell in enumerate(cells, start=1):
            if isinstance(cell, str):
                text = cell
                cell = QtWidgets.QLabel(text)
                cell.setAlignment(self._side(column))
                cell.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self._grid.addWidget(cell, row, column)


class OptimizationOverview(QtWidgets.QWidget):
    """The best design: objective, limits, design variables and the trials that led to it."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.name = QtWidgets.QLabel()
        self.name.setObjectName("FieldHint")
        self.value = QtWidgets.QLabel()
        self.value.setObjectName("ResultHighlightValue")
        self.outcome = OutcomeLabel()
        self.facts = QtWidgets.QLabel()
        self.facts.setObjectName("FieldHint")
        self.facts.setWordWrap(True)
        for widget in (self.name, self.value, self.outcome, self.facts):
            layout.addWidget(widget)
        self.trials_box = SectionPanel(tr("Trials"))
        self.chart = TrialChart(compact=True)
        self.trials_box.body_layout.addWidget(self.chart)
        self.results_box = SectionPanel(tr("Objective and limits"))
        self.variables_box = SectionPanel(tr("Design variables"))
        self._tables: list[QtWidgets.QWidget] = []
        for box in (self.results_box, self.variables_box, self.trials_box):
            layout.addWidget(box)

    def show_run(self, stored: Mapping[str, Any], *, running: bool = False) -> None:
        run = OptimizationRun(stored)
        self._show_headline(run, running)
        for table in self._tables:
            table.hide()
            table.deleteLater()
        results, variables = self._results_table(run), self._variables_table(run)
        self.results_box.body_layout.addWidget(results)
        self.variables_box.body_layout.addWidget(variables)
        self._tables = [results, variables]
        for note in stored.get("notes") or []:
            hint = QtWidgets.QLabel(tr_message(note))
            hint.setObjectName("FieldHint")
            hint.setWordWrap(True)
            self.variables_box.body_layout.addWidget(hint)
            self._tables.append(hint)
        self.trials_box.setVisible(len(run.trials) > 1)
        self.chart.show_run(run)

    def _show_headline(self, run: OptimizationRun, running: bool) -> None:
        objective = run.objective
        self.name.setText(objective.name if objective else "")
        if objective is not None:
            value = metric_value(objective.of(run.selected), objective.unit)
            change = run.change_text(objective)
            self.value.setText(f"{value} <span style='font-size:12pt'>{change}</span>" if change else value)
        if running:
            within = bool(run.run.get("feasible"))
            self.outcome.set_outcome(
                tr("Best design so far") if within else tr("No design meets the limits yet"), "" if within else "warning")
            self.facts.setText(tr("Trial {done} of {total}", done=max(0, len(run.trials) - 1), total=run.run.get("budget")))
            return
        self.outcome.set_outcome(*run.outcome())
        self.facts.setText(sentences(run.facts()))

    @staticmethod
    def _results_table(run: OptimizationRun) -> QtWidgets.QWidget:
        table = _Grid(["", tr_c("column", "Baseline"), tr_c("column", "Selected"), tr("Limit")])
        for response in run.responses:
            before, after = response.of(run.baseline), response.of(run.selected)
            table.add(response.label, [metric_value(before), metric_value(after), _limit_cell(response, after)])
        return table

    @staticmethod
    def _variables_table(run: OptimizationRun) -> QtWidgets.QWidget:
        table = _Grid(["", tr_c("column", "Baseline"), tr_c("column", "Selected"), tr("Range")])
        for variable in run.variables:
            selected = QtWidgets.QLabel(format_number(variable.selected))
            selected.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            selected.setToolTip(variable.bound_text())
            table.add(variable.label, [format_number(variable.baseline), selected, _RangeBar(variable)])
        return table


def _limit_cell(response: Response, value: float | None) -> QtWidgets.QWidget | str:
    if not response.limit or value is None:
        return ""
    exceeded = response.exceeded(value)
    color = COLORS["danger" if exceeded else "success"]
    label = QtWidgets.QLabel(f"{response.limit_text()} <span style='color:{color}'>{'✕' if exceeded else '✓'}</span>")
    label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
    label.setToolTip(tr("Exceeded") if exceeded else tr("At the limit") if response.at_limit(value) else tr("Met"))
    return label


class OptimizationResults(QtWidgets.QWidget):
    """The overview and the verification of the exported design."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        super().__init__()
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(9)
        self.overview = OptimizationOverview()
        self._layout.addWidget(self.overview)
        self.verification = SectionPanel(tr("Verification"))
        self._verification_rows: QtWidgets.QWidget | None = None
        self._layout.addWidget(self.verification)
        self.show_payload(payload)

    def show_payload(self, payload: Mapping[str, Any]) -> None:
        run = payload.get("shape_opt") or {}
        self.overview.show_run(run)
        verification = payload.get("cad_verification") or run.get("verification") or {}
        rows = [*verification_rows(verification), *surface_rows(run.get("step_export") or verification)]
        if self._verification_rows is not None:
            self._verification_rows.hide()
            self._verification_rows.deleteLater()
        table = _Grid()
        for name, value in rows:
            table.add(name, [value])
        self._verification_rows = table
        self.verification.body_layout.addWidget(table)
        self.verification.setVisible(bool(rows))


def design_actions(workbench: Any, run: Mapping[str, Any]) -> list[QtWidgets.QPushButton]:
    """What can be done with the selected design."""
    buttons = []
    changed = any(row.get("optimal") != row.get("initial") for row in run.get("best_variables") or []
                  if row.get("kind") in DIMENSION_KINDS)
    if changed:
        adopt = QtWidgets.QPushButton(tr("Apply the dimensions to the study"))
        adopt.clicked.connect(workbench.apply_shape_opt_parameters)
        buttons.append(adopt)
    if can_export_solid(run):
        verify = QtWidgets.QPushButton(tr("Verify with FEA…"))
        verify.setToolTip(tr("Export the selected design as STEP and analyze it with a new mesh."))
        verify.clicked.connect(workbench.verify_shape_opt_step)
        buttons.append(verify)
    return buttons


def can_export_solid(run: Mapping[str, Any]) -> bool:
    """Whether the design is a solid; shells and beams have no surface to export."""
    return bool(run.get("has_parametric_variables") or run.get("has_morphed_meshes"))


def verification_rows(verification: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The FEA of the exported design, once there is one."""
    status = str(verification.get("status") or "Pending")
    if status == "Pending":
        return []
    rows = [(tr("Status"), tr_message(status))]
    results = verification.get("results") or []
    rows += [(tr("Stress in {case}", case=tr_name(row["case"])) if len(results) > 1 else tr("Stress"),
              metric_value(row["stress_mpa"], "MPa")) for row in results]
    rows += [(tr("Problem"), tr_message(problem)) for problem in verification.get("failures") or []]
    if verification.get("not_checked"):
        rows.append((tr("Not checked"), listed(map(tr_message, verification["not_checked"]))))
    if verification.get("scope_note"):
        rows.append((tr("Selections"), tr_message(verification["scope_note"])))
    return rows


def surface_rows(export: Mapping[str, Any]) -> list[tuple[str, str]]:
    """How the surfaces of the exported STEP file follow the analyzed mesh."""
    faceted = export.get("faceted_parts") or []
    rows = [(tr("STEP surface of {part}", part=tr_name(name)), tr("Faceted")) for name in faceted]
    rows += [(tr("STEP surface of {part}", part=tr_name(name)),
              tr("Within {gap:.2g} mm of the mesh", gap=gap["max_mm"]))
             for name, gap in (export.get("surface_deviation") or {}).items() if name not in faceted]
    return rows
