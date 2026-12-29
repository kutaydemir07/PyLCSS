# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The optimized design in short: objective, outcome, main values and the course of the run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.page_base import show_rows, value_rows
from pylcss.translation import tr
from pylcss.user_interface.common.ui_kit import OutcomeLabel, field_hint

from .convergence_chart import ConvergenceChart
from .results import design_rows, objective, run_outcome


class DesignOverview(QtWidgets.QWidget):
    """Shows a finished run, or the last iteration of one that still runs."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.name = field_hint("")
        self.value = QtWidgets.QLabel()
        self.value.setObjectName("ResultHighlightValue")
        self.value.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.outcome = OutcomeLabel()
        self.facts = field_hint("")
        self.design = SectionPanel(tr("Optimized design"))
        self.rows = value_rows(self.design)
        self.course = SectionPanel(tr("Convergence"))
        self.chart = ConvergenceChart(compact=True)
        self.course.body_layout.addWidget(self.chart)
        for widget in (self.name, self.value, self.outcome, self.facts, self.design, self.course):
            layout.addWidget(widget)

    def show_run(self, run: Mapping[str, Any]) -> None:
        """The state of a run that is not finished."""
        self._show_objective(run)
        self.outcome.set_outcome(tr("Running"))
        self.facts.setText(tr("Iteration {step} of {total}", step=run["iterations"], total=run["max_iterations"]))
        self.design.hide()

    def show_result(self, result: Mapping[str, Any], elapsed_s: float) -> None:
        self._show_objective(result)
        self.outcome.set_outcome(*run_outcome(result))
        self.facts.setText(tr("{count} iterations in {elapsed_s:.1f} s", count=int(result.get("iterations") or 0),
                              elapsed_s=elapsed_s))
        show_rows(self.rows, design_rows(result))

    def _show_objective(self, run: Mapping[str, Any]) -> None:
        name, value = objective(run)
        self.name.setText(name)
        self.value.setText(value)
        self.chart.show_run(run)
        self.course.setVisible(not self.chart.isHidden())


__all__ = ["DesignOverview"]
