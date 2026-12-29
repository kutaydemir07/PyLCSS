# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The optimization problem in words."""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtWidgets

from pylcss.mdao.problem import DesignProblem
from pylcss.translation import tr, tr_c
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.language import in_reading_direction
from pylcss.user_interface.common.theme_manager import COLORS

from .result_rows import short_value, value_with_unit
from .run_record import limits_of, name_of

__all__ = ["ProblemView"]


_SECTION_GAP = 16  # pixels


class ProblemView(QtWidgets.QTextBrowser):
    """Objectives, design variables, constraints and parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.document().setDocumentMargin(18)
        self._sections: list[tuple[str, list[str]]] = []
        self._empty = EmptyStateOverlay(
            self.viewport(),
            tr("The model has not been started yet."),
            lambda: not self._sections,
        )

    def show_problem(
        self,
        problem: DesignProblem | None,
        objectives: Sequence[Mapping[str, Any]] = (),
        constraints: Sequence[Mapping[str, Any]] = (),
        *,
        weighted: bool = False,
    ) -> None:
        self._sections = [] if problem is None else [
            *_objective_sections(objectives, weighted),
            (tr("Design variables"), [_variable_line(item) for item in problem.design_variables]),
            (tr("Constraints"), [
                _limit_line(item) for item in constraints if np.isfinite(limits_of(item)).any()
            ]),
            (tr("Parameters"), [
                f"{_name(item)} = {html.escape(value_with_unit(item, item['value']))}"
                for item in problem.parameters
            ]),
        ]
        self._write()
        self._empty.refresh()

    def show_theme(self) -> None:
        self._write()

    def _write(self) -> None:
        colors = COLORS
        rows = ""
        for title, lines in self._sections:
            for index, line in enumerate(lines):
                above = 3 if index or not rows else _SECTION_GAP
                rows += (
                    f"<tr><td style='color:{colors['text_soft']}; padding:{above}px 22px 3px 0;'>"
                    f"{'' if index else title}</td>"
                    f"<td style='padding:{above}px 0 3px 0;'>{line}</td></tr>"
                )
        self.setHtml(in_reading_direction(
            f"<div style='color:{colors['text_main']}; font-size:11pt;'>"
            f"<table cellspacing='0' cellpadding='0'>{rows}</table></div>"
        ))


def _objective_sections(
    objectives: Sequence[Mapping[str, Any]], weighted: bool
) -> list[tuple[str, list[str]]]:
    if not objectives:
        return [(tr("Objective"), [tr_c("objective", "None")])]
    sections = []
    for goal, title in (("minimize", tr("Minimize")), ("maximize", tr("Maximize"))):
        lines = [
            f"<b>{_name(item)}</b>"
            + (tr(", weight {weight}", weight=short_value(item.get("weight", 1.0))) if weighted else "")
            for item in objectives
            if item.get(goal)
        ]
        sections.append((title, lines))
    return sections


def _name(item: Mapping[str, Any]) -> str:
    return html.escape(name_of(item))


def _range_line(item: Mapping[str, Any]) -> str:
    lower, upper = limits_of(item)
    text = value_with_unit(item, upper)
    if lower == upper:
        return f"{_name(item)} = {html.escape(text)}"
    return f"{short_value(lower)} \u2264 {_name(item)} \u2264 {html.escape(text)}"


def _variable_line(item: Mapping[str, Any]) -> str:
    text, step = _range_line(item), item.get("step")
    return tr("{values}, step {step}", values=text, step=short_value(step)) if step else text


def _limit_line(item: Mapping[str, Any]) -> str:
    lower, upper = limits_of(item)
    if np.isfinite(lower) and np.isfinite(upper):
        return _range_line(item)
    if np.isfinite(lower):
        return f"{_name(item)} \u2265 {html.escape(value_with_unit(item, lower))}"
    return f"{_name(item)} \u2264 {html.escape(value_with_unit(item, upper))}"
