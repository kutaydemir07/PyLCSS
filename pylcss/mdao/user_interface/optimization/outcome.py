# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a run ended, in a few words."""

from __future__ import annotations

from pylcss.mdao.optimization import OptimizationResult
from pylcss.translation import tr, tr_n

from .result_rows import value_with_unit
from .run_record import RunSnapshot

__all__ = ["outcome", "short_result"]


def outcome(result: OptimizationResult, stopped: bool) -> tuple[str, str]:
    """Text and tone: good, warning or bad."""
    checked = result.real_check is not None
    if not result.objectives:
        return tr("No design could be evaluated"), "bad"
    if stopped:
        text, tone = tr("Stopped"), "warning"
    elif result.budget_completed:
        text, tone = tr("Completed"), "good"
    elif result.converged:
        text = tr("Confirmed by the original functions") if checked else tr("Converged")
        tone = "good"
    elif checked:
        text, tone = tr("Not confirmed by the original functions"), "warning"
    else:
        text, tone = tr("Not converged"), "warning"
    if result.max_violation > result.feasibility_tolerance:
        text = tr("Stopped, constraints not met") if stopped else tr("Constraints not met")
        return text, "bad"
    return text, tone


def short_result(run: RunSnapshot, result: OptimizationResult) -> str:
    """The answer in the few words that fit into the step list."""
    if result.pareto_front:
        return tr_n(
            "{count} Pareto-optimal design",
            "{count} Pareto-optimal designs",
            len(result.pareto_front),
        )
    if len(run.objectives) == 1:
        item = run.objectives[0]
        value = value_with_unit(item, result.objectives[item["name"]])
        return tr("{value_with_unit} at best", value_with_unit=value)
    return tr("Best design found")
