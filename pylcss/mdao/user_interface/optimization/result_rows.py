# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The lines of the result table: values, limits, and how much room is left."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.mdao.optimization import OptimizationResult
from pylcss.translation import percentage, tr
from pylcss.user_interface.common.language import listed

from .run_record import RunSnapshot, label_of, limits_of, name_of, size_of_limits
from .setting_fields import method_name

__all__ = [
    "ResultRow",
    "allowed_text",
    "change_from",
    "design_rows",
    "front_columns",
    "front_values",
    "goal_of",
    "limits_text",
    "run_rows",
    "short_value",
    "titled",
    "value_with_unit",
]

# A design closer to a limit than this fraction of the limit's size is "at" it.
_AT_LIMIT = 1e-4
_ROUNDING = 1e-12  # what is left of a zero, relative to the limit's size


@dataclass(frozen=True)
class ResultRow:
    """One line. ``header`` opens a section. ``place`` is where the value lies between its
    bounds, from 0 to 1."""

    quantity: str
    value: float | str = ""
    start: float | str = ""
    unit: str = ""
    limits: str = ""
    note: str = ""
    header: bool = False
    violated: bool = False
    place: float | None = None
    label: str = ""


def short_value(value: float) -> str:
    """Five digits; large numbers in full, because 1e+06 is hard to read."""
    if 1e5 <= abs(value) < 1e9:
        return f"{value:,.0f}"
    return f"{value:.5g}"


def _unit(item: Mapping[str, Any]) -> str:
    unit = str(item.get("unit") or "")
    return "" if unit == "-" else unit


def titled(item: Mapping[str, Any]) -> str:
    """Name of a variable or output, followed by its unit."""
    unit = _unit(item)
    return f"{name_of(item)} ({unit})" if unit else name_of(item)


def value_with_unit(item: Mapping[str, Any], value: float) -> str:
    return f"{short_value(value)} {_unit(item)}".rstrip()


def limits_text(lower: float, upper: float) -> str:
    if lower == upper:
        return f"= {short_value(lower)}"
    if np.isfinite(lower) and np.isfinite(upper):
        return f"{short_value(lower)} \u2026 {short_value(upper)}"
    if np.isfinite(lower):
        return f"\u2265 {short_value(lower)}"
    if np.isfinite(upper):
        return f"\u2264 {short_value(upper)}"
    return ""


def allowed_text(item: Mapping[str, Any]) -> str:
    """The range of a design variable, and its step if it has one."""
    values, step = limits_text(*limits_of(item)), item.get("step")
    return tr("{values}, step {step}", values=values, step=short_value(step)) if step else values


def design_rows(
    run: RunSnapshot,
    design: Mapping[str, Any],
    limit_sizes: Mapping[str, tuple[float, float]],
    start: Mapping[str, Any] | None = None,
    scales: Mapping[str, float] | None = None,
) -> list[ResultRow]:
    """Objectives, design variables, constraints and other outputs of one design.

    ``design`` and ``start`` hold the fields that ``OptimizationResult`` has for a design.
    ``scales`` are those of the weighted sum.
    """
    begun = start or {"x": [""] * len(run.variables), "objectives": {}, "constraints": {}}
    rows = [ResultRow(tr("Objectives"), header=True)]
    for item in run.objectives:
        name = item["name"]
        value, first = design["objectives"][name], begun["objectives"].get(name, "")
        note = listed(filter(None, (goal_of(item), change_from(first, value))))
        rows.append(ResultRow(name_of(item), value, first, _unit(item), note=note, label=label_of(item)))
    if run.weighted:
        rows.append(
            ResultRow(
                tr("Weighted sum of objectives"),
                design["cost"],
                begun.get("cost", ""),
                note=_sum_formula(run, scales) if scales else "",
            )
        )

    rows.append(ResultRow(tr("Design variables"), header=True))
    rows += [
        _variable_row(item, float(value), first)
        for item, value, first in zip(run.variables, design["x"], begun["x"])
    ]

    limited, other = [], []
    for item in run.constraints:
        name, unit = item["name"], _unit(item)
        value, first = design["constraints"][name], begun["constraints"].get(name, "")
        limits = limits_of(item)
        if not np.isfinite(limits).any():
            other.append(ResultRow(name_of(item), value, first, unit, label=label_of(item)))
            continue
        violation, sizes = design["violations"].get(name, 0.0), size_of_limits(item, limit_sizes)
        value = 0.0 if abs(value) < _ROUNDING * min(sizes) else value
        note = _room(value, limits, violation, sizes, unit)
        limited.append(
            ResultRow(
                name_of(item), value, first, unit, limits_text(*limits), note,
                violated=bool(violation), label=label_of(item),
            )
        )
    for title, lines in ((tr("Constraints"), limited), (tr("Other quantities of interest"), other)):
        if lines:
            rows += [ResultRow(title, header=True), *lines]
    return rows


def goal_of(item: Mapping[str, Any]) -> str:
    return tr("Minimize") if item.get("minimize", True) else tr("Maximize")


def change_from(first: float | str | None, value: float) -> str:
    """How much an objective changed; empty if that cannot be said in percent."""
    if not first or first == value:
        return ""
    return tr("{change:+.3g}% from the start", change=100.0 * (value - first) / abs(first))


def _sum_formula(run: RunSnapshot, scales: Mapping[str, float]) -> str:
    """The terms as the solver adds them up, for example 2 \u00d7 mass / 12.5 \u2212 range / 300."""
    text = ""
    for item in run.objectives:
        weight = float(item.get("weight", 1.0))
        if not weight:
            continue
        minus = not item.get("minimize", True)
        text += (" \u2212 " if minus else " + ") if text else ("\u2212" if minus else "")
        text += "" if weight == 1.0 else f"{short_value(weight)} \u00d7 "
        text += f"{name_of(item)} / {short_value(scales[item['name']])}"
    return text


def _variable_row(item: Mapping[str, Any], value: float, first: float | str) -> ResultRow:
    lower, upper = limits_of(item)
    note, place = "", None
    if lower == upper:
        note = tr("Fixed")
    else:
        place = (value - lower) / (upper - lower)
        for text, bound in ((tr("At the lower bound"), lower), (tr("At the upper bound"), upper)):
            size = min(abs(bound) or np.inf, upper - lower)
            if abs(value - bound) <= _AT_LIMIT * size:
                note = text
    return ResultRow(
        name_of(item), value, first, _unit(item), allowed_text(item), note, place=place, label=label_of(item)
    )


def _room(
    value: float,
    limits: tuple[float, float],
    violation: float,
    sizes: tuple[float, float],
    unit: str,
) -> str:
    """How far an output is from its closer limit."""
    lower, upper = limits
    if violation:
        amount = f"{violation:.4g} {unit}".rstrip()
        if value < lower:
            return tr("{amount} below the limit", amount=amount)
        if value > upper:
            return tr("{amount} above the limit", amount=amount)
        return tr("{amount} inside the safety margin", amount=amount)
    if lower == upper:
        return tr("On target")
    below = (upper - value) / sizes[1] if np.isfinite(upper) else np.inf
    above = (value - lower) / sizes[0] if np.isfinite(lower) else np.inf
    if min(below, above) <= _AT_LIMIT:
        return tr("At the limit")
    limit, distance = (upper, upper - value) if below <= above else (lower, value - lower)
    if limit:
        share = 100 * distance / abs(limit)
        if below <= above:
            return tr("{share:.3g}% below the limit", share=share)
        return tr("{share:.3g}% above the limit", share=share)
    amount = f"{distance:.4g} {unit}".rstrip()
    if below <= above:
        return tr("{amount} below the limit", amount=amount)
    return tr("{amount} above the limit", amount=amount)


def front_columns(run: RunSnapshot) -> list[tuple[str, dict[str, Any]]]:
    """What a table of designs shows: the field of a design that holds the value, and the
    item. The objectives come first."""
    objectives = {item["name"] for item in run.objectives}
    return [
        *(("objectives", item) for item in run.objectives),
        *(("x", item) for item in run.variables),
        *(("constraints", item) for item in run.constraints if item["name"] not in objectives),
    ]


def front_values(run: RunSnapshot, front: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """One design per row, with the values of ``front_columns``."""
    places = {item["name"]: index for index, item in enumerate(run.variables)}
    keys = [
        (field, places[item["name"]] if field == "x" else item["name"])
        for field, item in front_columns(run)
    ]
    return np.array([[design[field][key] for field, key in keys] for design in front], dtype=float)


def run_rows(run: RunSnapshot, result: OptimizationResult) -> list[ResultRow]:
    """How the result was found."""
    failed = result.failed_evaluations
    rows = [
        ResultRow(tr("Solver"), method_name(run.method)),
        ResultRow(
            tr("Evaluations"),
            f"{result.evaluations:,}",
            note=tr("{failed:,} failed", failed=failed) if failed else "",
        ),
    ]
    check = result.real_check
    if check is not None:
        failed = check["failed"]
        rows.append(
            ResultRow(
                tr("Runs of the original functions"),
                str(check["runs"]),
                note=tr("{failed:,} failed", failed=failed) if failed else "",
            )
        )
        if np.isfinite(check["last_error"]):
            rows.append(
                ResultRow(
                    tr("Surrogate error at the optimum"),
                    percentage(f"{100 * check['last_error']:.2g}%"),
                    note=tr("{check:.2g}% before the check", check=100 * check["first_error"]),
                )
            )
    return rows
