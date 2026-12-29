# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The PDF report of an optimization run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.mdao.optimization import OptimizationResult
from pylcss.mdao.user_interface.report_text import (
    labelled_name,
    limit_number,
    printed_name,
    printed_unit,
    with_unit,
)
from pylcss.translation import tr, tr_c, tr_message
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report import (
    Card,
    Facts,
    Figure,
    Html,
    Report,
    Section,
    Table,
    printed_number,
    typeset,
)
from pylcss.user_interface.report.charts import Chart, Curve, draw_charts

from .result_rows import (
    ResultRow,
    change_from,
    design_rows,
    front_columns,
    front_values,
    goal_of,
    run_rows,
    short_value,
    titled,
)
from .run_record import RunHistory, RunSnapshot, limits_of, name_of, size_of_limits
from .setting_fields import (
    MAIN_FIELDS,
    MORE_FIELDS,
    fields_for,
    method_name,
    setting_text,
)

__all__ = ["optimization_report"]

_CURVES = 6  # in one chart; more could not be told apart
_CONSTRAINT_CHARTS = 6
_LISTED_DESIGNS = 20
_COLUMNS = 7  # of the table of designs that fit the width of a page
_EVALUATIONS = tr("Evaluations")


def optimization_report(
    name: str,
    run: RunSnapshot,
    result: OptimizationResult,
    status: tuple[str, str],
    history: RunHistory,
    parameters: Sequence[Mapping[str, Any]] = (),
) -> Report:
    """The best design, the way to it and the settings of the run."""
    front = result.pareto_front or []
    limited = _limited(run, result)
    many = len(limited) > _CONSTRAINT_CHARTS
    sections = [
        Section(tr("Pareto front"), _front_charts(run, result, front)),
        Section(tr("Chosen design") if front else tr("Best design"), _design_tables(run, result)),
        Section(tr("Progress"), [] if run.pareto else draw_charts(_progress_charts(run, history))),
        Section(
            tr("Constraints closest to their limits") if many else tr("Constraints during the run"),
            []
            if run.pareto
            else draw_charts(_constraint_charts(limited[:_CONSTRAINT_CHARTS], history)),
        ),
        Section(tr("Pareto-optimal designs"), _front_tables(run, result, front)),
        Section(tr("Computation"), _run_tables(run, result, parameters)),
    ]
    return Report(
        tr("Optimization"),
        name,
        facts=[
            (tr("Status"), status[0]),
            (tr("Solver"), method_name(run.method)),
            (_EVALUATIONS, f"{result.evaluations:,}"),
        ],
        cards=_cards(run, result, limited),
        warnings=_warnings(run, result, status),
        sections=[section for section in sections if section.blocks],
    )


def _warnings(
    run: RunSnapshot, result: OptimizationResult, status: tuple[str, str]
) -> list[str]:
    texts = []
    if status[1] != "good" and result.message:
        texts.append(typeset(tr_message(result.message)))
    items = {item["name"]: item for item in run.constraints}
    for name, amount in result.violations.items():
        texts.append(
            tr("The limit of {name} is violated by {amount}.",
               name=name_of(items[name]), amount=with_unit(items[name], amount, digits=4))
        )
    if result.failed_evaluations:
        texts.append(
            tr("{failed:,} of {evaluations:,} evaluations failed.",
               failed=result.failed_evaluations, evaluations=result.evaluations)
        )
    return texts


def _limited(run: RunSnapshot, result: OptimizationResult) -> list[dict[str, Any]]:
    """Outputs with a limit, those that are violated or closest to it first."""
    if not result.objectives:
        return []

    def room(item: Mapping[str, Any]) -> float:
        value, (lower, upper) = result.constraints[item["name"]], limits_of(item)
        sizes = size_of_limits(item, result.limit_sizes)
        return min((value - lower) / sizes[0], (upper - value) / sizes[1])

    return sorted(run.limited, key=room)


# -- main results ---------------------------------------------------------------

def _cards(
    run: RunSnapshot, result: OptimizationResult, limited: Sequence[Mapping[str, Any]]
) -> list[Card]:
    if not result.objectives:
        return []
    front = result.pareto_front or []
    cards = [Card(tr("Pareto-optimal designs"), f"{len(front):,}")] if front else []
    start = (result.start or {}).get("objectives", {})
    for item in run.objectives[: 3 - len(cards)]:
        name = item["name"]
        if front:
            found = [design["objectives"][name] for design in front]
            note = tr("{lowest} to {highest} on the front",
                      lowest=printed_number(min(found)), highest=printed_number(max(found)))
        else:
            change = change_from(start.get(name), result.objectives[name])
            note = listed(filter(None, (goal_of(item), change)))
        cards.append(Card(printed_name(item), with_unit(item, result.objectives[name]), note))
    if limited:
        broken = len(result.violations)
        cards.append(
            Card(
                tr("Constraints"),
                tr("{count} violated", count=broken) if broken else tr("All met"),
                tr("{count} in total", count=len(limited)),
            )
        )
    return cards


def _design_tables(run: RunSnapshot, result: OptimizationResult) -> list[Table]:
    if not result.objectives:
        return []
    start = None if run.pareto else result.start
    rows = design_rows(run, vars(result), result.limit_sizes, start, result.objective_scales)
    headers = [tr("Quantity"), tr("Start"), tr("Result"), tr("Unit"), tr("Limits"), tr("Remark")]
    shown = [column for column in range(len(headers)) if column != 1 or start]
    tables = []
    for row in rows:
        if row.header:
            tables.append(Table(row.quantity, [headers[column] for column in shown], []))
        else:
            cells = _cells(row)
            tables[-1].rows.append([cells[column] for column in shown])
    return tables


def _cells(row: ResultRow) -> list[str]:
    start, value = (
        cell if isinstance(cell, str) else limit_number(cell) for cell in (row.start, row.value)
    )
    texts = (start, value, row.unit, row.limits, row.note)
    return [labelled_name({"name": row.quantity, "label": row.label}), *(typeset(text) or "\u2014" for text in texts)]


# -- charts ---------------------------------------------------------------------

def _progress_charts(run: RunSnapshot, history: RunHistory) -> list[Chart]:
    if len(history) < 2:
        return []
    x = history.evaluations
    charts = [
        Chart(printed_name(item), _EVALUATIONS, titled(item),
              [Curve(name_of(item), x, history.objectives[item["name"]], index)], whole_x=True)
        for index, item in enumerate(run.objectives)
    ]
    if run.weighted:
        charts.append(
            Chart(tr("Weighted sum of objectives"), _EVALUATIONS, tr("Weighted sum"),
                  [Curve(tr("Weighted sum"), x, history.sum)], whole_x=True)
        )
    return charts + _variable_charts(run.variables, history)


def _variable_charts(
    variables: Sequence[Mapping[str, Any]], history: RunHistory
) -> list[Chart]:
    """Every variable as its place in its range, so that all share one axis."""
    inputs = np.asarray(history.inputs, dtype=float)
    curves = []
    for index, item in enumerate(variables):
        lower, upper = limits_of(item)
        if upper > lower:
            curves.append((item, 100.0 * (inputs[:, index] - lower) / (upper - lower)))
    parts = -(-len(curves) // _CURVES)
    charts = []
    for part in range(parts):  # evenly, so that no variable is left alone
        shown = curves[part * len(curves) // parts : (part + 1) * len(curves) // parts]
        charts.append(
            Chart(
                tr("Design variables") if len(shown) > 1 else printed_name(shown[0][0]),
                _EVALUATIONS,
                tr("Position in the range (%)"),
                [
                    Curve(name_of(item), history.evaluations, places, color)
                    for color, (item, places) in enumerate(shown)
                ],
                y_range=(-3.0, 103.0),
                whole_x=True,
            )
        )
    return charts


def _constraint_charts(
    limited: Sequence[Mapping[str, Any]], history: RunHistory
) -> list[Chart]:
    charts = []
    for item in limited if len(history) > 1 else ():
        unit = printed_unit(item, "")
        sides = zip((tr("Lower limit"), tr("Upper limit")), limits_of(item))
        charts.append(
            Chart(
                printed_name(item),
                _EVALUATIONS,
                titled(item),
                [Curve(name_of(item), history.evaluations, history.limited_outputs[item["name"]])],
                levels=[
                    (listed((side, f"{short_value(limit)} {unit}".rstrip())), limit)
                    for side, limit in sides
                    if np.isfinite(limit)
                ],
                whole_x=True,
            )
        )
    return charts


def _front_charts(
    run: RunSnapshot, result: OptimizationResult, front: Sequence[Mapping[str, Any]]
) -> list[Figure]:
    """Every further objective over the first one."""
    if not front:
        return []
    values = front_values(run, front)
    first = run.objectives[0]
    charts = []
    for index, item in enumerate(run.objectives[1:4], start=1):
        title = tr("{first} and {second}", first=printed_name(first), second=printed_name(item))
        chosen = [result.objectives[one["name"]] for one in (first, item)]
        curves = [
            Curve(tr("Pareto-optimal design"), values[:, 0], values[:, index], style="points"),
            Curve(tr("Chosen design"), chosen[:1], chosen[1:], 3, "star"),
        ]
        charts.append(Chart(Html(title), titled(first), titled(item), curves))
    return draw_charts(charts)


# -- designs of the front and the run -------------------------------------------

def _front_tables(
    run: RunSnapshot, result: OptimizationResult, front: Sequence[Mapping[str, Any]]
) -> list[Table]:
    """The designs with their numbers on the page; a long front is thinned out evenly."""
    if not front:
        return []
    titles = [titled(item) for _place, item in front_columns(run)]
    values = front_values(run, front)
    rows = np.linspace(0, len(front) - 1, min(len(front), _LISTED_DESIGNS)).round().astype(int)
    notes = [
        tr("Design {number} is the chosen one.", number=number)
        for number, design in enumerate(front, start=1)
        if np.array_equal(design["x"], result.x)
    ][:1]
    if len(rows) < len(front):
        notes.append(tr("{shown} of {all} designs are listed.", shown=len(rows), all=len(front)))
    tables = []
    for start in range(0, len(titles), _COLUMNS):
        part = slice(start, start + _COLUMNS)
        tables.append(
            Table(
                tr("More values of the same designs") if start else "",
                [tr("Design"), *titles[part]],
                [
                    [str(row + 1), *(printed_number(value, digits=5) for value in values[row, part])]
                    for row in rows
                ],
                note=" ".join(notes) if start + _COLUMNS >= len(titles) else "",
            )
        )
    return tables


def _run_tables(
    run: RunSnapshot, result: OptimizationResult, parameters: Sequence[Mapping[str, Any]]
) -> list[Facts | Table]:
    settings = [
        (field.label, typeset(setting_text(field, run.settings)))
        for field in fields_for(run.method, (*MAIN_FIELDS, *MORE_FIELDS))
        if field.key in run.settings
    ]
    fixed = [
        (
            printed_name(item),
            with_unit(item, item["value"], digits=6)
            if isinstance(item["value"], (int, float))
            else str(item["value"]),
        )
        for item in parameters
    ]
    blocks = [
        Table(
            tr_c("results", "Run"),
            [tr("Quantity"), tr("Value"), tr("Remark")],
            [
                [row.quantity, typeset(str(row.value)), typeset(row.note) or "\u2014"]
                for row in run_rows(run, result)
            ],
            note=typeset(tr_message(result.message)),
        ),
        Facts(tr("Settings"), settings),
        Facts(tr("Fixed parameters"), fixed),
    ]
    return [block for block in blocks if block.rows]
