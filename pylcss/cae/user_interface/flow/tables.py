# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Tables and charts of a flow result. The window below the 3D view and the report show the same ones."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr, tr_c, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.report import Card, Facts, Table, typeset
from pylcss.user_interface.report.charts import Chart, Curve

from . import layouts
from .texts import (
    check_rows, main_rows, mesh_rows, model_rows, opening_rows, quantity_name, wall_rows,
)

__all__ = ["RESIDUAL_NAMES", "flow_blocks", "flow_cards", "flow_charts", "flow_run_blocks", "flow_setup_blocks",
           "monitor_charts", "residual_chart"]

_MOST_CARDS = 4
# The first word of the keys, the title of the chart and its axis.
_GROUPS = (
    ("coefficient", tr("Force coefficients"), ""),
    ("force", tr("Forces"), tr("Force (N)")),
    ("torque", tr("Torque"), tr("Torque (N·m)")),
    ("loss", tr("Total pressure loss"), tr("Pressure (Pa)")),
    ("flow", tr("Mass flow"), tr("Mass flow (kg/s)")),
    ("pressure", tr("Mean pressure"), tr("Pressure (Pa)")),
    ("heat", tr("Heat"), tr("Heat into the fluid (W)")),
    ("temperature", tr("Mean temperature"), tr("Temperature (°C)")),
    ("wall", tr("Mean wall temperature"), tr("Temperature (°C)")),
)
RESIDUAL_NAMES = {"p_rgh": "p", "omega": "ω", "epsilon": "ε", "nuTilda": "ν̃"}
_DRAWN_POINTS = 2000


# -- numbers -------------------------------------------------------------------------------
def flow_cards(payload: Mapping[str, Any]) -> list[Card]:
    """The numbers that people run this study for."""
    return [Card(name, typeset(value)) for name, value in main_rows(payload, _MOST_CARDS)]


def flow_blocks(payload: Mapping[str, Any]) -> list[Facts | Table]:
    blocks: list[Facts | Table] = [Facts(tr("Main results"), main_rows(payload, None))]
    if rows := opening_rows(payload):
        blocks.append(_without_empty_columns(Table(
            tr("Openings"), [tr("Name"), tr("Mass flow (kg/s)"), tr("Mean pressure (Pa)"),
                             tr("Mean temperature (°C)")], rows,
            note=tr("A positive mass flow enters the region, a negative one leaves it."))))
    if rows := wall_rows(payload):
        blocks.append(_without_empty_columns(Table(
            tr("Walls"), [tr("Name"), tr("Area"), tr("Mean y+"), tr("Maximum y+")], rows)))
    return [block for block in blocks if block.rows]


def flow_run_blocks(payload: Mapping[str, Any]) -> list[Facts | Table]:
    """How the result came about and how far it can be trusted."""
    times = [(tr("Meshing time"), f"{payload['mesh_seconds']:.0f} s"), (tr("Solution time"), f"{payload['solve_seconds']:.0f} s")]
    blocks = [Table(tr("Checks"), [tr_c("heading", "Check"), tr("Value"), tr("Limit"), tr("Result")], check_rows(payload)),
              Facts(tr("Calculation"), [*model_rows(payload), *times]), Facts(tr("Mesh"), mesh_rows(payload))]
    return [block for block in blocks if block.rows]


def _without_empty_columns(table: Table) -> Table:
    kept = [index for index in range(len(table.headers)) if any(row[index] for row in table.rows)]
    return Table(table.title, [table.headers[index] for index in kept],
                 [[row[index] or "—" for index in kept] for row in table.rows], table.note)


# -- charts --------------------------------------------------------------------------------
def flow_charts(payload: Mapping[str, Any]) -> list[Chart]:
    return [*monitor_charts(payload["quantities"], steady=payload["steady"]),
            *residual_chart(payload["residuals"], steady=payload["steady"], limit=payload.get("residual_tolerance"))]


def _group(key: str) -> str:
    """The chart that a quantity belongs to."""
    first = key.split(":")[0]
    if first.endswith("coefficient"):
        return "coefficient"
    return "force" if first in {"drag", "lift", "side"} else first


def _x_label(steady: bool) -> str:
    return tr("Iteration") if steady else tr("Time (s)")


def _thinned(rows: np.ndarray) -> np.ndarray:
    return rows[np.unique(np.linspace(0, len(rows) - 1, min(len(rows), _DRAWN_POINTS)).astype(int))]


def monitor_charts(quantities: Sequence[Mapping[str, Any]], *, steady: bool) -> list[Chart]:
    """The monitored values over the iterations or the time, one chart for each kind."""
    charts = []
    for kind, title, axis in _GROUPS:
        members = [item for item in quantities if _group(item["key"]) == kind and len(item["values"]) > 1]
        if not members:
            continue
        curves = []
        for color, item in enumerate(members):
            rows = _thinned(np.asarray(item["values"], dtype=float))
            named = tr_name(item["subject"]) if item.get("subject") and kind != "coefficient" else quantity_name(item)
            curves.append(Curve(named, rows[:, 0], rows[:, 1], color))
        charts.append(Chart(title, _x_label(steady), axis, curves, y_range=_settled_range(members) if steady else None))
    return charts


def _settled_range(members: Sequence[Mapping[str, Any]]) -> tuple[float, float] | None:
    """The range without the first iterations, whose wild values would press the rest into a line."""
    whole = np.concatenate([np.asarray(item["values"])[:, 1] for item in members])
    later = np.concatenate([np.asarray(item["values"])[len(item["values"]) // 5:, 1] for item in members])
    low, high = float(later.min()), float(later.max())
    if high - low > 0.4 * float(np.ptp(whole)) or len(later) < 20:
        return None
    room = 0.15 * (high - low) or 0.05 * abs(high) or 1.0
    return low - room, high + room


def residual_chart(residuals: Mapping[str, Any], *, steady: bool, limit: float | None = None) -> list[Chart]:
    curves = []
    for color, (name, rows) in enumerate(residuals.items()):
        rows = np.asarray(rows, dtype=float)
        rows = rows[rows[:, 1] > 0.0] if len(rows) else rows
        if len(rows) > 1:
            rows = _thinned(rows)
            curves.append(Curve(RESIDUAL_NAMES.get(name, name), rows[:, 0], rows[:, 1], color))
    if not curves:
        return []
    levels = [(tr("Limit"), float(limit))] if steady and limit else []
    return [Chart(tr("Residuals"), _x_label(steady), tr("Residual"), curves, levels=levels, log_y=True)]


# -- setup ---------------------------------------------------------------------------------
def flow_setup_blocks(study: Any) -> list[Facts | Table]:
    """Every setting that applies, named as on the pages."""
    from pylcss.cae.user_interface.study.report_setup import geometry_text, selection_text, setting_rows

    solver: SettingsBlock = study.solver
    blocks: list[Facts | Table] = []
    if study.parts:
        part = study.part()
        blocks.append(Facts(tr("Geometry"), [(tr_name(part.name), geometry_text(study, part.geometry))]))
    blocks += [Facts(tr("Flow region"), setting_rows(solver, layouts.region_layout(study))),
               Facts(tr("Fluid"), setting_rows(solver, layouts.fluid_layout()))]
    layout = layouts.boundary_layout(study)
    rows = []
    for item in study.boundaries:
        if item.is_enabled():
            values = setting_rows(item, layout, skip=("boundary_type",))
            rows.append([tr_name(item.name()), shown_value(item.type_name()),
                         "\n".join(tr("{label}: {value}", label=label, value=value) for label, value in values),
                         selection_text(item.selection)])
    blocks.append(Table(tr("Boundary conditions"), [tr("Name"), tr("Type"), tr("Values"), tr("Applies to")], rows))
    blocks += [Facts(tr("Mesh settings"), setting_rows(solver, layouts.mesh_layout())),
               Facts(tr("Analysis settings"), setting_rows(solver, layouts.solver_layout()))]
    return [block for block in blocks if block.rows]
