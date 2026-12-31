# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The charts of a CAE report: histories, responses, trials and convergence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import nodal_values, physical_increments
from pylcss.cae.user_interface.cad.crash_curves import CrashHistory
from pylcss.cae.user_interface.cad.fea_probe import ProbeReading
from pylcss.cae.user_interface.cad.optimization_run import OptimizationRun
from pylcss.cae.user_interface.cad.result_presentation import fea_result, format_number
from pylcss.cae.user_interface.flow.tables import flow_charts
from pylcss.cae.user_interface.topology.tables import iteration_charts
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report.charts import Bars, Chart, Curve

from .mesh_convergence_view import convergence_chart

_DIRECTIONS = "XYZ"
_MOST_CURVES = 8  # the common order of chart colors has eight places


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _limit(value: Any, unit: str) -> list[tuple[str, float]]:
    return [(tr("Limit, {value} {unit}", value=format_number(float(value)), unit=unit), float(value))] if _finite(value) and float(value) > 0 else []


def result_charts(payload: Mapping[str, Any], probe: ProbeReading | None = None) -> list[Chart]:
    """All charts that fit the result, the most important one first."""
    data = dict(payload)
    kind = str(data.get("type") or "").lower()
    if kind == "crash":
        return _crash_charts(data)
    if kind == "cfd":
        return flow_charts(data) + _probe_charts(probe)
    analysis = fea_result(data)
    charts = []
    if data.get("shape_opt"):
        charts += _trial_charts(_mapping(data["shape_opt"]))
    if kind == "modal":
        charts += _modal_charts(data)
    if kind == "topopt_voxel" and data.get("study_kind") != "lattice_infill":
        charts += iteration_charts(data)
    charts += _increment_charts(analysis)
    charts += _component_charts(analysis)
    charts += _convergence_charts(data, analysis)
    return charts + _probe_charts(probe)


def _probe_charts(probe: ProbeReading | None) -> list[Chart]:
    """The values along the line through the probed points."""
    if probe is None or not len(probe.places):
        return []
    corners = probe.distances[:: (len(probe.distances) - 1) // (len(probe.points) - 1)]
    return [Chart(tr("Probe"), tr("Distance (mm)"), probe.title, [
        Curve(tr("Along the line"), probe.distances, probe.line_values),
        Curve(tr("Points"), corners, probe.values, style="points")])]


# -- optimization ----------------------------------------------------------------

def _trial_charts(stored: Mapping[str, Any]) -> list[Chart]:
    run = OptimizationRun(stored)
    charts = []
    for response in run.responses:
        points = [(row["eval"], value, bool(row.get("feasible"))) for row in run.trials
                  if (value := response.of(row)) is not None]
        if len(points) < 2 or not (response.is_objective or response.limit):
            continue
        within = [point for point in points if point[2]]
        curves = []
        if response.is_objective and within:
            pick = np.maximum if response.key == "frequency_hz" else np.minimum
            best = pick.accumulate([value for _number, value, _within in within])
            curves.append(Curve(tr("Best so far"), [*(number for number, *_rest in within), points[-1][0]], [*best, best[-1]],
                                style="steps"))
        curves += _trial_points(tr("Limits met"), within, "points")
        curves += _trial_points(tr("Limits not met"), [point for point in points if not point[2]], "hollow")
        curves += _trial_points(tr("Selected"), [point for point in points if point[0] == stored.get("selected_evaluation")],
                                "star", 3)
        charts.append(Chart(tr("{name} of the trials", name=response.name), tr("Trial"), response.label, curves,
                            levels=_limit(response.limit, response.unit), whole_x=True))
    if 0 < len(run.variables) <= _MOST_CURVES and len(run.trials) >= 2:
        charts.append(Chart(
            tr("Design variables of the trials"), tr("Trial"), tr("Place between the bounds (%)"),
            [Curve(variable.name, [row["eval"] for row in run.trials],
                   [100.0 * (variable.of(row) - variable.low) / ((variable.high - variable.low) or 1.0) for row in run.trials],
                   variable.index, "marked")
             for variable in run.variables],
            y_range=(-5.0, 105.0), whole_x=True,
        ))
    return charts


def _trial_points(name: str, points: list[tuple[int, float, bool]], style: str, color: int = 0) -> list[Curve]:
    return [Curve(name, [point[0] for point in points], [point[1] for point in points], color, style)] if points else []


# -- crash -----------------------------------------------------------------------

def _crash_charts(data: dict[str, Any]) -> list[Chart]:
    charts = []
    for chart in CrashHistory(data).charts():
        if not chart.curves:
            continue
        # The quiet signal before the filter lies below the filtered one.
        curves = [Curve(curve.name, chart.x, curve.values, curve.color, "quiet" if curve.is_raw else "line")
                  for curve in sorted(chart.curves, key=lambda curve: not curve.is_raw)]
        facts = dict(chart.facts)
        levels = []
        if chart.level:
            name, value = chart.level
            levels.append((listed((name, f"{format_number(value)} {chart.unit}")), value))
        charts.append(Chart(
            chart.title, chart.x_label, chart.y_label, curves,
            levels=levels,
            caption=tr("Filter: {filter}", filter=facts[tr("Filter")]) if tr("Filter") in facts else "",
        ))
    return charts


# -- modal and responses -----------------------------------------------------------

def _modal_charts(data: Mapping[str, Any]) -> list[Chart]:
    modes = [mode for mode in data.get("modes") or [] if _finite(mode.get("frequency_hz"))]
    if len(modes) < 2 or not any(mode.get("effective_mass_pct") for mode in modes):
        return []
    shares = np.array([(list(mode.get("effective_mass_pct") or []) + [0.0] * 3)[:3] for mode in modes], dtype=float)
    numbers = [mode["mode"] for mode in modes]
    return [Chart(
        tr("Cumulative effective mass"), tr("Mode"), tr("Share of the mass (%)"),
        [Curve(tr("Direction {value}", value=_DIRECTIONS[index]), numbers, np.cumsum(shares[:, index]), index, "marked")
         for index in range(3)],
        levels=[(tr("Usual target, 90%"), 90.0)], y_range=(-3.0, 105.0), whole_x=True,
    )]


def _increment_charts(analysis: Mapping[str, Any]) -> list[Chart]:
    """The largest values over the frequency, the time or the load steps."""
    increments = list(analysis.get("increments") or [])
    increments = [increments[index] for index in physical_increments(increments)]
    if len(increments) < 3:
        return []
    harmonic = increments[0].get("kind") == "frequency"
    places = [float(snap.get("time") or 0.0) for snap in increments]
    timed = increments[0].get("kind") == "time" or increments[0].get("temperature") is not None
    x_label = tr("Frequency (Hz)") if harmonic else tr("Time (s)") if timed else tr("Step time")
    if timed and not harmonic and max(places) < 0.1:
        x_label, places = tr("Time (ms)"), [1000.0 * place for place in places]
    style = "marked" if len(increments) <= 40 else "line"
    charts = []
    for key, name, amplitude, unit in (
        ("displacement_mag", tr("Maximum displacement"), tr("Displacement amplitude"), "mm"),
        ("von_mises", tr("Maximum von Mises stress"), tr("Von Mises stress amplitude"), "MPa"),
        ("temperature", tr("Maximum temperature"), tr("Maximum temperature"), "°C"),
    ):
        fields = [nodal_values(snap, key) for snap in increments]
        found = [(place, float(np.nanmax(field))) for place, field in zip(places, fields)
                 if field is not None and np.size(field) and np.isfinite(field).any()]
        if len(found) < 3:
            continue
        title = amplitude if harmonic else name
        curves = [Curve(name, *zip(*found), style=style)]
        if key == "temperature":
            lowest = [float(np.nanmin(field)) for field in fields if field is not None and np.isfinite(field).any()]
            curves.append(Curve(tr("Minimum temperature"), [place for place, _value in found], lowest, 1, style))
            title = tr("Temperature")
        charts.append(Chart(title, x_label, f"{title} ({unit})", curves,
                            log_y=harmonic and min(value for _place, value in found) > 0.0,
                            caption=tr("Largest value of all nodes") if key != "temperature" else ""))
    return charts


# -- parts and meshes --------------------------------------------------------------

def _component_charts(analysis: Mapping[str, Any]) -> list[Chart]:
    parts = [part for part in analysis.get("components") or [] if _finite(_mapping(part).get("peak_stress_mpa"))]
    if len(parts) < 2:
        return []
    return [Chart(tr("Maximum stress of the parts"), tr("Von Mises stress (MPa)"), "", lying=True,
                  bars=[Bars(tr("Maximum stress"), [float(part["peak_stress_mpa"]) for part in parts])],
                  names=[tr_name(part.get("name") or "Part") for part in parts])]


def _convergence_charts(data: Mapping[str, Any], analysis: Mapping[str, Any]) -> list[Chart]:
    charts = []
    levels = [level for level in _mapping(analysis.get("convergence_study")).get("levels") or []
              if isinstance(level, Mapping) and level.get("solved")
              and _finite(level.get("n_elements")) and _finite(level.get("compliance"))]
    if len(levels) >= 2:
        charts.append(Chart(tr("Mesh convergence of the FEA"), tr("Number of elements"), tr("Compliance (N·mm)"), [
            Curve(tr("Compliance"), [level["n_elements"] for level in levels], [level["compliance"] for level in levels],
                  style="marked")]))
    if data.get("mesh_convergence"):
        charts.append(convergence_chart(data["mesh_convergence"]))
    return charts
