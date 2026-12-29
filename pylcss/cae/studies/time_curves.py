# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How loads and prescribed values change over time: a curve of a factor, or the phase of a vibration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from .settings import StudyError
from .solvers import THERMAL_ANALYSES

if TYPE_CHECKING:
    from .model import Study

# Supports with a value that can change.
_MOVING_SUPPORTS = frozenset({"Displacement", "Fixed Temperature"})
_PHASED_LOADS = frozenset({"Force", "Bearing Load", "Moment", "Shell Edge Load"})


def curve_points(raw: Any) -> list[list[float]]:
    """The ``[time, factor]`` points of a curve, checked. No points: no curve."""
    points = []
    for row in raw or []:
        try:
            time, factor = float(row[0]), float(row[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise StudyError("Every point of the time curve needs a time and a factor.") from exc
        if not (math.isfinite(time) and math.isfinite(factor)):
            raise StudyError("Every time and factor of the time curve must be a finite number.")
        points.append([time, factor])
    if len(points) == 1:
        raise StudyError("The time curve needs at least two points.")
    if points and points[0][0] < 0.0:
        raise StudyError("The time curve must not start before 0 s.")
    if any(after[0] <= before[0] for before, after in zip(points, points[1:])):
        raise StudyError("The times of the time curve must increase from point to point.")
    return points


def can_follow_time(study: Study, condition: Any) -> bool:
    """Whether a load or support of the study may have a time curve."""
    if study.kind != "fea" or not study.solves_in_increments():
        return False
    if condition.KIND == "support":
        # CalculiX moves no single support in a modal dynamic step.
        return (condition.type_name() in _MOVING_SUPPORTS
                and study.solver.get_property("analysis_type") != "Modal Dynamic")
    return condition.type_name() != "Bolt Pre-Tension"


def can_have_phase(study: Study, load: Any) -> bool:
    return (study.kind == "fea" and load.type_name() in _PHASED_LOADS
            and study.solver.get_property("analysis_type") == "Steady-State Dynamics")


def starts_at_once(study: Study) -> bool:
    """Whether a value without a curve acts from the start of a step, instead of growing over it."""
    analysis = study.solver.get_property("analysis_type")
    return analysis in {"Dynamic", "Modal Dynamic"} or (
        analysis in THERMAL_ANALYSES and not study.solver.get_property("steady_state"))


def add_time_behavior(study: Study, condition: Any, record: dict[str, Any]) -> dict[str, Any]:
    """The payload of a load or support with its curve or phase, if the analysis uses them."""
    if condition.KIND == "load" and can_have_phase(study, condition):
        return {**record, "phase_deg": float(condition.get_property("phase_deg") or 0.0)}
    if can_follow_time(study, condition):
        return {**record, "time_curve": curve_points(condition.get_property("time_curve"))}
    return record


def time_curve_issues(study: Study, conditions: list[Any]) -> list[str]:
    issues = []
    for condition in conditions:
        if can_follow_time(study, condition):
            try:
                curve_points(condition.get_property("time_curve"))
            except StudyError as exc:
                issues.append(f"{condition.name()}: {exc}")
    return issues


def adopt_named_curves(study: Study, data: dict[str, Any]) -> list[str]:
    """Give the loads and supports of an older file the named curves that they refer to."""
    curves = {str(curve.get("name")): curve for curve in data.get("amplitudes") or []}
    notes = []
    for kind, conditions in (("supports", study.supports), ("loads", study.loads)):
        for item, condition in zip(data.get(kind) or [], conditions):
            curve = curves.get(str((item.get("settings") or {}).get("amplitude_name") or "").strip())
            if curve is None:
                continue
            condition.set_property("time_curve", [list(point) for point in curve.get("points") or []])
            if str(curve.get("time_type")).upper() == "TOTAL TIME" and len(study.steps) > 1:
                notes.append(
                    f"{condition.name()}: its time curve now counts from the start of each step, and not from the "
                    "start of the analysis. Check the times.")
    return notes
