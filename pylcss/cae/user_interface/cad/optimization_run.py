# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the pages, tables, charts and the report show of a shape or size optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pylcss.cae.studies.shape_optimization import OBJECTIVE_METRICS
from pylcss.cae.user_interface.cad.result_presentation import format_number, metric_value
from pylcss.translation import percentage, tr, tr_message, tr_name
from pylcss.user_interface.common.language import dotted, listed

STRESS_METRICS = {
    "Peak Nodal": tr("Maximum von Mises stress"),
    "Away From Supports": tr("Maximum von Mises stress away from the supports"),
    "P99.5 (Robust)": tr("Von Mises stress at 99.5% of the volume"),
    "P99 (Robust)": tr("Von Mises stress at 99% of the volume"),
}
_NEAR = 0.02  # a value this close to its limit or bound, as a share, is shown as being at it


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and abs(value) < float("inf")


@dataclass(frozen=True)
class Response:
    """One result of the designs, with its limit if there is one."""

    key: str
    name: str
    unit: str = ""
    limit: float | None = None
    at_least: bool = False  # the limit is the lowest allowed value
    is_objective: bool = False
    margin: str = ""  # a regional limit: its name in the margins of a trial

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name

    def of(self, trial: Mapping[str, Any]) -> float | None:
        """The value of a trial, or None if it was not analyzed."""
        if self.margin:
            margin = (trial.get("constraint_margins") or {}).get(self.margin)
            return None if margin is None else self.limit * (1.0 - float(margin))
        value = trial.get(self.key)
        return float(value) if _finite(value) else None

    def exceeded(self, value: float) -> bool:
        if not self.limit:
            return False
        return value < self.limit * (1 - 1e-6) if self.at_least else value > self.limit * (1 + 1e-6)

    def at_limit(self, value: float) -> bool:
        return bool(self.limit) and abs(value / self.limit - 1.0) <= _NEAR

    def limit_text(self) -> str:
        return f"{'≥' if self.at_least else '≤'} {format_number(self.limit)}" if self.limit else ""


@dataclass(frozen=True)
class DesignVariable:
    name: str
    part: str
    unit: str
    low: float
    high: float
    baseline: float
    selected: float
    allowed: Sequence[float]
    index: int

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name

    def of(self, trial: Mapping[str, Any]) -> float | None:
        values = trial.get("values") or []
        return float(values[self.index]) if self.index < len(values) else None

    def bound_text(self) -> str:
        """At which bound the selected value lies, or an empty text."""
        near = 0.01 * (self.high - self.low)
        if self.selected - self.low <= near:
            return tr("At lower bound")
        return tr("At upper bound") if self.high - self.selected <= near else ""


class OptimizationRun:
    """The stored report of a run, or what is known of it so far."""

    def __init__(self, run: Mapping[str, Any]):
        self.run = run
        self.trials = [trial for trial in run.get("history") or [] if isinstance(trial, Mapping)]
        number = run.get("selected_evaluation")
        selected = next((trial for trial in self.trials if trial.get("eval") == number), {})
        self.baseline = {**(self.trials[0] if self.trials else {}), **(run.get("baseline") or {})}
        self.selected = {**selected, **(run.get("optimized") or {})}
        self.stress_metric = str(run.get("stress_metric") or "Peak Nodal")
        self.responses = self._responses()
        self.variables = [
            DesignVariable(
                tr_name(row.get("name") or ""), str(row.get("part") or ""), str(row.get("unit") or ""),
                float(row.get("min", 0.0)), float(row.get("max", 1.0)), float(row.get("initial", 0.0)),
                float(row.get("optimal", 0.0)), row.get("allowed_values") or (), index)
            for index, row in enumerate(run.get("best_variables") or [])
        ]

    def _responses(self) -> list[Response]:
        """The objective, the results with a limit, and the other results that are always of interest."""
        run = self.run
        goal = OBJECTIVE_METRICS.get(str(run.get("objective") or "Minimize Mass"), "mass_kg")
        rows = [
            ("mass_kg", tr("Mass"), "kg", run.get("mass_limit_kg"), False),
            ("metric_stress_mpa", STRESS_METRICS.get(self.stress_metric, self.stress_metric), "MPa",
             run.get("stress_design_limit_mpa") or run.get("stress_limit_mpa"), False),
            ("peak_displacement_mm", tr("Maximum displacement"), "mm", run.get("displacement_limit_mm"), False),
            ("min_safety_factor", tr("Yield safety factor"), "", run.get("safety_factor_min"), True),
            ("frequency_hz", tr("Lowest natural frequency"), "Hz", run.get("frequency_min_hz"), True),
            ("buckling_factor", tr("Buckling load factor"), "", run.get("buckling_factor_min"), True),
            ("compliance", tr("Compliance"), "N·mm", None, False),
        ]
        if self.stress_metric != "Peak Nodal":
            rows.insert(2, ("peak_stress_mpa", STRESS_METRICS["Peak Nodal"], "MPa", None, False))
        found = [Response(key, name, unit, float(limit) if limit else None, at_least, key == goal)
                 for key, name, unit, limit, at_least in rows
                 if self.baseline.get(key) is not None and (key != "compliance" or goal == key)]
        found += self._regional()
        return sorted(found, key=lambda response: (not response.is_objective, not response.limit))

    def _regional(self) -> list[Response]:
        margins = self.baseline.get("constraint_margins") or {}
        found = []
        for index, row in enumerate(self.run.get("response_limits") or []):
            key = next((name for name in margins if name.startswith(f"{index + 1}. ")), None)
            if key and row.get("limit"):
                place = [tr_name(row[field]) for field in ("scope", "case") if row.get(field)]
                found.append(Response(
                    key, dotted(tr(row["response"]), *place), "MPa" if row["response"] == "Stress" else "mm",
                    float(row["limit"]), margin=key))
        return found

    @property
    def objective(self) -> Response | None:
        return next((response for response in self.responses if response.is_objective), None)

    @property
    def limits_peak_stress(self) -> bool:
        """Whether the largest stress of any node, or its safety factor, decides which design is best."""
        return self.stress_metric == "Peak Nodal" and any(
            response.key in {"metric_stress_mpa", "min_safety_factor"} and (response.is_objective or response.limit)
            for response in self.responses)

    def change_text(self, response: Response) -> str:
        before, after = response.of(self.baseline), response.of(self.selected)
        return percentage(f"{100.0 * (after / before - 1.0):+.1f}%") if before and after is not None else ""

    def outcome(self) -> tuple[str, str]:
        """How the run ended and its tone: good, warning or bad."""
        status = str(self.run.get("status") or "")
        if status in {"Limits not met", "No design could be analyzed"}:
            return tr_message(status), "bad"
        return tr_message(status), "good" if status == "Limits met" else "warning"

    def facts(self) -> list[str]:
        """How many trials there were and why the run ended."""
        run = self.run
        facts = [tr("{within} of {total} trials meet the limits", within=int(run.get("feasible_evaluations") or 0),
                    total=int(run.get("evaluations") or 0))]
        failed = int(run.get("evaluations") or 0) - int(run.get("valid_evaluations") or 0)
        if failed:
            facts.append(tr("{count} could not be analyzed", count=failed))
        if run.get("stop_reason"):
            facts.append(tr_message(run["stop_reason"]))
        return facts


def trial_state(trial: Mapping[str, Any]) -> str:
    """Whether a trial meets the limits, or why it was not analyzed."""
    status = str(trial.get("status") or "")
    if status == "feasible":
        return tr("Met")
    if status == "infeasible":
        exceeded = [name for name, value in (trial.get("constraint_violations") or {}).items() if value > 1e-6]
        return (tr("Not met: {names}", names=listed(tr_message(name) for name in exceeded)) if exceeded
                else tr("Not met"))
    if status == "baseline outside bounds":
        return tr("Baseline outside the bounds")
    return tr_message(status[:1].upper() + status[1:])


def comparison_rows(run: OptimizationRun) -> list[list[str]]:
    """Every result of the baseline and the selected design."""
    rows = []
    for response in run.responses:
        after = response.of(run.selected)
        state = ""
        if response.limit and after is not None:
            state = (tr("Exceeded") if response.exceeded(after) else tr("At the limit") if response.at_limit(after)
                     else tr("Met"))
        rows.append([
            response.name, metric_value(response.of(run.baseline), response.unit), metric_value(after, response.unit),
            run.change_text(response) or "—",
            f"{response.limit_text()} {response.unit}".strip() if response.limit else "—", state or "—"])
    return rows


def comparison_columns() -> list[str]:
    return [tr("Quantity"), tr("Baseline"), tr("Selected"), tr("Change"), tr("Limit"), tr("Limit check")]


def variable_rows(run: OptimizationRun) -> list[list[str]]:
    sizes = any(variable.allowed for variable in run.variables)
    return [
        [variable.name, *(metric_value(value, variable.unit) for value in (
            variable.baseline, variable.selected, variable.low, variable.high)),
         *([", ".join(format_number(value) for value in variable.allowed) or tr("All")] if sizes else []),
         variable.bound_text() or "—"]
        for variable in run.variables]


def variable_columns(run: OptimizationRun) -> list[str]:
    sizes = [tr("Allowed values")] if any(variable.allowed for variable in run.variables) else []
    return [tr("Variable"), tr("Baseline"), tr("Selected"), tr("Lower bound"), tr("Upper bound"), *sizes, tr("At a bound")]


def trial_rows(run: OptimizationRun) -> list[list[str]]:
    number = run.run.get("selected_evaluation")
    rows = []
    for trial in run.trials:
        name = tr("Baseline") if trial.get("eval") == 0 else str(trial.get("eval"))
        values = [column.of(trial) for column in (*run.responses, *run.variables)]
        rows.append([f"{name} ★" if trial.get("eval") == number else name, trial_state(trial),
                     *("—" if value is None else format_number(value) for value in values)])
    return rows


def trial_columns(run: OptimizationRun) -> list[str]:
    return [tr("Trial"), tr("Limits"), *(column.label for column in (*run.responses, *run.variables))]
