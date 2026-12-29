# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The stored report of an optimization run."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .variables import allowed_values, variable_unit

if TYPE_CHECKING:
    from .optimize import OptimizationRun, Trial

_METRICS = ("mass_kg", "peak_stress_mpa", "metric_stress_mpa", "peak_displacement_mm", "compliance", "min_safety_factor")
_LIMITS = {
    "displacement_limit_mm": "displacement_limit",
    "mass_limit_kg": "mass_limit",
    "safety_factor_min": "safety_factor",
    "frequency_min_hz": "frequency",
    "buckling_factor_min": "buckling_factor",
}


def trial_row(trial: Trial) -> dict[str, Any]:
    """The history entry of a trial."""
    row = {"eval": trial.number, "values": [float(value) for value in trial.values]}
    if trial.design is None:
        return {**row, **dict.fromkeys((*_METRICS, "objective", "violation")), "feasible": False,
                "status": f"rejected: {trial.reason}"}
    assessment = trial.design.assessment
    status = "feasible" if trial.feasible else "infeasible" if trial.in_bounds else "baseline outside bounds"
    return {
        **row, **trial.design.solution.metrics,
        "objective": assessment.objective,
        "violation": assessment.violation,
        "constraint_violations": assessment.violations,
        "constraint_margins": {name: 1.0 - ratio for name, ratio in assessment.ratios.items()},
        "untied_nodes_by_case": assessment.untied_nodes,
        "missing_bonds_by_case": assessment.missing_bonds,
        "feasible": trial.feasible,
        "status": status,
    }


def live_report(run: OptimizationRun) -> dict[str, Any]:
    """The part of the report that is known during the run."""
    requirements = run.evaluator.requirements
    return {
        "feasible": run.best.feasible,
        "selected_evaluation": run.best.number,
        "budget": run.budget,
        "objective": requirements.objective,
        "stress_limit_mpa": requirements.stress_limit,
        "stress_design_limit_mpa": requirements.stress_design_limit,
        "stress_design_margin_pct": requirements.stress_margin_pct,
        "stress_metric": requirements.stress_metric,
        **{name: getattr(requirements, attribute) for name, attribute in _LIMITS.items()},
        "response_limits": requirements.regional,
        "baseline": dict(run.baseline.design.solution.metrics),
        "optimized": dict(run.best.design.solution.metrics),
        "best_variables": [_variable_row(run, index) for index in range(len(run.evaluator.variables))],
        "history": list(run.history),
    }


def optimization_report(run: OptimizationRun, stop_reason: str) -> dict[str, Any]:
    """Everything that the result pages, the export and the verification read."""
    best, baseline = run.best, run.baseline
    trials = run.history[1:]
    analyzed = [row for row in trials if row["status"] in {"feasible", "infeasible"}]
    if not analyzed:
        status = "No design could be analyzed"
    elif best is baseline:
        status = "No better design found" if best.feasible else "Limits not met"
    else:
        status = "Limits met" if best.feasible else "Limits not met"

    model = best.design.model
    base_points = best.design.base_points or [None] * len(model.components)
    return {
        **live_report(run),
        "status": status,
        "stop_reason": stop_reason,
        "notes": [
            f"{variable['name']}: searched from {low:.3g} to {high:.3g} {variable_unit(variable, run.evaluator.study)}. Beyond that the "
            "mesh gets too distorted."
            for index, (low, high) in run.mesh_limits.items()
            for variable in [run.evaluator.variables[index]]
        ],
        "evaluations": len(trials),
        "valid_evaluations": len(analyzed),
        "feasible_evaluations": sum(row["feasible"] for row in trials),
        "constraint_violations": best.design.assessment.violations,
        "untied_nodes_by_case": best.design.assessment.untied_nodes,
        "missing_bonds_by_case": best.design.assessment.missing_bonds,
        "bonded_pairs": {name: sorted(pairs) for name, pairs in run.evaluator.requirements.bonds.items() if pairs},
        "verification": {"status": "Pending"},
        "has_parametric_variables": run.evaluator.rebuilds_cad and not run.evaluator.has_sections,
        "has_morphed_meshes": run.evaluator.morphs,
        "morphed_component_meshes": [
            {"name": component["name"], "mesh": component["mesh"], "base_points": points}
            for component, points in zip(model.components, base_points)
        ],
    }


def _variable_row(run: OptimizationRun, index: int) -> dict[str, Any]:
    variable = run.evaluator.variables[index]
    sizes = allowed_values(variable)
    return {
        "name": variable["name"],
        "kind": variable["kind"],
        "part": variable["part"],
        "parameter": variable["parameter"],
        "initial": float(run.baseline.values[index]),
        "optimal": float(run.best.values[index]),
        "min": float(variable["min"]),
        "max": float(variable["max"]),
        "unit": variable_unit(variable, run.evaluator.study),
        "allowed_values": [] if sizes is None else [float(value) for value in sizes],
    }
