# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The results of a study: one for each load case, their comparison and their envelope."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Values that all load cases of a study share.
_SHARED = (
    "type", "mesh", "mass", "volume", "backend", "analysis_type", "yield_strength", "stress_location", "part_names",
    "part_node_slices", "node_count", "element_count", "connections", "safety_factor_basis", "material_axes",
    "cell_plies", "ply_angles", "visualization_mode",
)


@dataclass
class StudyResult:
    """Solver results of one study, keyed by load case (or one entry)."""

    kind: str
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def primary(self) -> dict[str, Any] | None:
        return next(iter(self.results.values()), None)

    def case(self, name: str | None = None) -> dict[str, Any] | None:
        if name is None:
            return self.primary
        return self.results.get(name)


def compare_load_cases(results: dict[str, dict[str, Any]], envelope_name: str) -> dict[str, dict[str, Any]]:
    """Give every load case the table of all cases. Returns the envelope under its name, if there is one."""
    if len(results) < 2:
        return {}
    comparison = [_summary(name, payload) for name, payload in results.items()]
    for payload in results.values():
        payload["case_comparison"] = comparison
    envelope = _envelope(comparison, list(results.values()))
    if envelope is None:
        return {}
    return {envelope_name: {**envelope, "load_case": envelope_name, "case_comparison": comparison}}


def _summary(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    reaction = np.asarray(payload.get("reaction_force", ()), dtype=float).reshape(-1)[:3]
    known = reaction.size == 3 and np.isfinite(reaction).all()
    return {
        "name": name,
        "peak_stress_mpa": payload.get("peak_stress_nodal", payload.get("peak_stress")),
        "peak_displacement_mm": payload.get("peak_displacement"),
        "min_safety_factor": payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor")),
        "peak_equiv_strain": payload.get("peak_equiv_strain"),
        "reaction_resultant_n": float(np.linalg.norm(reaction)) if known else None,
        "equilibrium_error_pct": payload.get("equilibrium_error_pct"),
        "moment_equilibrium_error_pct": payload.get("moment_equilibrium_error_pct"),
        "converged": bool(payload.get("converged", True)),
    }


def _envelope(comparison: list[dict[str, Any]], payloads: list[dict[str, Any]]) -> dict[str, Any] | None:
    """At each node the worst value of all load cases, and the case that gives it."""
    names = [row["name"] for row in comparison]
    stress = _node_values(payloads, "stress")
    moved = _node_values(payloads, "displacement", components=3)
    if stress is None or moved is None or stress.shape[1] != moved.shape[1]:
        return None
    nodes = np.arange(stress.shape[1])
    stress_case, highest = _worst(stress)
    moved_case, farthest = _worst(np.linalg.norm(moved, axis=2))
    displacement = moved[moved_case, nodes]
    displacement[moved_case < 0] = np.nan
    peak, peak_case = _peak(highest, stress_case)
    distance, distance_case = _peak(farthest, moved_case)
    worst = payloads[peak_case] if peak is not None else {}

    envelope = {
        **{name: payloads[0][name] for name in _SHARED if name in payloads[0]},
        "displacement": displacement.reshape(-1),
        "deformation_scale": 0.0,
        "stress": highest,
        "peak_stress": peak,
        "peak_stress_nodal": peak,
        "peak_displacement": distance,
        "controlling_case_index": stress_case,
        "displacement_controlling_case_index": moved_case,
        "peak_stress_error_pct": worst.get("peak_stress_error_pct"),
        "singular_peak": worst.get("singular_peak"),
        "peak_stress_case": names[peak_case] if peak is not None else None,
        "peak_displacement_case": names[distance_case] if distance is not None else None,
        "envelope_cases": names,
        "is_envelope": True,
        "status": "Completed",
        "external_status": "completed",
        "converged": all(bool(payload.get("converged", True)) for payload in payloads),
        "warnings": [],
    }
    safety = _node_values(payloads, "safety_factor")
    if safety is not None and safety.shape == stress.shape:
        factors = [row["min_safety_factor"] for row in comparison if row["min_safety_factor"] is not None]
        envelope["safety_factor"] = np.fmin.reduce(safety)
        envelope["min_safety_factor"] = lowest = min(factors, default=None)
        weakest = next((payload for row, payload in zip(comparison, payloads) if row["min_safety_factor"] == lowest), {})
        envelope["critical_ply"] = weakest.get("critical_ply")
    ranges = [payload["material_stress_ranges"] for payload in payloads if payload.get("material_stress_ranges")]
    if len(ranges) == len(payloads):
        envelope["material_stress_ranges"] = {
            name: (min(one[name][0] for one in ranges), max(one[name][1] for one in ranges)) for name in ranges[0]}
    for name, highest_name in (("equiv_strain", "peak_equiv_strain"), ("plastic_strain", "peak_plastic_strain")):
        strain = _node_values(payloads, name)
        if strain is not None and strain.shape == stress.shape:
            envelope[name] = np.fmax.reduce(strain)
            if not np.isnan(envelope[name]).all():
                envelope[highest_name] = float(np.nanmax(envelope[name]))
    return envelope


def _node_values(payloads: list[dict[str, Any]], name: str, components: int = 1) -> np.ndarray | None:
    """A nodal field of every case, stacked; None if a case lacks it or has other nodes."""
    values = [payload.get(name) for payload in payloads]
    if any(one is None for one in values):
        return None
    values = [np.asarray(one, dtype=float).reshape((-1, components) if components > 1 else -1) for one in values]
    if not len(values[0]) or len({one.shape for one in values}) != 1:
        return None
    return np.stack(values)


def _worst(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The number of the case with the highest value at each node, and the value; -1 and NaN without any."""
    known = np.where(np.isfinite(values), values, -np.inf)
    case = known.argmax(axis=0)
    highest = known[case, np.arange(values.shape[1])]
    missing = ~np.isfinite(highest)
    case[missing], highest[missing] = -1, np.nan
    return case, highest


def _peak(values: np.ndarray, case: np.ndarray) -> tuple[float | None, int]:
    """The highest value of all nodes and its case."""
    if np.isnan(values).all():
        return None, -1
    node = int(np.nanargmax(values))
    return float(values[node]), int(case[node])
