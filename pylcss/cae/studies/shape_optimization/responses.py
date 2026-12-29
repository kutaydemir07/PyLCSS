# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Responses of a design and the limits on them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pylcss.cae.solver_backends.selection import nodes_matching_geometries

from ..settings import StudyError, require_number
from .settings import AWAY_FROM_SUPPORTS
from .stress_zones import highest_by_zone, zone_grid
from .surface import mesh_points_nx3

RESPONSE_UNITS = {
    "Stress": "MPa",
    "Displacement": "mm",
    "Displacement X": "mm",
    "Displacement Y": "mm",
    "Displacement Z": "mm",
}

# Directional limits bound the size of one component, |u_x|, |u_y| or |u_z|.
_DISPLACEMENT_AXES = {"Displacement X": 0, "Displacement Y": 1, "Displacement Z": 2}


def validate_response_limits(study, rows):
    """Check the saved limits against the study."""
    cases = {case.name for case in study.load_case_list()}
    for row in rows:
        if not isinstance(row, dict) or row.get("response") not in RESPONSE_UNITS:
            raise StudyError("Choose stress, displacement or a displacement component for each limit.")
        name = row["response"]
        require_number(row.get("limit"), f"{name} limit", positive=True)
        if row.get("case") and row["case"] not in cases:
            raise StudyError(f"{name} limit refers to an unknown load case {row['case']!r}.")
        if row.get("scope"):
            scope = study.selection_sets.get(row["scope"])
            if scope is None or scope.is_condition():
                raise StudyError(f"{name} limit requires a saved geometric selection {row['scope']!r}.")


def resolve_response_nodes(components, selection_sets, rows):
    """Find the mesh nodes of the chosen faces before any morphing."""
    offsets = np.cumsum([0, *(component["mesh"].p.shape[1] for component in components)])
    result = {}
    for name in dict.fromkeys(row["scope"] for row in rows if row.get("scope")):
        selection = selection_sets[name]
        owned = [
            (i, component) for i, component in enumerate(components)
            if component["name"] == selection.get_property("part")
        ]
        if len(owned) != 1 or owned[0][1].get("shape") is None:
            raise StudyError(f"Response region {name!r} must select geometry on one solid part.")
        index, component = owned[0]
        entities = selection.resolve(component["shape"])["entities"]
        mesh = component.get("scope_mesh", component["mesh"])
        nodes = np.asarray(nodes_matching_geometries(mesh, entities), dtype=int) if entities else np.empty(0)
        if nodes.size == 0:
            raise StudyError(f"Response region {name!r} matched no mesh nodes.")
        result[name] = nodes + offsets[index]
    return result


def measure_response_limits(case, payload, rows, scopes, stress_metric):
    """Return all configured upper limits applicable to a solved load case."""
    measured = []
    for index, row in enumerate(rows):
        if row.get("case") and row["case"] != case:
            continue
        response = row["response"]
        name = row.get("scope") or "Whole model"
        if response == "Stress":
            values = np.asarray(payload["stress"], dtype=float)
        elif response in _DISPLACEMENT_AXES:
            values = np.abs(np.asarray(payload["displacement"], dtype=float).reshape(-1, 3)[:, _DISPLACEMENT_AXES[response]])
        else:
            values = np.linalg.norm(np.asarray(payload["displacement"], dtype=float).reshape(-1, 3), axis=1)
        indices = scopes.get(row.get("scope"))
        if indices is not None:
            values = values[indices]
        if not values.size or not np.all(np.isfinite(values)):
            raise StudyError(f"{case}: {response.lower()} is missing or non-finite on {name!r}.")
        value = (
            stress_metric_value(payload, stress_metric, node_indices=indices)[0]
            if response == "Stress" else float(values.max())
        )
        limit = float(row["limit"])
        measured.append({
            "id": index, "response": response, "case": case, "scope": name,
            "unit": RESPONSE_UNITS[response], "value": value, "limit": limit,
            "violation": max(0.0, value / limit - 1.0),
        })
    return measured


def _nodal_volumes(payload: Mapping[str, Any]) -> np.ndarray:
    """Volume each node stands for: every element's volume shared equally by its nodes."""
    from pylcss.cae.solver_backends.element_faces import element_blocks, element_volumes

    cached = payload.get("_node_volumes")
    if cached is not None:
        return cached
    mesh = payload["mesh"]
    volumes = element_volumes(mesh)
    weights = np.zeros(np.asarray(mesh.p).shape[1], dtype=float)
    start = 0
    for _family, cells in element_blocks(mesh):
        share = volumes[start:start + len(cells)] / cells.shape[1]
        np.add.at(weights, cells.ravel(), np.repeat(share, cells.shape[1]))
        start += len(cells)
    if isinstance(payload, dict):
        payload["_node_volumes"] = weights
    return weights


def away_from_supports(payload: Mapping[str, Any]) -> np.ndarray:
    """Which nodes are not in the two element layers around the supports.

    The stress at the edge of a rigid support is singular: it grows with every mesh refinement
    and would decide the design instead of the stress in the part. A symmetry plane has no such edge.
    """
    from pylcss.cae.solver_backends.element_faces import element_blocks

    mesh = payload["mesh"]
    near = np.zeros(np.asarray(mesh.p).shape[1], dtype=bool)
    supports = payload.get("support_nodes") or {}
    near[np.asarray(supports.get("faces", ()), dtype=int)] = True
    near[np.asarray(supports.get("sliding", ()), dtype=int)] = False
    near[np.asarray(supports.get("lines", ()), dtype=int)] = True
    blocks = [cells for _family, cells in element_blocks(mesh)]
    for _layer in range(2):
        touched = [cells[near[cells].any(axis=1)] for cells in blocks]
        for cells in touched:
            near[cells] = True
    if near.all():
        raise StudyError("Every node is close to a support. Use a finer mesh, or take the stress from all nodes.")
    return ~near


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percent: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, percent / 100.0 * cumulative[-1]))
    return float(values[order][min(index, values.size - 1)])


def stress_metric_value(
    payload: Mapping[str, Any],
    metric_name: str,
    node_indices: np.ndarray | None = None,
) -> tuple[float, float]:
    """The stress for the limit and the largest nodal stress of a CalculiX result.

    Percentile metrics are weighted by the volume each node stands for, so "P99.5" is the
    stress exceeded in 0.5 % of the material rather than at 0.5 % of the nodes (which would
    change with local mesh density). *node_indices* restricts both to a region.
    """
    if payload.get("stress") is None:
        raise StudyError("The solver returned no stress field.")
    vals = np.asarray(payload["stress"], dtype=float).reshape(-1)
    keep = np.isfinite(vals)
    if node_indices is not None:
        region = np.zeros(vals.size, dtype=bool)
        region[np.asarray(node_indices, dtype=int)] = True
        keep &= region
    if not np.any(keep):
        raise StudyError("The solver returned no finite stress on the evaluated nodes.")
    peak = float(np.max(vals[keep]))
    if node_indices is None and payload.get("peak_stress_nodal") is not None:
        peak = max(peak, float(payload["peak_stress_nodal"]))
    if metric_name == AWAY_FROM_SUPPORTS:
        keep &= away_from_supports(payload)
        if not np.any(keep):
            raise StudyError("A region with a stress limit lies next to a support. Take the stress from all nodes.")
    metric_vals = vals[keep]
    key = str(metric_name or "Peak Nodal")
    for prefix, percent in (("P99.5", 99.5), ("P99", 99.0)):
        if key.startswith(prefix):
            return _weighted_percentile(metric_vals, _nodal_volumes(payload)[keep], percent), peak
    return float(np.max(metric_vals)), peak


def design_metrics(payload: Mapping[str, Any], stress_metric: str) -> dict[str, Any]:
    metric_stress, peak_stress = stress_metric_value(payload, stress_metric)
    for key, label in (("mass", "mass"), ("peak_displacement", "peak displacement")):
        if payload.get(key) is None:
            raise StudyError(f"The solver returned no {label}.")
    compliance = payload.get("compliance")
    min_fos = payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor"))
    if stress_metric == AWAY_FROM_SUPPORTS and payload.get("safety_factor") is not None:
        min_fos = np.nanmin(np.asarray(payload["safety_factor"], dtype=float).reshape(-1)[away_from_supports(payload)])
    return {
        "mass_kg": 1000.0 * float(payload["mass"]),
        "peak_stress_mpa": peak_stress,
        "metric_stress_mpa": metric_stress,
        "peak_displacement_mm": float(payload["peak_displacement"]),
        "compliance": float(compliance) if compliance is not None else None,
        "min_safety_factor": float(min_fos) if min_fos is not None else None,
    }


def untied_nodes(case_results: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Counts of secondary nodes left unconstrained by CalculiX, by load case."""
    failures = {}
    for name, result in case_results.items():
        count = int((result.get("tie_diagnostics") or {}).get("missed_node_count") or 0)
        if count:
            failures[name] = count
    return failures


def bonded_pairs(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {
        tuple(sorted((connection["component_a"], connection["component_b"])))
        for connection in payload.get("connections") or ()
        if connection.get("type") == "bonded_tie"
    }


def worst_metrics(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Largest value of every response over the load cases, and the lowest safety factors."""
    worst = {}
    for key in cases[0]:
        values = [case[key] for case in cases]
        if key in {"min_safety_factor", "buckling_factor"}:
            worst[key] = min((value for value in values if value is not None), default=None)
        else:
            worst[key] = None if None in values else max(values)
    return worst


OBJECTIVE_METRICS = {
    "Minimize Mass": "mass_kg",
    "Minimize Peak Stress": "metric_stress_mpa",
    "Minimize Compliance": "compliance",
    "Minimize Displacement": "peak_displacement_mm",
    "Maximize Natural Frequency": "frequency_hz",
}
BONDED_INTERFACES = "Bonded interfaces"


@dataclass
class Assessment:
    """How a design compares with the objective and the limits."""

    objective: float
    ratios: dict[str, float]  # value / limit, up to 1 when the limit is met
    untied_nodes: dict[str, int]
    missing_bonds: dict[str, list[tuple[str, str]]]

    @property
    def violations(self) -> dict[str, float]:
        """Excess over every limit as a share of the limit, 0 when it is met."""
        return {name: max(0.0, ratio - 1.0) for name, ratio in self.ratios.items()}

    @property
    def violation(self) -> float:
        return float(sum(self.violations.values()))

    @property
    def interfaces_intact(self) -> bool:
        return not self.untied_nodes and not self.missing_bonds

    @property
    def feasible(self) -> bool:
        return max(self.violations.values(), default=0.0) <= 1e-6


class Requirements:
    """Objective and limits of an optimization."""

    def __init__(self, study: Any, reference_cases: Mapping[str, Mapping[str, Any]], body_count: int):
        settings = study.solver
        self.objective = str(settings.get_property("objective"))
        self.stress_metric = str(settings.get_property("stress_metric"))
        self.stress_limit = settings.positive_limit("stress_limit_mpa")
        self.stress_margin_pct = min(settings.positive_limit("stress_design_margin_pct"), 50.0)
        self.stress_design_limit = self.stress_limit * (1.0 - self.stress_margin_pct / 100.0)
        self.displacement_limit = settings.positive_limit("displacement_limit_mm")
        self.mass_limit = settings.positive_limit("mass_limit_kg")
        self.safety_factor = settings.positive_limit("safety_factor_min")
        self.frequency = settings.positive_limit("frequency_min_hz")
        self.buckling_factor = settings.positive_limit("buckling_factor_min")
        self.regional = list(settings.get_property("response_limits") or [])
        self.bonds = {name: bonded_pairs(payload) for name, payload in reference_cases.items()}
        self._assembly = body_count > 1
        self._zones = zone_grid(mesh_points_nx3(next(iter(reference_cases.values()))["mesh"]))

    def assess(self, metrics: Mapping[str, Any], cases: Mapping[str, Mapping[str, Any]]) -> Assessment:
        ratios = {
            name: metrics[key] / limit
            for name, key, limit in (
                ("Stress", "metric_stress_mpa", self.stress_design_limit),
                ("Displacement", "peak_displacement_mm", self.displacement_limit),
                ("Mass", "mass_kg", self.mass_limit),
            )
            if limit > 0.0
        }
        for name, key, limit in (
            ("Safety factor", "min_safety_factor", self.safety_factor),
            ("Natural frequency", "frequency_hz", self.frequency),
            ("Buckling factor", "buckling_factor", self.buckling_factor),
        ):
            if limit > 0.0:
                value = metrics.get(key)
                if value is None or not value > 0.0:
                    raise StudyError(f"The analysis gave no {name.lower()}.")
                ratios[name] = limit / value
        ratios.update(self._regional_ratios(cases))
        untied = untied_nodes(cases)
        missing = {name: sorted(lost) for name, pairs in self.bonds.items()
                   if (lost := pairs - bonded_pairs(cases[name]))}
        if self._assembly:
            ratios[BONDED_INTERFACES] = 2.0 if untied or missing else 0.0
        return Assessment(self._objective_value(metrics), ratios, untied, missing)

    def for_search(
        self, assessment: Assessment, cases: Mapping[str, Mapping[str, Any]],
    ) -> tuple[Sequence[float], list[float]]:
        """Objective and ratios of a design, with stress and safety factor split into zones.

        The largest part of the objective is the objective.
        """
        objective, ratios = [assessment.objective], []
        by_zone = not self.stress_metric.startswith("P99")
        if by_zone and self.objective == "Minimize Peak Stress":
            objective = self._by_zone(assessment.objective, cases, lambda payload: payload["stress"])
        for name, ratio in assessment.ratios.items():
            if by_zone and name == "Stress":
                ratios.extend(self._by_zone(ratio, cases, lambda payload: payload["stress"]))
            elif name == "Safety factor" and all(payload.get("safety_factor") is not None for payload in cases.values()):
                ratios.extend(self._by_zone(ratio, cases, lambda payload: 1.0 / np.asarray(payload["safety_factor"])))
            else:
                ratios.append(ratio)
        return objective, ratios

    def _by_zone(self, largest: float, cases: Mapping[str, Mapping[str, Any]],
                 field: Callable[[Mapping[str, Any]], np.ndarray]) -> np.ndarray:
        """The highest values of *field* by load case and zone, scaled to *largest* in the most loaded zone."""
        highest = []
        for payload in cases.values():
            values = np.asarray(field(payload), dtype=float).reshape(-1)
            if self.stress_metric == AWAY_FROM_SUPPORTS:
                values = np.where(away_from_supports(payload), values, 0.0)
            highest.append(highest_by_zone(mesh_points_nx3(payload["mesh"]), values, self._zones))
        highest = np.concatenate(highest)
        return largest * highest / (highest.max() or 1.0)

    def _objective_value(self, metrics: Mapping[str, Any]) -> float:
        value = metrics[OBJECTIVE_METRICS[self.objective]]
        if value is None:
            raise StudyError("Minimize compliance needs a linear analysis without contact, and this one gave no compliance.")
        return -float(value) if self.objective.startswith("Maximize") else float(value)

    def _regional_ratios(self, cases: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
        """Largest measured value over its limit, for every regional limit."""
        ratios = {}
        for index, row in enumerate(self.regional):
            measured = [item["value"] / item["limit"] for payload in cases.values()
                        for item in payload.get("scoped_responses", ()) if item["id"] == index]
            if not measured:
                raise StudyError(
                    f"The {row['response'].lower()} limit of {float(row['limit']):g} was not measured in any "
                    "load case, so it cannot be checked."
                )
            name = f"{index + 1}. {row['response']} · {row.get('case') or 'all cases'} · {row.get('scope') or 'whole model'}"
            ratios[name] = max(measured)
        return ratios
