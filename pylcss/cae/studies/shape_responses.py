# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Region and load-case response limits for structural optimization."""

from __future__ import annotations

import numpy as np

from pylcss.cae.solver_backends.selection import nodes_matching_geometries

from .settings import StudyError, require_number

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
    """Validate persisted limit definitions against the current study."""
    cases = {case.name for case in study.load_case_list()}
    for row in rows:
        if not isinstance(row, dict) or row.get("response") not in RESPONSE_UNITS:
            raise StudyError("Choose stress, displacement or a displacement component for each response limit.")
        name = row["response"]
        require_number(row.get("limit"), f"{name} limit", positive=True)
        if row.get("case") and row["case"] not in cases:
            raise StudyError(f"{name} limit refers to an unknown load case {row['case']!r}.")
        if row.get("scope"):
            scope = study.selection_sets.get(row["scope"])
            if scope is None or scope.is_condition():
                raise StudyError(f"{name} limit requires a saved geometric selection {row['scope']!r}.")


def resolve_response_nodes(components, selection_sets, rows):
    """Map named CAD scopes to the ordered solver mesh, before any morphing."""
    offsets = np.cumsum([0, *(component["mesh"].p.shape[1] for component in components)])
    result = {}
    for name in dict.fromkeys(row["scope"] for row in rows if row.get("scope")):
        selection = selection_sets[name]
        owned = [
            (i, component) for i, component in enumerate(components)
            if component["name"] == selection.get_property("part")
        ]
        if len(owned) != 1 or owned[0][1].get("shape") is None:
            raise StudyError(f"Response scope {name!r} must identify geometry on one named solid part.")
        index, component = owned[0]
        entities = selection.resolve(component["shape"])["entities"]
        mesh = component.get("scope_mesh", component["mesh"])
        nodes = np.asarray(nodes_matching_geometries(mesh, entities), dtype=int) if entities else np.empty(0)
        if nodes.size == 0:
            raise StudyError(f"Response scope {name!r} matched no mesh nodes.")
        result[name] = nodes + offsets[index]
    return result


def measure_response_limits(case, payload, rows, scopes, stress_metric):
    """Return all configured upper limits applicable to a solved load case."""
    from .shape_optimization import _compute_stress_metric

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
            _compute_stress_metric(payload, stress_metric, node_indices=indices)[0]
            if response == "Stress" else float(values.max())
        )
        limit = float(row["limit"])
        measured.append({
            "id": index, "response": response, "case": case, "scope": name,
            "unit": RESPONSE_UNITS[response], "value": value, "limit": limit,
            "violation": max(0.0, value / limit - 1.0),
        })
    return measured
