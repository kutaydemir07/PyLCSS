# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What is missing or wrong in the setup of a shape or size optimization."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..meshing import SECTION_MESH_TYPES
from ..settings import StudyError
from .dimensions import dimension_value
from .responses import validate_response_limits
from .settings import AWAY_FROM_SUPPORTS
from .variables import DIMENSION_KINDS, MORPH_VARIABLE_KINDS, allowed_values, is_length

_TET_MESH_TYPES = frozenset({"Tet", "Tet10"})
LIMIT_SETTINGS = ("stress_limit_mpa", "displacement_limit_mm", "mass_limit_kg", "safety_factor_min",
                  "frequency_min_hz", "buckling_factor_min")


def setup_issues(study: Any) -> list[str]:
    """Problems of the variables, the objective and the limits, for the list that blocks a run."""
    settings = study.solver
    issues: list[str] = []
    variables = settings.enabled_variables()
    if not variables:
        issues.append("Optimization: add a design variable, or click Suggest.")
    for variable in variables:
        if issue := _variable_issue(study, variable):
            issues.append(f"Optimization: {variable['name']}: {issue}")
    changed = [(v["part"], v["kind"], v["parameter"]) for v in variables if v["kind"] in DIMENSION_KINDS]
    for part, _kind, name in sorted({entry for entry in changed if changed.count(entry) > 1}):
        issues.append(f"Optimization: two design variables change {name} of {part}. Keep one of them.")
    issues += _objective_issues(study)
    try:
        validate_response_limits(study, settings.get_property("response_limits") or [])
    except StudyError as exc:
        issues.append(f"Optimization: {exc}")
    for name in settings.get_property("protected_selection_sets") or []:
        if name not in study.selection_sets:
            issues.append(f"Optimization: the protected selection {name!r} no longer exists.")
    if int(settings.get_property("budget") or 0) == 1:
        issues.append("Optimization: the number of trials must be at least 2.")
    return issues


def _variable_issue(study: Any, variable: Mapping[str, Any]) -> str | None:
    low, high = variable["min"], variable["max"]
    if not np.isfinite([low, high]).all() or low >= high:
        return "the lower bound must be below the upper bound."
    if variable["part"] and variable["part"] not in {part.name for part in study.parts}:
        return f"the study has no part {variable['part']!r}."
    mesh_type = study.mesh.get_property("mesh_type")
    if variable["kind"] in MORPH_VARIABLE_KINDS and mesh_type not in _TET_MESH_TYPES:
        return "mesh morphing needs tetrahedral elements. Use a dimension instead, or change the element type."
    if variable["kind"] == "section" and mesh_type not in SECTION_MESH_TYPES:
        return "only a part with shell or beam elements has a section."
    if variable["kind"] == "region_scale" and low <= 0.0:
        return "a scale must be above zero."
    if variable["kind"] in DIMENSION_KINDS and not variable["parameter"]:
        return "choose the dimension."
    try:
        allowed_values(variable)
        if variable["kind"] in DIMENSION_KINDS and study.parts:
            value = dimension_value(study, variable)
            if is_length(study.part(variable["part"] or None), variable["kind"]) and variable["parameter"] != "corner_radius":
                if value <= 0.0:
                    return "enter this dimension for the part first; the search starts from it."
                if low <= 0.0:
                    return "the lower bound must be above zero."
    except StudyError as exc:
        return str(exc).removeprefix(f"{variable['name']}: ")
    return None


def _objective_issues(study: Any) -> list[str]:
    settings = study.solver
    objective = settings.get_property("objective")
    issues = []
    limited = any(settings.positive_limit(name) for name in LIMIT_SETTINGS) or settings.get_property("response_limits")
    if objective == "Minimize Mass" and not limited:
        issues.append("Optimization: Minimize mass needs a limit, such as the maximum stress.")
    if objective == "Minimize Compliance":
        if study.fea_is_nonlinear() or study.uses_contact():
            issues.append("Optimization: Minimize compliance needs a linear analysis.")
        if study.has_prescribed_motion():
            # Under a prescribed displacement a softer part stores less energy.
            issues.append("Optimization: Minimize compliance needs loads. Its result is wrong for supports that "
                          "move the part; minimize the stress or the mass instead.")
    if (settings.get_property("stress_metric") == AWAY_FROM_SUPPORTS
            and study.mesh.get_property("mesh_type") in SECTION_MESH_TYPES):
        issues.append("Optimization: only solid elements have a stress away from the supports. Take it from all nodes.")
    if settings.positive_limit("safety_factor_min"):
        for part in study.parts:
            if not float(part.material.get_property("yield_strength") or 0.0) > 0.0:
                issues.append(f"Optimization: the safety factor needs the yield strength of {part.name}.")
    if settings.positive_limit("buckling_factor_min") and any(not case.loads for case in study.load_case_list()):
        issues.append("Optimization: the buckling factor needs a load in every load case.")
    return issues

