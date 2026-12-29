# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The supports and loads that act in the analysis of a study, for the lists of the pages and the checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pylcss.cae.solver_backends.acting_loads import HEAT_LOADS, SECTION_LOADS, STEP_LOADS, acts_in, step_type_of
from pylcss.cae.solver_backends.calculix_step_cards import parse_step_targets

from .conditions import (
    CRASH_SUPPORT_TYPES,
    FACE_ONLY_LOAD_TYPES,
    FEA_SUPPORT_TYPES,
    LOAD_KINDS,
    LOCAL_FRAME_SUPPORT_TYPES,
    TOPOPT_SUPPORT_TYPES,
)
from .meshing import SECTION_MESH_TYPES
from .solvers import THERMAL_ANALYSES

if TYPE_CHECKING:
    from .model import Study

_TOPOPT_LOADS = ("Force", "Pressure", "Moment", "Bearing Load", "Gravity")
# Shells, beams and trusses have rotations at their nodes, but no local axes.
_SECTION_SUPPORTS = ("Fixed", "Pinned", "Displacement", "Symmetry X", "Symmetry Y", "Symmetry Z")
_ELEMENT_SUPPORTS = {
    "Shell": _SECTION_SUPPORTS, "Beam": _SECTION_SUPPORTS, "Truss": _SECTION_SUPPORTS,
    "2D": ("Fixed", "Displacement", "Symmetry X", "Symmetry Y", "Fixed Temperature"),
}


def load_types(study: Study) -> tuple[str, ...]:
    """The loads that the study can have."""
    if study.kind == "topopt":
        return _TOPOPT_LOADS
    kinds = set().union(*(STEP_LOADS.get(step, ()) for step in _step_types(study)))
    elements = _section_elements(study)
    if elements:
        kinds &= SECTION_LOADS[elements]
    else:
        kinds.discard("shell_edge_load")
    return tuple(name for name, kind in LOAD_KINDS.items() if kind in kinds)


def support_types(study: Study) -> tuple[str, ...]:
    """The supports that the study can have."""
    if study.kind == "crash":
        return CRASH_SUPPORT_TYPES
    if study.kind == "topopt":
        return TOPOPT_SUPPORT_TYPES
    names = _ELEMENT_SUPPORTS.get(_section_elements(study), FEA_SUPPORT_TYPES)
    return tuple(name for name in names if any(_support_acts(name, step) for step in _step_types(study)))


def acts(study: Study, condition: Any) -> bool:
    """Whether a support or load has an effect in the analysis."""
    name, steps = condition.type_name(), _step_types(study, condition)
    if condition.KIND == "support":
        # The checks of crash and topology name the supports that they do not take.
        return study.kind in {"crash", "topopt"} or (
            name in support_types(study) and any(_support_acts(name, step) for step in steps))
    if study.kind == "fea" and study.solver.is_modal and not study.solver.get_property("prestressed_modal"):
        return False
    return name in load_types(study) and any(acts_in(condition.kind, step) for step in steps)


def entities_for(study: Study, condition: Any) -> tuple[str, ...]:
    """The kinds of CAD entities that a support or load can act on. The faces of a 2D model are its edges."""
    kind = condition.type_name()
    faces_only = kind in (LOCAL_FRAME_SUPPORT_TYPES if condition.KIND == "support" else FACE_ONLY_LOAD_TYPES)
    if study.is_plane:
        return ("Edge",) if faces_only else ("Edge", "Vertex")
    if faces_only and not (kind == "Moment" and study.has_sections):
        return ("Face",)
    return ("Face", "Edge", "Vertex")


def misfit_issues(study: Study) -> list[str]:
    """The supports and loads that would have no effect, although the user counts on them."""
    issues = []
    for condition in (*study.supports, *study.loads):
        if condition.is_enabled() and not acts(study, condition):
            issues += _misfit(study, condition)
    return issues


def _misfit(study: Study, condition: Any) -> list[str]:
    label, name, steps = condition.name(), condition.type_name(), _step_types(study, condition)
    is_load, elements = condition.KIND == "load", _section_elements(study)
    if study.kind == "topopt":
        return [f"{label}: a topology optimization does not take it. Change its type."]
    if condition.kind in HEAT_LOADS if is_load else name == "Fixed Temperature":
        if THERMAL_ANALYSES.isdisjoint(steps):
            return [f"{label}: heat needs a heat transfer or thermo-mechanical analysis. Change the analysis type."]
    elif steps == ["Heat Transfer"] or (steps == ["Modal"] and is_load):
        return []  # Nobody expects a force to change a temperature or a frequency.
    if elements and (condition.kind not in SECTION_LOADS[elements] if is_load else name not in _ELEMENT_SUPPORTS[elements]):
        family = elements if elements == "2D" else elements.lower()
        return [f"{label}: {family} elements do not take it. Change its type."]
    if name == "Shell Edge Load":
        return [f"{label}: it needs shell elements. Change its type."]
    if name == "Submodel":
        return [f"{label}: a submodel boundary needs the analysis type Submodel."]
    if name == "Body Temperature":
        return [f"{label}: this analysis does not take a given temperature. Change the type of the load."]
    return [f"{label}: it has no effect in this analysis. Change its type or turn it off."]


def _step_types(study: Study, condition: Any = None) -> list[str]:
    """The step types of the analysis, or only those of the steps in which *condition* acts."""
    if study.kind != "fea":
        return ["Static"]
    analysis = str(study.solver.get_property("analysis_type") or "Static Structural")
    if analysis != "Multi-Step":
        return [step_type_of(analysis)]
    targets = {name.casefold() for name in parse_step_targets(
        condition.get_property("step_name") if condition is not None else "")}
    return [str(step.get("step_type") or "Static") for step in study.steps
            if not targets or str(step.get("name") or "").strip().casefold() in targets] or ["Static"]


def _section_elements(study: Study) -> str:
    """"Shell", "Beam", "Truss", "2D" or, for solid elements, nothing."""
    elements = str(study.mesh.get_property("mesh_type"))
    if study.is_plane:
        return "2D"
    return elements if elements in SECTION_MESH_TYPES else ""


def _support_acts(name: str, step: str) -> bool:
    if name == "Fixed Temperature":
        return step in THERMAL_ANALYSES
    if name == "Submodel":
        return step == "Submodel"
    return step != "Heat Transfer"
