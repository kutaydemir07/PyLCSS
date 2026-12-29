# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What keeps a topology optimization from running, as sentences that name what to change."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .conditions import FACE_ONLY_LOAD_TYPES, LOCAL_FRAME_SUPPORT_TYPES
from .fea_checks import is_positive


def topology_issues(study: Any, supports: list[Any], loads: list[Any]) -> list[str]:
    """The missing or wrong inputs; *supports* and *loads* are those that are not suppressed."""
    return [*_condition_issues(study, supports, loads), *_setting_issues(study)]


def _condition_issues(study: Any, supports: list[Any], loads: list[Any]) -> Iterator[str]:
    kinds = {support.type_name() for support in supports}
    if "Displacement" in kinds:
        yield "Topology optimization supports cannot prescribe a displacement."
    if kinds & set(LOCAL_FRAME_SUPPORT_TYPES):
        yield "Topology optimization has no roller / frictionless, cylindrical or elastic supports."
    gravity = [load for load in loads if load.load_type == "Gravity"]
    if gravity and len(gravity) == len(loads):
        # Bruyneel and Duysinx (2005)
        yield "Gravity: under its own weight alone the empty design is optimal. Add a force, pressure or moment."
    if gravity and study.solver.get_property("optimization_type") == "Lattice":
        yield "Lattice optimization does not support gravity loads."
    for condition in (*supports, *loads):
        if condition.needs_selection() and condition.selection.is_condition():
            yield (f"{condition.name()}: Topology optimization requires a CAD selection rule or picked geometry, "
                   "not a Mesh Condition.")
    for load in loads:
        if load.load_type in FACE_ONLY_LOAD_TYPES and load.selection.entity() != "Face":
            yield (f"{load.name()}: {load.load_type} must be applied to CAD faces "
                   f"(currently {load.selection.entity()}).")


def _setting_issues(study: Any) -> Iterator[str]:
    settings = study.solver
    limits_stress = (settings.get_property("design_goal") == "Minimum Mass Under Stress"
                     or bool(settings.get_property("stress_constraint")))
    material = study.parts[0].material if study.parts else None
    if settings.get_property("optimization_type") != "Lattice":
        if limits_stress and material is not None and not is_positive(material.get_property("yield_strength")):
            yield "Enter the yield strength in the material of the design space. The stress limit needs it."
        return
    if limits_stress:
        yield ("Lattice optimization does not support stress constraints. "
               "Turn the stress constraint off or set the optimization type to Topology.")
    try:
        low, high = (float(settings.get_property(f"lattice_{end}_density")) for end in ("min", "max"))
    except (TypeError, ValueError):
        yield "Enter the minimum and the maximum relative density of the lattice."
        return
    if not 0.0 < low < high < 1.0:
        yield "The minimum relative density of the lattice must be below the maximum."
        return

    from pylcss.cae.design_studio.topology_optimization.manufacturing.cell_material import lattice_law

    try:
        poisson = float(material.get_property("poissons_ratio") or 0.3) if material is not None else 0.3
        lattice_law(settings.get_property("lattice_type"), poisson, low, high)
    except (TypeError, ValueError) as error:
        yield str(error)
