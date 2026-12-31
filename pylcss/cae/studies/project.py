# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Studies made from other studies of a project.

Deriving a study copies the parts, materials, supports and loads of an existing one
into a study of another type, the way a topology optimization is followed by an FEA
of the same part.
"""

from __future__ import annotations

import logging

from .model import STUDY_KINDS, STUDY_SHORT_NAMES, Study
from .settings import StudyError
from .solvers import CONTACT_OPTION_NAMES
from .study_items import DESIGN_SPACE, OBSTACLE, PRESERVED

logger = logging.getLogger(__name__)

__all__ = ["derive_study"]

# Load types the topology optimizer applies.
TOPOPT_LOAD_TYPES = ("Force", "Pressure", "Bearing Load")


# Settings of a topology study that the designs of a generative study share
_SHARED_WITH_TOPOLOGY = (
    "voxel_mesh_quality", "voxel_size", "topology_minimum_solid_size_mm", "symmetry_axes", "non_design_enabled",
    "non_design_regions", "load_aggregation", "max_iter", "tol", "density_cutoff", "validation_displacement_limit_mm")


def _generative_settings(topology) -> dict:
    """The settings of a generative study with the goal and the limits of a topology study."""
    values = topology.to_dict()["settings"]
    settings = {name: values[name] for name in _SHARED_WITH_TOPOLOGY if name in values}
    get = topology.get_property
    if get("design_goal") != "Minimum Mass Under Stress":
        settings.update(goal="Maximize stiffness", mass_targets=f"{100.0 * float(get('volfrac')):g}")
    settings["validation_yield_safety_factor"] = get("validation_yield_safety_factor")
    methods = ["Unrestricted"]
    if get("extrusion_axis") != "None":
        methods, settings["cutting_axes"] = ["2-axis cutting"], [get("extrusion_axis")]
    if get("draw_direction") != "None":
        methods, settings["draw_directions"] = ["Casting"], [get("draw_direction")]
    settings["methods"] = methods
    return settings


def _keep_solid_bodies(source: Study, data: dict, notes: list[str]) -> None:
    """Leave out the obstacles, and put the design space first, because its material is that of the part."""
    parts = data.get("parts") or []
    obstacles = [part["name"] for part in parts if part.get("role") == OBSTACLE]
    kept = [part for part in parts if part["name"] not in obstacles]
    kept.sort(key=lambda part: part.get("role", DESIGN_SPACE) != DESIGN_SPACE)
    for part in kept:
        part.pop("role", None)
    data["parts"] = kept
    if obstacles:
        notes.append(f"Obstacles are no part of the model: left out {', '.join(obstacles)}.")


def derive_study(source: Study, kind: str, name: str | None = None) -> tuple[Study, list[str]]:
    """A new *kind* study with the parts and conditions of *source*.

    Solver settings start from the defaults of the new type. Returns the study
    and notes on what could not be carried over.
    """
    if kind not in STUDY_KINDS:
        raise StudyError(f"Unknown study type {kind!r}.")
    target = Study(kind)
    data = source.to_dict()
    data["kind"] = kind
    data["name"] = name or f"{source.name} ({STUDY_SHORT_NAMES[kind]})"
    data["description"] = f"Created from the {source.title} study {source.name}."
    for key in ("solver", "info"):
        data.pop(key, None)
    # Mesh settings are tuned to one solver (a crash shell mesh is no FEA mesh),
    # except FEA, Shape Optimization, and Size Optimization share the same tetrahedral mesh.
    shared_tet_mesh = {kind, source.kind} <= {"fea", "shape_opt", "size_opt"}
    if kind != source.kind and not shared_tet_mesh:
        data.pop("mesh", None)
    notes: list[str] = []
    if source.kind == "generative" and kind != "generative":
        _keep_solid_bodies(source, data, notes)
    parts = data.get("parts") or []
    if target.single_part and len(parts) > 1:
        dropped = ", ".join(str(part.get("name")) for part in parts[1:])
        notes.append(f"{target.title} analyses one body: kept {parts[0].get('name')}, left out {dropped}.")
        data["parts"] = parts[:1]
    if not target.uses_supports and data.pop("supports", None):
        notes.append(f"{target.title} uses no supports; they were left out.")
    loads = data.get("loads") or []
    if not target.uses_loads:
        if data.pop("loads", None):
            notes.append(f"{target.title} uses no loads; they were left out.")
        data.pop("load_cases", None)
    elif kind == "generative":
        from .acting_conditions import load_types

        data["loads"] = [load for load in loads
                         if (load.get("settings") or {}).get("load_type", "Force") in load_types(target)]
        if len(data["loads"]) != len(loads):
            notes.append("Unsupported loads were left out. Check the load cases.")
        if source.kind == "generative":
            data["solver"] = source.solver.to_dict()["settings"]
        elif source.kind == "topopt":
            data["solver"] = _generative_settings(source.solver)
        if source.kind != "generative" and len(parts) > 1:
            for part in parts[1:]:
                part["role"] = PRESERVED
            notes.append(f"{parts[0].get('name')} is the design space and the other bodies are preserved. "
                         "Check the role of each body.")
    elif kind == "topopt":
        kept = [load for load in loads
                if str((load.get("settings") or {}).get("load_type") or "Force") in TOPOPT_LOAD_TYPES]
        if len(kept) < len(loads):
            notes.append("The optimizer applies forces, pressures and bearing loads; "
                         "gravity loads were left out.")
        data["loads"] = kept
        if data.pop("load_cases", None):
            notes.append("The optimizer applies every load together; the load cases were "
                         "dropped. Keep only the loads of the case to optimize for.")
    study = Study.from_dict(data, source.project_dir)
    if kind == "cfd" and source.kind != "cfd":
        # A part that was made to carry load usually stands in the flow.
        study.solver.set_property("region", "Space around the part", push_undo=False)
    elif source.kind == "cfd" and kind != "cfd":
        for part in study.parts:  # the part itself again, not the space inside it
            part.geometry.set_property("inner_space", False, push_undo=False)
    if (study.uses_calculix or kind == "generative") and study.load_cases:
        names = {load.name() for load in study.loads}
        for case in study.load_cases:
            case.loads = [load for load in case.loads if load in names]
    if shared_tet_mesh and kind != source.kind:
        for key in (
            "large_deflection",
            "assembly_connection",
            "connection_tolerance_mm",
            "contact_friction",
            "contact_stiffness",
            *CONTACT_OPTION_NAMES,
            "contact_pairs",
        ):
            val = source.solver.get_property(key)
            if val is not None:
                study.solver.set_property(key, val, push_undo=False)
    if study.kind in {"shape_opt", "size_opt"}:
        from .shape_optimization import auto_design_variables

        if not study.solver.design_variables():
            try:
                auto_vars = auto_design_variables(study)
            except StudyError as exc:
                # The study opens without variables; its outline names the part that does not build.
                logger.warning("No design variables proposed: %s", exc)
                auto_vars = []
            study.solver.set_property("design_variables", auto_vars, push_undo=False)
        if float(study.solver.get_property("stress_limit_mpa") or 0.0) <= 0.0:
            yields = [
                float(p.material.get_property("yield_strength") or 0.0)
                for p in study.parts
                if float(p.material.get_property("yield_strength") or 0.0) > 0.0
            ]
            if yields:
                # Default allowable stress at safety factor 1.5 (e.g. 250 MPa steel -> 166.7 MPa).
                study.solver.set_property(
                    "stress_limit_mpa", round(min(yields) / 1.5, 1), push_undo=False
                )
    return study, notes
