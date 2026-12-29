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

logger = logging.getLogger(__name__)

__all__ = ["derive_study"]

# Load types the topology optimizer applies.
TOPOPT_LOAD_TYPES = ("Force", "Pressure", "Bearing Load")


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
    if study.uses_calculix and study.load_cases:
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
            budget = max(int(study.solver.get_property("budget") or 0), 10 * len(auto_vars))
            study.solver.set_property("budget", budget, push_undo=False)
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
        if (
            len(study.parts) > 1
            and str(study.solver.get_property("assembly_connection") or "Automatic Bonded") == "Automatic Bonded"
            and str(study.solver.get_property("stress_metric") or "Peak Nodal") == "Peak Nodal"
        ):
            study.solver.set_property("stress_metric", "P99.5 (Robust)", push_undo=False)
            notes.append(
                "The stress limit uses the volume-weighted 99.5th percentile, because single "
                "nodes at the edge of a bonded contact have stress peaks. To limit every node, "
                "choose All nodes for the stress limit."
            )
    return study, notes
