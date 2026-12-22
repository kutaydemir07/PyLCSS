# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""CAE projects: the studies of one product, kept together.

A project file lists study files; every study stays its own ``.study`` file,
so MDAO models and scripts keep addressing a study by its path. Deriving a
study copies the parts, materials, supports and loads of an existing one into
a study of another type, the way a topology optimization is followed by an
FEA of the same part.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .model import STUDY_KINDS, STUDY_SHORT_NAMES, Study
from .settings import StudyError
from .solvers import CONTACT_OPTION_NAMES

PROJECT_FORMAT = "pylcss-cae-project"
PROJECT_VERSION = 1
PROJECT_SUFFIX = ".caeproj"
PROJECT_FILE_FILTER = "PyLCSS CAE Projects (*.caeproj);;All Files (*)"
OPEN_FILE_FILTER = (
    "PyLCSS Studies and Projects (*.study *.caeproj);;PyLCSS Studies (*.study);;"
    "PyLCSS CAE Projects (*.caeproj);;All Files (*)"
)
# Load types the topology optimizer applies.
TOPOPT_LOAD_TYPES = ("Force", "Pressure", "Bearing Load")


def save_project(path: str | Path, name: str, study_paths: list[str | Path]) -> Path:
    """Write a project file listing *study_paths*, stored relative to it."""
    target = Path(path)
    if target.suffix.lower() != PROJECT_SUFFIX:
        target = target.with_suffix(PROJECT_SUFFIX)
    folder = target.resolve().parent
    studies = []
    for study_path in study_paths:
        resolved = Path(study_path).resolve()
        try:
            studies.append(Path(os.path.relpath(resolved, folder)).as_posix())
        except ValueError:  # another drive on Windows
            studies.append(resolved.as_posix())
    data = {"format": PROJECT_FORMAT, "version": PROJECT_VERSION, "name": name, "studies": studies}
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def read_project(path: str | Path) -> tuple[str, list[Path]]:
    """Return the project name and the absolute paths of its studies."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StudyError(f"{source.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != PROJECT_FORMAT:
        raise StudyError(f"{source.name} is not a PyLCSS CAE project.")
    if int(data.get("version") or 0) > PROJECT_VERSION:
        raise StudyError(f"{source.name} was saved by a newer PyLCSS; update PyLCSS.")
    folder = source.resolve().parent
    studies = [(folder / str(item)).resolve() for item in data.get("studies") or []]
    return str(data.get("name") or source.stem), studies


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
    if study.kind in {"fea", "shape_opt", "size_opt"} and study.load_cases:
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
            auto_vars = auto_design_variables(study)
            study.solver.set_property("design_variables", auto_vars, push_undo=False)
            if len(auto_vars) > 4:
                current_budget = int(study.solver.get_property("budget") or 24)
                study.solver.set_property("budget", max(current_budget, 5 * len(auto_vars)), push_undo=False)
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
                "Using volume-weighted P99.5 stress for the bonded multi-part assembly so a single "
                "sharp tie-edge node does not dominate sizing; switch to Maximum nodal von Mises in "
                "Objective and Limits if you want every node bounded."
            )
    return study, notes


__all__ = [
    "OPEN_FILE_FILTER",
    "PROJECT_FILE_FILTER",
    "PROJECT_FORMAT",
    "PROJECT_SUFFIX",
    "derive_study",
    "read_project",
    "save_project",
]
