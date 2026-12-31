# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The study file: JSON with the settings of every item that the study type uses.

    {"format": "pylcss-study", "version": 1, "kind": "fea", "name": ...,
     "parts": [{"name": ..., "geometry": {...}, "material": {...}}],
     "mesh": {...}, "supports": [...], "loads": [...], "impact": {...},
     "load_cases": [{"name": ..., "loads": [...]}], "solver": {...}}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .conditions import FlowBoundarySettings, LoadSettings, SupportSettings
from .crash_impact import ImpactSettings
from .meshing import CRASH_MESH_TYPES
from .selection import SelectionSettings
from .settings import StudyError
from .study_items import LoadCase, MeshControl, Part, condition_from_dict
from .time_curves import adopt_named_curves

if TYPE_CHECKING:
    from .model import Study
    from .study_result import StudyResult

STUDY_FORMAT = "pylcss-study"
STUDY_VERSION = 1
STUDY_SUFFIX = ".study"

# Lists of an FEA study that are saved as they are.
_FEA_LISTS = ("coordinate_systems", "steps", "keyword_edits")
# Parts of a model that earlier versions read from the file of a script. No page could make them.
_REMOVED_RECORDS = {
    "constraints": "Joints, couplings, springs and point masses",
    "initial_velocities": "Initial velocities",
}


# -- writing ----------------------------------------------------------------------
def study_to_dict(study: Study) -> dict[str, Any]:
    data: dict[str, Any] = {
        "format": STUDY_FORMAT,
        "version": STUDY_VERSION,
        "kind": study.kind,
        "name": study.name,
        "description": study.description,
        "parts": [part.to_dict() for part in study.parts],
        "solver": study.solver.to_dict()["settings"],
    }
    if study.uses_mesh:
        data["mesh"] = study.mesh.to_dict()["settings"]
        if study.mesh_controls:
            data["mesh_controls"] = [control.to_dict() for control in study.mesh_controls]
    if study.uses_supports:
        data["supports"] = [support.to_dict() for support in study.supports]
    if study.uses_boundaries:
        data["boundaries"] = [boundary.to_dict() for boundary in study.boundaries]
        if study.mesh_controls:
            data["mesh_controls"] = [control.to_dict() for control in study.mesh_controls]
    if study.uses_loads:
        data["loads"] = [load.to_dict() for load in study.loads]
    if study.impact is not None:
        data["impact"] = study.impact.to_dict()
    if study.info:
        data["info"] = dict(study.info)
    if study.selection_sets:
        data["selection_sets"] = {
            name: selection.to_dict()["settings"] for name, selection in study.selection_sets.items()}
    if study.load_cases:
        data["load_cases"] = [case.to_dict() for case in study.load_cases]
    for name in _FEA_LISTS:
        # The solver settings hold the steps of an FEA study.
        if getattr(study, name) and not (name == "steps" and study.solver.has_property("analysis_steps")):
            data[name] = list(getattr(study, name))
    return data


def write_study_file(
    study: Study, path: str | Path, *, result: StudyResult | None = None, active_case: str | None = None,
) -> Path:
    target = Path(path)
    if target.suffix.lower() != STUDY_SUFFIX:
        # with_suffix() would turn "plate_1.5mm" into "plate_1.study".
        target = target.with_name(target.name + STUDY_SUFFIX)
    data = study.to_dict()
    if result is not None:
        from .result_storage import encode_result

        if result.kind != study.kind:
            raise StudyError("The result belongs to a different study type.")
        data["result"] = encode_result(result, active_case)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    study.set_project_dir(str(target.resolve().parent))
    return target


# -- reading ----------------------------------------------------------------------
def read_study_file(path: str | Path) -> dict[str, Any]:
    """The JSON of a study file; no geometry is built."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StudyError(f"{source.name} is not valid JSON: {exc}") from exc
    check_study_data(data)
    return data


def check_study_data(data: Any) -> None:
    if not isinstance(data, dict) or data.get("format") != STUDY_FORMAT:
        raise StudyError("This file is not a PyLCSS study.")
    version = int(data.get("version") or 0)
    if version > STUDY_VERSION:
        raise StudyError(f"A newer PyLCSS saved this study (format {version}). Update PyLCSS to open it.")


def fill_study(study: Study, data: dict[str, Any]) -> None:
    """Set up an empty study of the right type. ``load_notes`` names what an older file changed."""
    study.description = str(data.get("description") or "")
    study.info = dict(data.get("info") or {})
    for item in data.get("parts") or []:
        part = Part.from_dict(item)
        study.parts.append(part)
        notes = part.material.migrate_saved_settings((item.get("material") or {}).get("settings") or {})
        if study.kind == "crash":
            study.load_notes.extend(f"{part.name}: {note}" for note in notes)
    _fill_mesh(study, data)
    for name, settings in (data.get("selection_sets") or {}).items():
        study.selection_sets[str(name)] = SelectionSettings(str(name), settings)
    study.supports = [condition_from_dict(SupportSettings, item) for item in data.get("supports") or []]
    study.loads = [condition_from_dict(LoadSettings, item) for item in data.get("loads") or []]
    study.boundaries = [condition_from_dict(FlowBoundarySettings, item) for item in data.get("boundaries") or []]
    if study.kind == "crash":
        impact = data.get("impact") or {}
        study.impact = condition_from_dict(ImpactSettings, impact)
        study.impact.migrate_saved_settings(impact.get("settings") or {})
    study.load_cases = [
        LoadCase.from_dict(item, number) for number, item in enumerate(data.get("load_cases") or [], start=1)]
    settings = dict(data.get("solver") or {})
    if study.kind == "generative":
        from .generative_design.legacy import migrate_design_settings

        migrate_design_settings(study, settings)
    study.solver.update(settings)
    migrate = getattr(study.solver, "migrate_saved_settings", None)
    if migrate is not None:
        study.load_notes.extend(migrate(settings) or [])
    for name in _FEA_LISTS:
        if isinstance(data.get(name), list):
            setattr(study, name, [dict(item) if isinstance(item, dict) else item for item in data[name]])
    _keep_added_keywords(study)
    _take_material_damping(study, data)
    _note_what_is_not_read(study, data)
    study.load_notes.extend(adopt_named_curves(study, data))


def _keep_added_keywords(study: Study) -> None:
    """Leave out what scripts of earlier versions did to the input file besides adding keywords."""
    from pylcss.cae.solver_backends.calculix_keywords import MODEL, STEP

    kept = [edit for edit in study.keyword_edits if edit.get("action") in (MODEL, STEP)]
    if len(kept) < len(study.keyword_edits):
        study.keyword_edits = kept
        study.load_notes.append("Keywords that a script replaced or switched off in the input file are written again.")


def _take_material_damping(study: Study, data: dict[str, Any]) -> None:
    """Earlier files held the Rayleigh factors in the materials; CalculiX took the last ones for all parts."""
    given = [settings for settings in (((item.get("material") or {}).get("settings") or {}) for item in data.get("parts") or [])
             if settings.get("damping_alpha") or settings.get("damping_beta")]
    if study.kind == "fea" and given and "Dynamic" in study.solver.procedures():
        study.solver.update({f"rayleigh_{name}": given[-1].get(f"damping_{name}") or 0.0 for name in ("alpha", "beta")})


def _fill_mesh(study: Study, data: dict[str, Any]) -> None:
    study.mesh.update(data.get("mesh") or {})
    if study.kind == "crash" and study.mesh.get_property("mesh_type") not in CRASH_MESH_TYPES:
        study.mesh.set_property("mesh_type", "Tet")
        study.load_notes.append("Crash studies use linear tetrahedra, so the element type is now linear.")
    study.mesh_controls = [MeshControl.from_dict(item) for item in [*_part_face_sizes(data), *(data.get("mesh_controls") or [])]]


def _part_face_sizes(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The face sizes of a file from before every size named its own faces.

    The mesh then held one size, and each part the faces that got it.
    """
    size = (data.get("mesh") or {}).get("refinement_size")
    if not size:
        return []
    return [{"name": f"Face sizing {part.get('name') or 'Part'}", "part": str(part.get("name") or "Part"),
             "size_mm": size, "selection": part["refinement_faces"]}
            for part in data.get("parts") or [] if part.get("refinement_faces")]


def _note_what_is_not_read(study: Study, data: dict[str, Any]) -> None:
    if data.get("unit_system") not in (None, "", "mm-t-s-MPa-N"):
        study.load_notes.append(
            f"The file names the unit system {data['unit_system']!r}, but its values are read in mm, t, s, MPa and N.")
    study.load_notes.extend(
        f"{what} were left out: this version does not calculate them, so the result differs."
        for name, what in _REMOVED_RECORDS.items() if data.get(name))
