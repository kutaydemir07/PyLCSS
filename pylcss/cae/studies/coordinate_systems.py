# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Named coordinate systems of a study, applied to materials, supports and loads.

A system has an origin and two points: P1 on its X axis and P2 in its XY
plane. The axis of a cylindrical system is the Z axis these points give, and
its directions are radial, tangential and axial.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.coordinate_axes import csys_basis, study_csys

from .conditions import LOCAL_FRAME_SUPPORT_TYPES
from .elasticity import DIRECTIONAL_ELASTICITY_MODELS
from .settings import StudyError

# Records whose "vector" turns with the coordinate system.
_VECTOR_LOADS = {"force", "bearing_load", "moment", "shell_edge_load", "body_force"}
_SCALAR_LOADS = {
    "pressure", "bolt_pretension", "body_temperature", "heat_generation", "heat_flux",
    "concentrated_heat_flux", "convection", "radiation",
}
# Supports that hold the same directions in every coordinate system.
_ISOTROPIC_SUPPORTS = {"Fixed", "Pinned", "Fixed Temperature", "Submodel"}


def coordinate_system(study: Any, name: str, owner: str) -> dict[str, Any]:
    """The coordinate system *name* of the study, with its axes as unit vectors."""
    entries = getattr(study, "coordinate_systems", None) or []
    for entry in entries:
        if str(entry.get("name") or "").strip().casefold() == name.casefold():
            try:
                return study_csys(entry)
            except SolverBackendError as exc:
                raise StudyError(f"{owner}: {exc}") from exc
    known = ", ".join(repr(str(entry.get("name"))) for entry in entries) or "none"
    raise StudyError(f"{owner}: coordinate system {name!r} does not exist (defined: {known}).")


def system_basis(entry: dict[str, Any]) -> np.ndarray:
    """The axes of a stored system as columns; the first two of a cylindrical one are an example."""
    return csys_basis(study_csys(entry))


def set_system(entry: dict[str, Any], *, origin: Any, axes: Sequence[Any]) -> None:
    """Store the origin, and the X and Y axis or the axis of a cylindrical system, given as vectors."""
    origin = np.asarray(origin, dtype=float)
    if len(axes) == 1:
        entry["axis"] = [float(value) for value in axes[0]]
        axes = [np.subtract(entry[point], entry["origin"]) for point in ("p1", "p2")]
    entry["p1"], entry["p2"] = ((origin + np.asarray(axis, dtype=float)).tolist() for axis in axes)
    entry["origin"] = origin.tolist()


def face_system(face: Any) -> dict[str, Any]:
    """Origin and axes on a CAD face: about the axis of a round one, else along its normal."""
    kind, centre = face.geomType(), np.array(face.Center().toTuple())
    if kind in ("CYLINDER", "CONE"):
        surface = face._geomAdaptor()
        axis = (surface.Cylinder() if kind == "CYLINDER" else surface.Cone()).Axis()
        direction = np.array([getattr(axis.Direction(), name)() for name in "XYZ"])
        # Along the global axis that it lies closest to, not against it.
        direction = np.round(direction * np.sign(direction[np.argmax(np.abs(direction))]), 12) + 0.0
        start = np.array([getattr(axis.Location(), name)() for name in "XYZ"])
        return {"kind": "Cylindrical", "origin": start + ((centre - start) @ direction) * direction,
                "axes": [direction]}
    normal = np.array(face.normalAt(face.Center()).toTuple())
    # The X axis is the global axis that lies closest to the face.
    x = np.eye(3)[np.argmin(np.abs(np.round(normal, 9)))]
    x = x - (x @ normal) * normal
    x /= np.linalg.norm(x)
    return {"kind": "Cartesian", "origin": centre,
            "axes": [np.round(axis, 12) + 0.0 for axis in (x, np.cross(normal, x))]}


def system_users(study: Any, name: str) -> list[str]:
    """Names of the supports, loads and parts that use a system."""
    return [
        *(item.name() for item in [*study.supports, *study.loads] if item.get_property("csys_name") == name),
        *(part.name for part in study.parts
          if part.material.get_property("orientation_csys") == name
          or any(ply.get("orientation") == name for ply in part.section.get_property("composite_plies") or [])),
    ]


def rename_system(study: Any, old: str, new: str) -> None:
    """Give a system another name, also where materials, plies, supports and loads name it."""
    for entry in study.coordinate_systems:
        if entry["name"] == old:
            entry["name"] = new
    named = [(item, "csys_name") for item in [*study.supports, *study.loads]]
    named += [(part.material, "orientation_csys") for part in study.parts]
    for block, key in named:
        if block.get_property(key) == old:
            block.set_property(key, new)
    for part in study.parts:
        plies = part.section.get_property("composite_plies") or []
        if any(ply.get("orientation") == old for ply in plies):
            part.section.set_property("composite_plies", [
                {**ply, "orientation": new} if ply.get("orientation") == old else ply for ply in plies])


def takes_axes(study: Any, condition: Any) -> bool:
    """Whether the values of a support or load are components along axes that can be chosen."""
    if condition.KIND == "support":
        directed = condition.type_name() not in {*_ISOTROPIC_SUPPORTS, *LOCAL_FRAME_SUPPORT_TYPES}
        return directed and not study.has_sections
    if _by_face_normal(condition):
        return False
    return condition.kind in _VECTOR_LOADS


def takes_angles(condition: Any) -> bool:
    """Whether the axes of a support or load can also be turned by angles."""
    if condition.KIND == "support":
        return condition.type_name() == "Displacement"
    return condition.load_type in {"Force", "Bearing Load", "Moment"} and not _by_magnitude(condition)


def _by_magnitude(load: Any) -> bool:
    return load.load_type == "Force" and load.get_property("force_definition") == "Magnitude and Direction"


def _by_face_normal(load: Any) -> bool:
    return _by_magnitude(load) and "Normal" in str(load.get_property("force_direction"))


def _is_global(csys: dict[str, Any]) -> bool:
    return csys["type"] == "Rectangular" and np.allclose(csys_basis(csys), np.eye(3), rtol=0.0, atol=1e-12)


def apply_to_load(study: Any, load: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Turn the components of a load payload from its coordinate system to global axes."""
    name = str(record.get("csys_name") or "").strip()
    if not name:
        return record
    label = load.name()
    csys = coordinate_system(study, name, label)
    kind = load.kind
    if kind in _SCALAR_LOADS or _is_global(csys):
        return record
    if kind not in _VECTOR_LOADS:
        raise StudyError(
            f"{label}: a {load.load_type} load is defined in global axes. Clear its coordinate system {name!r}."
        )
    if _by_face_normal(load):
        return record
    if takes_angles(load) and load.get_property("vector_frame") == "Rotated Cartesian":
        raise StudyError(
            f"{label}: choose either the coordinate system {name!r} or the Rotated Cartesian frame, not both."
        )
    vector = np.asarray(record["vector"], dtype=float)
    if csys["type"] == "Cylindrical" and np.any(np.abs(vector[:2]) > 1e-12 * np.linalg.norm(vector)):
        raise StudyError(
            f"{label}: only the axial (third) component of a load can be given in the cylindrical system "
            f"{name!r}; the radial and tangential directions change along the selection. Use a pressure, "
            "a moment about the axis, or a Cartesian system."
        )
    turned = (csys_basis(csys) @ vector).tolist()
    return {**record, "vector": turned}


def apply_to_support(study: Any, support: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Give a support payload the local axes of its coordinate system."""
    name = str(record.get("csys_name") or "").strip()
    if not name:
        return record
    label = support.name()
    csys = coordinate_system(study, name, label)
    kind = support.type_name()
    if kind in _ISOTROPIC_SUPPORTS or _is_global(csys):
        return record
    if kind in LOCAL_FRAME_SUPPORT_TYPES:
        raise StudyError(
            f"{label}: a {kind} support takes its directions from the selected face. "
            f"Clear its coordinate system {name!r}."
        )
    if record.get("cartesian_axes") is not None:
        raise StudyError(
            f"{label}: choose either the coordinate system {name!r} or the Rotated Cartesian frame, not both."
        )
    if not study.uses_calculix or study.has_sections:
        if study.kind == "fea":
            raise StudyError(
                f"{label}: supports of shells and beams act along the global axes. "
                f"Clear the coordinate system {name!r}."
            )
        raise StudyError(
            f"{label}: supports of a {study.title} study act along the global axes. "
            f"Clear the coordinate system {name!r}."
        )
    if csys["type"] == "Cylindrical":
        origin = np.asarray(csys["origin"], dtype=float)
        axes = [origin.tolist(), (origin + 100.0 * np.asarray(csys["axis"], dtype=float)).tolist()]
        return {**record, "cylindrical_axes": axes}
    return {**record, "cartesian_axes": csys_basis(csys).T[:2].tolist()}


def _orientation(csys: dict[str, Any]) -> dict[str, Any]:
    if csys["type"] == "Cylindrical":
        origin = np.asarray(csys["origin"], dtype=float)
        return {"system": "CYLINDRICAL", "axis_a": origin.tolist(),
                "axis_b": (origin + 100.0 * np.asarray(csys["axis"], dtype=float)).tolist()}
    basis = csys_basis(csys)
    return {"system": "RECTANGULAR", "axis_a": basis[:, 0].tolist(), "axis_b": basis[:, 1].tolist()}


def structural_material(study: Any, part: Any) -> dict[str, Any]:
    """Structural material payload of *part* with its material directions.

    ``orientation`` holds the axes of a direction-dependent material, and
    ``ply_orientations`` those of the systems its shell plies name.
    """
    payload = part.material.structural_payload()
    label = f"{part.name} material"
    name = str(payload.get("orientation_csys") or "").strip()
    directional = (
        payload.get("elasticity_model") in DIRECTIONAL_ELASTICITY_MODELS
        or str(payload.get("failure_criterion") or "").endswith("(Composite)")
    )
    if name and directional:
        csys = coordinate_system(study, name, label)
        if not _is_global(csys):
            payload["orientation"] = _orientation(csys)
    if study.has_sections:
        plies = part.section.get_property("composite_plies") or []
        names = {str(ply.get("orientation") or "").strip() for ply in plies} - {""}
        if names:
            payload["ply_orientations"] = {
                ply: _orientation(coordinate_system(study, ply, f"{part.name} ply")) for ply in sorted(names)
            }
    return payload


def coordinate_system_issues(study: Any, supports: list[Any], loads: list[Any]) -> list[str]:
    """Problems of the coordinate systems that conditions and materials name."""
    issues = []
    for apply, items in ((apply_to_support, supports), (apply_to_load, loads)):
        for item in items:
            name = str(item.get_property("csys_name") or "").strip()
            if name and item.value_issue() is None:
                try:
                    apply(study, item, {"csys_name": name, **item.solver_values()})
                except StudyError as exc:
                    issues.append(str(exc))
    for part in study.parts:
        name = str(part.material.get_property("orientation_csys") or "").strip()
        if name and part.material.get_property("elasticity_model") in DIRECTIONAL_ELASTICITY_MODELS:
            try:
                coordinate_system(study, name, f"{part.name} material")
            except StudyError as exc:
                issues.append(str(exc))
    return issues
