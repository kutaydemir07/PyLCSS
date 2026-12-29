# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""2D models: the mesh of a flat face, solved in plane stress, in plane strain or as a body of revolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pylcss.cae.solver_backends.element_faces import element_blocks
from pylcss.cae.solver_backends.plane_section import AXISYMMETRIC, PLANE_STRESS

from .acting_conditions import entities_for
from .meshing import VolumeSolidMesh
from .settings import StudyError, require_number
from .shell_mesh import second_order_shells

if TYPE_CHECKING:
    from .model import Part, Study
    from .shell_mesh import ShellSurfaceMesh

_FLAT = 1e-6  # of the size of the model
_SLICE = 0.2  # largest thickness of a solved plate, in lengths of the shortest element side
_CELLS = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8"}
# CalculiX has other procedures for these elements too, but a buckling mode leaves the plane, and
# nothing here has checked the rest.
PLANE_ANALYSES = frozenset({
    "Static Structural", "Static", "Modal", "Dynamic", "Heat Transfer",
    "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical",
})


def plane_mesh(mesh: ShellSurfaceMesh, model: str, part: Part) -> VolumeSolidMesh:
    """The 2D elements of a flat surface *mesh*. CalculiX needs their nodes counterclockwise in the XY plane."""
    mesh = second_order_shells(mesh)
    points = mesh.p.T
    size = float(np.ptp(points, axis=0).max())
    if float(np.ptp(points[:, 2])) > _FLAT * size:
        raise StudyError(f"{part.name}: a 2D model is a flat face in the XY plane. This geometry leaves the plane.")
    if model == AXISYMMETRIC and points[:, 0].min() < -_FLAT * size:
        raise StudyError(f"{part.name}: an axisymmetric model turns about the Y axis. Move its section to X ≥ 0.")
    blocks = [(_CELLS[cells.shape[1]], _counterclockwise(points, cells)) for _family, cells in element_blocks(mesh)]
    flat = np.column_stack((points[:, :2], np.zeros(len(points))))
    result = VolumeSolidMesh(flat, blocks, model_space=model)
    result.plane_thickness = 1.0 if model == AXISYMMETRIC else plane_thickness(part)
    result.solved_thickness = result.plane_thickness
    if model == PLANE_STRESS:
        shortest = min(np.linalg.norm(ends - np.roll(ends, 1, axis=1), axis=2).min()
                       for ends in (flat[cells[:, :3 if cells.shape[1] in (3, 6) else 4]] for _kind, cells in blocks))
        result.solved_thickness = min(result.plane_thickness, _SLICE * float(shortest))
    for name in ("geometry_selection_tolerance_mm", "enable_geometry_selection_cache", "quality_report"):
        if hasattr(mesh, name):
            setattr(result, name, getattr(mesh, name))
    return result


def _counterclockwise(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    corners = points[cells[:, :3 if cells.shape[1] in (3, 6) else 4], :2]
    ahead = np.roll(corners, -1, axis=1)
    clockwise = (corners[..., 0] * ahead[..., 1] - corners[..., 1] * ahead[..., 0]).sum(axis=1) < 0.0
    count = corners.shape[1]
    backwards = [0, *range(count - 1, 0, -1)]
    if cells.shape[1] > count:  # The midside node of an edge follows its two corners.
        backwards += [count + edge for edge in range(count - 1, -1, -1)]
    return np.where(clockwise[:, None], cells[:, backwards], cells)


def turned_in_plane(record: dict[str, Any], model: str) -> dict[str, Any]:
    """The *record* of a rotation: a body of revolution spins about its own axis, any other section about a point."""
    if model == AXISYMMETRIC:
        return {**record, "axis": [0.0, 1.0, 0.0], "origin": [0.0, 0.0, 0.0]}
    return {**record, "axis": [0.0, 0.0, 1.0], "origin": [*record["origin"][:2], 0.0]}


def plane_thickness(part: Part) -> float:
    thickness = require_number(part.section.get_property("shell_thickness"), "Thickness", minimum=0.0)
    if thickness == 0.0:
        raise StudyError("Enter the thickness of the 2D model.")
    return thickness


def plane_issues(study: Study, supports: list[Any], loads: list[Any]) -> list[str]:
    """What a 2D model cannot have."""
    model, issues = study.mesh.get_property("mesh_type"), []
    if study.solver.procedures() - PLANE_ANALYSES:
        issues.append("Analysis: a 2D model has static, modal, dynamic, heat transfer and thermo-mechanical analyses.")
    for part in study.parts:
        if model != AXISYMMETRIC:
            try:
                plane_thickness(part)
            except StudyError as exc:
                issues.append(f"{part.name}: {exc}")
    for condition in (*supports, *loads):
        chosen = condition.selection
        if condition.needs_selection() and not chosen.is_condition() and chosen.entity() not in entities_for(study, condition):
            issues.append(f"{condition.name()}: select edges of the 2D model.")
    for load in loads:
        issues += _direction_issues(load, axisymmetric=model == AXISYMMETRIC)
    return issues


def _direction_issues(load: Any, *, axisymmetric: bool) -> list[str]:
    """Loads that leave the plane, which CalculiX ignores without a word."""
    name = load.name()
    if load.load_type == "Gravity":
        if str(load.get_property("gravity_direction"))[-1] not in ("Y" if axisymmetric else "XY"):
            return [f"{name}: gravity acts along Y in an axisymmetric model." if axisymmetric
                    else f"{name}: gravity acts along X or Y in a 2D model."]
    elif load.load_type in ("Force", "Body Force") and load.value_issue() is None:
        vector = np.asarray(load.solver_values().get("vector", (0.0, 0.0, 0.0)), dtype=float)
        if abs(vector[2]) > 1e-9 * np.linalg.norm(vector):
            return [f"{name}: a force along Z has no effect in a 2D model."]
    return []


__all__ = ["PLANE_ANALYSES", "plane_issues", "plane_mesh", "turned_in_plane"]
