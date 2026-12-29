# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Dimensions as design variables: the part gets new CAD dimensions or another section."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..settings import StudyError
from .mesh_check import MorphRejected
from .variables import DIMENSION_KINDS, PRIMITIVE_DIMENSIONS, part_dimensions, picked_faces, section_dimensions


def _placed_part_boxes(study: Any) -> dict[int, np.ndarray]:
    """Bounding boxes (2x3, mm) of the parts, keyed by part index."""
    from ..geometry import build_part_geometry

    boxes: dict[int, np.ndarray] = {}
    for index, part in enumerate(study.parts):
        box = build_part_geometry(part.geometry).val().BoundingBox()
        boxes[index] = np.array([[box.xmin, box.ymin, box.zmin], [box.xmax, box.ymax, box.zmax]], dtype=float)
    return boxes


def _keep_parts_in_contact(study: Any, before: Mapping[int, np.ndarray]) -> None:
    """Move parts so faces that touched before a resize still touch afterwards.

    Parts are placed at fixed coordinates, so growing one part along the stacking
    direction would otherwise overlap or detach its neighbor and break the bond.
    """
    after = _placed_part_boxes(study)
    indices = sorted(set(before) & set(after))
    if len(indices) < 2:
        return
    tolerance = max(float(study.solver.get_property("connection_tolerance_mm") or 0.0), 1e-3)
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        shifts = {index: 0.0 for index in indices}
        anchored: set[int] = set()
        for j in sorted(indices, key=lambda k: before[k][0, axis]):
            for i in indices:
                if i == j or i not in anchored:
                    continue
                gap = before[j][0, axis] - before[i][1, axis]
                overlap = all(
                    min(before[i][1, o], before[j][1, o]) - max(before[i][0, o], before[j][0, o]) > tolerance
                    for o in others
                )
                if abs(gap) <= tolerance and overlap:
                    shifts[j] = after[i][1, axis] + shifts[i] + gap - after[j][0, axis]
                    break
            anchored.add(j)
        for index, shift in shifts.items():
            if abs(shift) > 1e-9:
                geometry = study.parts[index].geometry
                name = f"translate_{'xyz'[axis]}"
                geometry.set_property(name, float(geometry.get_property(name) or 0.0) + shift, push_undo=False)


def dimension_value(study: Any, variable: Mapping[str, Any]) -> float:
    """Current value of the dimension that *variable* changes."""
    part, name = study.part(variable["part"] or None), variable["parameter"]
    dimensions = part_dimensions(study, part, variable["kind"])
    if name not in dimensions:
        raise StudyError(f"{variable['name']}: {part.name} has no dimension {name!r} that changes it.")
    return dimensions[name]


def apply_dimensions(study: Any, variables: Sequence[Mapping[str, Any]], values: Sequence[float]) -> None:
    """Set the dimensions of *study* and keep the parts of an assembly in contact."""
    before = _placed_part_boxes(study) if len(study.parts) > 1 else {}
    for variable, value in zip(variables, values):
        dimension_value(study, variable)
        part, name = study.part(variable["part"] or None), variable["parameter"]
        geometry = part.geometry
        if variable["kind"] == "section":
            section_dimensions(study, part)[0].set_property(name, float(value), push_undo=False)
        elif name in PRIMITIVE_DIMENSIONS.get(geometry.source, ()):
            geometry.set_property(name, float(value), push_undo=False)
        else:
            geometry.set_parameter(name, float(value))
    if before:
        _keep_parts_in_contact(study, before)


def adopt_dimensions(study: Any, best_variables: Sequence[Mapping[str, Any]]) -> int:
    """Set the best dimensions of a result; returns how many there are."""
    best = [variable for variable in best_variables if variable.get("kind") in DIMENSION_KINDS]
    if best:
        apply_dimensions(study, best, [variable["optimal"] for variable in best])
    return len(best)


def optimized_study(study: Any, report: Mapping[str, Any]) -> Any:
    """A copy of *study* with the best dimensions of its result."""
    from ..model import Study

    copy = Study.from_dict(study.to_dict(), study.project_dir)
    adopt_dimensions(copy, report.get("best_variables") or [])
    return copy


class PickedFaceCheck:
    """Finds picked faces whose number belongs to another face after a rebuild.

    The number of a face follows the order in which the CAD kernel builds the part. When a
    feature appears or disappears, the numbers of the other faces shift.
    """

    def __init__(self, study: Any, cache: Any, variables: Sequence[Mapping[str, Any]]):
        from ..selection import canonical_selector_type

        first = study.parts[0].name
        picks: dict[str, list[tuple[str, list[int]]]] = {}
        for selection in study.selections():
            method = canonical_selector_type(selection.get_property("selector_type"))
            numbers = {"Picked": selection.picked_indices(),
                       "Index": [int(selection.get_property("face_index") or 0)]}.get(method)
            if numbers and str(selection.get_property("entity_type")).title() == "Face":
                picks.setdefault(str(selection.get_property("part") or first), []).append((selection.name(), numbers))
        for variable in variables:
            if numbers := picked_faces(variable):
                picks.setdefault(variable["part"] or first, []).append((variable["name"], numbers))
        self._picks = picks
        self._before = {name: _face_marks(cache.shape(study.part(name))) for name in picks}

    def check(self, study: Any, cache: Any) -> None:
        for part, picks in self._picks.items():
            before, after = self._before[part], _face_marks(cache.shape(study.part(part)))
            if [mark[:2] for mark in before] == [mark[:2] for mark in after]:
                continue
            for name, numbers in picks:
                if any(number >= len(after) or not _same_face(before[number], after[number])
                       for number in numbers if number < len(before)):
                    raise MorphRejected(
                        f"{name}: the picked faces have other numbers on the rebuilt part, which has {len(after)} "
                        f"faces instead of {len(before)}. Select them by direction or coordinates instead.")


def _face_marks(shape: Any) -> list[tuple[str, int, np.ndarray]]:
    """Type, number of edges and relative position of every face."""
    faces = shape.faces().vals()
    box = shape.val().BoundingBox()
    low, span = np.array([box.xmin, box.ymin, box.zmin]), np.array([box.xlen, box.ylen, box.zlen])
    return [(face.geomType(), len(face.Edges()), (np.array(face.Center().toTuple()) - low) / np.maximum(span, 1e-9))
            for face in faces]


def _same_face(before: tuple[str, int, np.ndarray], after: tuple[str, int, np.ndarray]) -> bool:
    return before[:2] == after[:2] and float(np.abs(before[2] - after[2]).max()) < 0.25
