# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""New design variables, and those that suit the parts of a study."""

from __future__ import annotations

from typing import Any, Collection

import numpy as np

from .variables import (
    DIMENSION_KINDS,
    dimension_label,
    is_length,
    normalize_design_variable,
    part_dimensions,
    section_dimensions,
)

_ENDS = (("Front (+X)", "Back (-X)"), ("Right (+Y)", "Left (-Y)"), ("Top (+Z)", "Bottom (-Z)"))


def _part_solid(part: Any, shapes: dict[str, Any]) -> Any:
    """The part's CAD solid (cached in *shapes*)."""
    if part.name not in shapes:
        from ..geometry import build_part_geometry

        shapes[part.name] = build_part_geometry(part.geometry).val()
    return shapes[part.name]


def _part_anchor_faces(study: Any, part: Any, shapes: dict[str, Any]) -> list[list[Any]]:
    """Faces of *part* that tie it to the rest of the model, one list per support, load and neighbor.

    Sizing may resize these faces in place but must not move them apart or push them.
    """
    solid = _part_solid(part, shapes)
    groups: list[list[Any]] = []
    first = study.parts[0].name if study.parts else ""
    for condition in [*study.supports, *study.loads]:
        selection = getattr(condition, "selection", None)
        if selection is None or selection.is_condition():
            continue
        if str(selection.get_property("part") or first) != part.name:
            continue
        if not (selection.get_property("selector_type") != "Picked" or selection.picked_indices()):
            continue
        faces = [f for f in selection.resolve(solid)["entities"] if f.ShapeType() == "Face"]
        if faces:
            groups.append(faces)
    box = solid.BoundingBox()
    for other in study.parts:
        if other is part:
            continue
        other_solid = _part_solid(other, shapes)
        ob = other_solid.BoundingBox()
        if not _boxes_touch(box, ob):
            continue
        touching = [
            face for face in solid.Faces()
            if _boxes_touch(face.BoundingBox(), ob) and _face_lies_on(face, other_solid)
        ]
        if touching:
            groups.append(touching)
    return groups


def _boxes_touch(a: Any, b: Any, gap: float = 0.1) -> bool:
    return not (a.xmin > b.xmax + gap or a.xmax < b.xmin - gap or a.ymin > b.ymax + gap
                or a.ymax < b.ymin - gap or a.zmin > b.zmax + gap or a.zmax < b.zmin - gap)


def _face_lies_on(face: Any, other: Any, tolerance: float = 0.05) -> bool:
    """Whether part of *face* lies on *other* (shared area, not just a shared edge)."""
    import cadquery as cq

    if face.distance(other) > tolerance:
        return False
    vertices, triangles = face.tessellate(0.5, 0.5)
    corners = np.array([v.toTuple() for v in vertices], dtype=float)[np.asarray(triangles, dtype=int)]
    centroids = corners.mean(axis=1)
    picks = centroids[np.linspace(0, len(centroids) - 1, min(len(centroids), 16)).astype(int)]
    on = sum(cq.Vertex.makeVertex(*point).distance(other) <= tolerance for point in picks)
    return on >= max(1, 0.15 * len(picks))


def _variable(study: Any, part: Any, label: str, low: float, high: float, **settings: Any) -> dict[str, Any]:
    name = f"{part.name}: {label}" if len(study.parts) > 1 else label
    return normalize_design_variable(
        {"name": name, "part": part.name, "min": _rounded(low), "max": _rounded(high), **settings})


def _rounded(value: float) -> float:
    return float(f"{value:.3g}")


def dimension_range(value: float, length: bool) -> tuple[float, float]:
    """Range to search for a dimension with the current *value*; a *length* cannot be negative."""
    if value == 0.0:
        return (0.0 if length else -10.0), 10.0
    low, high = sorted((0.7 * value, 1.5 * value))
    return _rounded(low), _rounded(high)


def _dimensions(study: Any, part: Any, kind: str) -> list[dict[str, Any]]:
    return [
        _variable(study, part, dimension_label(part, kind, name), *dimension_range(value, is_length(part, kind)),
                  kind=kind, parameter=name)
        for name, value in sorted(part_dimensions(study, part, kind).items())
        if value > 0.0 or not is_length(part, kind)  # a zero leaves out a radius or takes the thickness of the geometry
    ]


def _sizes_of_a_solid(study: Any, part: Any, shapes: dict[str, Any]) -> list[dict[str, Any]]:
    """Thickness or cross-section of a part without dimensions, such as a STEP file.

    A plate (one side well below the others) gets a thickness, unless a support, load or
    neighbor lies on its broad faces, which the offset would push. A long plate gets a taper
    toward both ends as well. A bar (one side well above the others) gets a scale of its cross-section,
    unless its supports, loads and neighbors sit at different places of the section, which the
    scale would move apart. For other forms the user picks faces.
    """
    solid = _part_solid(part, shapes)
    box = solid.BoundingBox()
    extent = np.array([box.xlen, box.ylen, box.zlen])
    thin, middle, long_ = (int(i) for i in np.argsort(extent))
    anchors = _part_anchor_faces(study, part, shapes)
    if extent[thin] <= 0.6 * extent[middle]:
        if any(face.geomType() == "PLANE" and abs(face.normalAt().toTuple()[thin]) > 0.9
               for faces in anchors for face in faces):
            return []
        axis, wall = "XYZ"[thin], extent[thin]
        found = [_variable(study, part, f"Thickness (±{axis})", -0.2 * wall, 0.5 * wall,
                           kind="face_offset", direction=f"±{axis} (Symmetric)")]
        if extent[long_] >= 1.5 * extent[middle]:
            found += [_variable(study, part, f"Thickness at the {end[-3:-1]} end", -0.2 * wall, 0.45 * wall,
                                kind="ffd_axis", axes=axis, ffd_region=end) for end in _ENDS[long_]]
        return found
    if extent[long_] >= 1.3 * extent[middle]:
        section = sorted((thin, middle))
        centers = []
        for faces in anchors:
            areas = np.array([face.Area() for face in faces])
            centers.append(areas @ np.array([face.Center().toTuple() for face in faces]) / areas.sum())
        spread = np.ptp(np.array(centers)[:, section], axis=0).max() if len(centers) > 1 else 0.0
        if spread <= 0.1 * extent[middle]:
            axes = "".join("XYZ"[axis] for axis in section)
            return [_variable(study, part, f"Cross-section ({axes})", 0.85, 1.3,
                              kind="region_scale", axes=axes, coupled=len(study.parts) > 1)]
    return []


def _shapes_of_a_solid(study: Any, part: Any, shapes: dict[str, Any]) -> list[dict[str, Any]]:
    """An offset that follows the stress, an even offset and a taper, scaled to the part."""
    box = _part_solid(part, shapes).BoundingBox()
    extent = np.array([box.xlen, box.ylen, box.zlen])
    thin, _middle, long_ = (int(i) for i in np.argsort(extent))
    wall, coupled = extent[thin], len(study.parts) > 1
    return [
        _variable(study, part, "Offset by stress", -0.1 * wall, 0.3 * wall, kind="free_shape", mode_index=0, coupled=coupled),
        _variable(study, part, "Uniform offset", -0.15 * wall, 0.15 * wall, kind="free_shape", mode_index=1),
        _variable(study, part, f"Thickness at the {_ENDS[long_][0][-3:-1]} end", -0.2 * wall, 0.3 * wall,
                  kind="ffd_axis", axes="XYZ"[thin], ffd_region=_ENDS[long_][0]),
    ]


def new_variable(study: Any, part: Any, kind: str, *, parameter: str = "", wall: float = 20.0, mode: int = 0,
                 taken: Collection[str] = ()) -> dict[str, Any]:
    """A variable of *kind* for *part*; *wall* is the smallest size of the part, *taken* are the names in use."""
    coupled = len(study.parts) > 1
    if kind in DIMENSION_KINDS:
        value = part_dimensions(study, part, kind)[parameter]
        variable = _variable(study, part, dimension_label(part, kind, parameter),
                             *dimension_range(value, is_length(part, kind)), kind=kind, parameter=parameter)
    elif kind == "region_scale":
        variable = _variable(study, part, "Scale", 0.85, 1.3, kind=kind, coupled=coupled)
    elif kind == "face_offset":
        variable = _variable(study, part, "Moved faces", -0.2 * wall, 0.2 * wall, kind=kind, direction="Outward Normal")
    elif kind == "ffd_axis":
        variable = _variable(study, part, "Taper", -0.2 * wall, 0.2 * wall, kind=kind)
    else:
        label = "Offset by stress" if mode == 0 else "Smooth pattern"
        variable = _variable(study, part, label, -0.1 * wall, (0.3 if mode == 0 else 0.1) * wall,
                             kind="free_shape", mode_index=mode, coupled=coupled and mode == 0)
    name, number = variable["name"], 2
    while variable["name"] in taken:
        variable["name"], number = f"{name} {number}", number + 1
    return variable


def auto_design_variables(study: Any) -> list[dict[str, Any]]:
    """Design variables for the parts of a shape or size optimization."""
    shapes: dict[str, Any] = {}
    variables: list[dict[str, Any]] = []
    for part in study.parts:
        if section_dimensions(study, part)[1]:
            variables += _dimensions(study, part, "section")
        elif study.kind == "shape_opt":
            variables += _shapes_of_a_solid(study, part, shapes)
        else:
            variables += _dimensions(study, part, "cad_param") or _sizes_of_a_solid(study, part, shapes)
    return variables
