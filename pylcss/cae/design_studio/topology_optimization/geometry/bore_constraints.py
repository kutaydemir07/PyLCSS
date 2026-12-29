# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Through holes of the part, which the lattice must keep open."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_IN, TopAbs_ON


def bore_clearance_field(axes, records, spacing) -> np.ndarray:
    """Level field of the bores, positive inside, with an allowance for flat triangles.

    A triangle of the contour lies in one sampling cell, so its edges are at most the cell diagonal
    D long. With the radius sqrt(R² + D²) even the middle of such an edge stays outside R, and the
    bore is never smaller than in the CAD model.
    """
    spacing = np.asarray(spacing, dtype=float)
    diagonal = float(np.linalg.norm(spacing))
    result = np.full(tuple(len(a) for a in axes), -np.inf, dtype=np.float32)
    for axis, origin, radius, lower, upper in records:
        axis, origin = np.asarray(axis), np.asarray(origin)
        # Plus the rounding of the coordinates in a binary STL file.
        coordinate = max(float(np.max(np.abs(a))) for a in axes)
        safety = max(1e-6, 8.*abs(float(np.spacing(np.float32(coordinate)))))
        effective = float(np.sqrt(radius*radius+diagonal*diagonal)+safety)
        for start in range(0, len(axes[0]), 16):
            stop = min(start+16, len(axes[0]))
            delta = (axes[0][start:stop, None, None]-origin[0],
                     axes[1][None, :, None]-origin[1], axes[2][None, None, :]-origin[2])
            height = sum(delta[i]*axis[i] for i in range(3))
            radial = np.sqrt(sum((delta[i]-height*axis[i])**2 for i in range(3)))
            level = np.minimum(effective-radial,
                (upper-lower)*.5+diagonal-np.abs(height-(upper+lower)*.5))
            np.maximum(result[start:stop], level, out=result[start:stop])
    return result


def source_bore_records(part: Any) -> list[tuple[np.ndarray, np.ndarray, float, float, float]]:
    """Axis, origin, radius, lower and upper end of the through holes of a CAD part.

    A wall of at least half a turn counts as a hole, which includes holes that are open at a side but
    not the short arcs of fillets. A blind hole is left out: its end must keep its material.
    """
    if isinstance(part, cq.Workplane):
        part = part.val()
    if not isinstance(part, cq.Shape):
        return []
    classifiers = [BRepClass3d_SolidClassifier(solid.wrapped) for solid in part.Solids()]

    def inside(point: np.ndarray) -> bool:
        for classifier in classifiers:
            classifier.Perform(gp_Pnt(*(float(value) for value in point)), 1e-8)
            if classifier.State() in (TopAbs_IN, TopAbs_ON):
                return True
        return False

    holes = []
    for axis, origin, radius, lower, upper in _hole_walls(part):
        margin = max(1e-5, radius * 1e-5, (upper - lower) * 1e-7)
        if not inside(origin + axis * (lower - margin)) and not inside(origin + axis * (upper + margin)):
            holes.append((axis, origin, radius, lower, upper))
    return holes


def _hole_walls(part: cq.Shape) -> Iterator[tuple[np.ndarray, np.ndarray, float, float, float]]:
    """The cylindrical faces that turn inward and cover at least half a turn."""
    for face in part.Faces():
        if face.geomType() != "CYLINDER":
            continue
        surface = BRepAdaptor_Surface(face.wrapped)
        first, last = surface.FirstUParameter(), surface.LastUParameter()
        if last - first < np.pi - 1e-6:
            continue
        cylinder = surface.Cylinder()
        axis = np.asarray(cq.Vector(cylinder.Axis().Direction()).toTuple())
        location = np.asarray(cq.Vector(cylinder.Location()).toTuple())
        ends = surface.FirstVParameter(), surface.LastVParameter()
        point = cq.Vector(surface.Value(0.5 * (first + last), 0.5 * sum(ends)))
        outward = np.asarray(point.toTuple()) - location
        outward -= (outward @ axis) * axis
        if np.asarray(face.normalAt(point).toTuple()) @ outward >= 0:
            continue
        heights = [np.asarray(cq.Vector(surface.Value(first, end)).toTuple()) @ axis for end in ends]
        origin = location - (location @ axis) * axis
        yield axis, origin, float(cylinder.Radius()), float(min(heights)), float(max(heights))
