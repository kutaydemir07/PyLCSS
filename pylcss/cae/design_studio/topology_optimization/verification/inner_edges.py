# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The sharp inner edges of a CAD body, where the elastic stress has no limit.

A mesh cannot tell them from small fillets, because its faces turn at both. In the CAD body, the faces of a fillet
have common tangent planes with their neighbors.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Turn of the surface in degrees from which an edge of the body counts as sharp. The smooth faces of a design meet
#: within a few degrees.
SHARP_TURN = 20.0
#: Every edge is looked at in this many places.
_PIECES = 8


def sharp_inner_edges(shape: Any) -> np.ndarray:
    """Straight pieces [piece, end, xyz] along the inner edges at which the surface turns by more than SHARP_TURN."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    faces_of = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, faces_of)
    pieces = []
    for number in range(1, faces_of.Extent() + 1):
        edge, faces = TopoDS.Edge_s(faces_of.FindKey(number)), list(faces_of.FindFromIndex(number))
        if len(faces) != 2 or faces[0].IsSame(faces[1]) or BRep_Tool.Degenerated_s(edge):
            continue
        first, second = (TopoDS.Face_s(face) for face in faces)
        curve = BRepAdaptor_Curve(edge)
        ends = np.linspace(curve.FirstParameter(), curve.LastParameter(), _PIECES + 1)
        for start, end in zip(ends[:-1], ends[1:]):
            middle = 0.5 * (start + end)
            normal, other = _normal(first, edge, middle), _normal(second, edge, middle)
            if normal is None or other is None or normal @ other > np.cos(np.radians(SHARP_TURN)):
                continue
            # At an inner edge, the first face goes to the outer side of the second one.
            if np.cross(normal, _direction(first, edge, curve, middle)) @ other > 0.0:
                pieces.append([_xyz(curve.Value(start)), _xyz(curve.Value(end))])
    return np.array(pieces, dtype=float).reshape(-1, 2, 3)


def _xyz(point: Any) -> tuple[float, float, float]:
    return point.X(), point.Y(), point.Z()


def _normal(face: Any, edge: Any, place: float) -> np.ndarray | None:
    """The outer normal of *face* at a *place* of its *edge*, or None where the face has no tangent plane."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.TopAbs import TopAbs_REVERSED

    uv = BRepAdaptor_Curve2d(edge, face).Value(place)
    surface = BRepLProp_SLProps(BRepAdaptor_Surface(face), uv.X(), uv.Y(), 1, 1e-9)
    if not surface.IsNormalDefined():
        return None
    return np.array(_xyz(surface.Normal())) * (-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)


def _direction(face: Any, edge: Any, curve: Any, place: float) -> np.ndarray:
    """The direction of the *curve* of an *edge* with the material of *face* on its left, seen from outside."""
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer

    point, along = gp_Pnt(), gp_Vec()
    curve.D1(place, point, along)
    edges = TopExp_Explorer(face, TopAbs_EDGE)
    while not edges.Current().IsSame(edge):
        edges.Next()
    # The curve itself always follows the parameter, whatever the orientation of its edge.
    return np.array(_xyz(along)) * (-1.0 if edges.Current().Orientation() == TopAbs_REVERSED else 1.0)


__all__ = ["SHARP_TURN", "sharp_inner_edges"]
