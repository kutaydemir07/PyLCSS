# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Round the outer edges of a CAD part, so that they fit to the design inside it."""

from __future__ import annotations

from collections.abc import Sequence

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

# Smallest angle between the normals of two faces whose edge is rounded
EDGE_ANGLE = np.radians(35.0)
# Edges closer to a face that has to stay as it is than this many radii are not rounded.
DISTANCE_TO_SHARP = 1.2
# Rounds of building the fillets. In each, those that failed get half the radius, and then none.
ATTEMPTS = 8
# Largest share of the volume that the rounding may take
LARGEST_LOSS = 0.1


def with_round_edges(part: cq.Shape, sharp_faces: Sequence[cq.Face], radius: float,
                     end_axis: int | None = None) -> cq.Shape | None:
    """The *part* with fillets of this *radius* on its outer edges, or None if there are none.

    The *sharp_faces* and the mouths of holes stay as they are. So do the edges of the faces normal to
    *end_axis*, the two ends of an extruded design.
    """
    edges = _outer_edges(part, end_axis)
    if not edges:
        return None
    sharp = [face for face in sharp_faces if face.ShapeType() == "Face"]
    fillets = BRepFilletAPI_MakeFillet(part.wrapped)
    for edge in edges:
        # A fillet goes on along all edges that follow tangentially.
        if fillets.Contour(edge.wrapped) == 0:
            fillets.Add(radius, edge.wrapped)
    for contour in range(fillets.NbContours(), 0, -1):
        along = [cq.Edge(fillets.Edge(contour, number)) for number in range(1, fillets.NbEdges(contour) + 1)]
        if any(edge.distance(face) < DISTANCE_TO_SHARP * radius for face in sharp for edge in along):
            fillets.Remove(along[0].wrapped)
    for _ in range(ATTEMPTS):
        if fillets.NbContours() == 0:
            return None
        try:
            fillets.Build()
        except Exception:  # OpenCASCADE reports a failed fillet with several exception types.
            return None
        if fillets.IsDone():
            break
        failed = sorted((fillets.FaultyContour(number) for number in range(1, fillets.NbFaultyContours() + 1)),
                        reverse=True)
        if not failed:
            return None
        for contour in failed:
            first = fillets.Edge(contour, 1)
            if fillets.IsConstant(contour) and fillets.Radius(contour) > 0.75 * radius:
                fillets.SetRadius(0.5 * radius, contour, 1)
            else:
                fillets.Remove(first)
        fillets.Reset()
    else:
        return None
    # OpenCASCADE cannot read back the point records that the fillets leave at the vertices, so a result with
    # this part could not leave the process of its job. A copy does not have them.
    result = cq.Shape.cast(fillets.Shape()).copy()
    before, after = part.Volume(), result.Volume()
    return result if result.isValid() and (1.0 - LARGEST_LOSS) * before < after < before else None


def _outer_edges(part: cq.Shape, end_axis: int | None) -> list[cq.Edge]:
    """The convex edges of the part, without the mouths of holes."""
    faces_of = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(part.wrapped, TopAbs_EDGE, TopAbs_FACE, faces_of)
    result = []
    for number in range(1, faces_of.Extent() + 1):
        edge = cq.Edge(TopoDS.Edge_s(faces_of.FindKey(number)))
        faces = [cq.Face(TopoDS.Face_s(face)) for face in faces_of.FindFromIndex(number)]
        if len(faces) != 2 or faces[0].isSame(faces[1]):
            continue
        middle = edge.positionAt(0.5)
        normals = [face.normalAt(middle) for face in faces]
        if end_axis is not None and any(abs(normal.toTuple()[end_axis]) > 0.99 for normal in normals):
            continue
        if (normals[0].getAngle(normals[1]) > EDGE_ANGLE and _is_convex(edge, middle, faces[0], normals)
                and not any(_is_hollow(face) for face in faces)):
            result.append(edge)
    return result


def _is_convex(edge: cq.Edge, middle: cq.Vector, face: cq.Face, normals: Sequence[cq.Vector]) -> bool:
    """Whether the *face* goes on behind the other one, whose normal is the second of *normals*."""
    across = normals[0].cross(edge.tangentAt(0.5)).normalized() * (0.01 * edge.Length())
    ahead, back = (face.distance(cq.Vertex.makeVertex(*(middle + side).toTuple())) for side in (across, -across))
    return (across if ahead < back else -across).dot(normals[1]) < 0.0


def _is_hollow(face: cq.Face) -> bool:
    """Whether the face curves inward like the wall of a hole."""
    if face.geomType() == "PLANE":
        return False
    surface = BRepAdaptor_Surface(face.wrapped)
    outward = -1.0 if face.wrapped.Orientation() == TopAbs_REVERSED else 1.0
    shape = BRepLProp_SLProps(surface, 0.5 * (surface.FirstUParameter() + surface.LastUParameter()),
                              0.5 * (surface.FirstVParameter() + surface.LastVParameter()), 2, 1e-9)
    return shape.IsCurvatureDefined() and max(
        outward * shape.MinCurvature(), outward * shape.MaxCurvature()) > 1e-9
