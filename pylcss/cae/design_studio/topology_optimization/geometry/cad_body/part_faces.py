# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Give a smooth CAD body the exact faces of its part."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cadquery as cq
from OCP.BOPAlgo import BOPAlgo_CellsBuilder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCP.BRepClass3d import BRepClass3d
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_ListOfShape

from .brep import solid_volume

# Accuracy of a volume that is only compared with the smallest one
ROUGH = 1e-3


def with_part_faces(smooth: cq.Shape, part: cq.Shape, layers: Iterable[cq.Shape], smallest: float,
                    cavities: Sequence[tuple[float, ...]] = ()) -> cq.Shape:
    """Cut *smooth* with the part and join it with the non-design *layers*.

    The smooth faces reach past the part, so they cross its faces and never graze them. All bodies are
    intersected once, and the result is put together from the pieces. Bodies with a volume below *smallest*
    are left out. Cavities are filled unless their middle lies in one of the boxes *cavities*.
    """
    layers = [solid for layer in layers for solid in layer.Solids()]
    builder = BOPAlgo_CellsBuilder()
    builder.SetArguments(_shape_list(smooth, part, *layers))
    builder.SetNonDestructive(True)
    # The solids face outward. These three settings only save time.
    builder.SetCheckInverted(False)
    builder.SetUseOBB(True)
    builder.SetRunParallel(True)
    builder.Perform()
    if builder.HasErrors():
        raise RuntimeError("The smooth faces could not be cut with the part.")
    # Pieces with the same number are joined to one body.
    builder.AddToResult(_shape_list(smooth, part), _shape_list(), 1)
    for layer in layers:
        builder.AddToResult(_shape_list(layer, part), _shape_list(), 1)
    builder.RemoveInternalBoundaries()
    bodies = [body for solid in cq.Shape.cast(builder.Shape()).Solids()
              if (body := _with_cavities(solid, smallest, cavities)) is not None]
    if not bodies:
        raise RuntimeError("Nothing is left of the smooth body inside the part.")
    if layers:
        bodies = [_with_whole_faces(body) for body in bodies]
    return bodies[0] if len(bodies) == 1 else cq.Compound.makeCompound(bodies)


def _with_whole_faces(body: cq.Shape) -> cq.Shape:
    """The body without the lines that the smooth faces leave inside the faces of a layer."""
    unify = ShapeUpgrade_UnifySameDomain(body.wrapped, True, True, False)
    unify.Build()
    result = cq.Shape.cast(unify.Shape())
    same = result.isValid() and abs(solid_volume(result.wrapped, ROUGH) / solid_volume(body.wrapped, ROUGH) - 1.0) < ROUGH
    return result if same else body


def _shape_list(*shapes: cq.Shape) -> TopTools_ListOfShape:
    result = TopTools_ListOfShape()
    for shape in shapes:
        result.Append(shape.wrapped)
    return result


def _with_cavities(solid: cq.Shape, smallest: float, cavities: Sequence[tuple[float, ...]]) -> cq.Shape | None:
    """The solid with only the cavities in the given boxes, or None if the solid is small."""
    outer = BRepClass3d.OuterShell_s(TopoDS.Solid_s(solid.wrapped))
    builder = BRepBuilderAPI_MakeSolid(outer)
    if solid_volume(builder.Solid(), ROUGH) < smallest:
        return None
    shells = solid.Shells()
    for shell in shells:
        if not shell.wrapped.IsSame(outer) and any(_middle_in_box(shell, box) for box in cavities):
            builder.Add(TopoDS.Shell_s(shell.wrapped))
    return cq.Shape.cast(builder.Solid()) if len(shells) > 1 else solid


def _middle_in_box(shape: cq.Shape, box: tuple[float, ...]) -> bool:
    middle = shape.BoundingBox().center.toTuple()
    return all(low <= value <= high for low, value, high in zip(box[:3], middle, box[3:]))
