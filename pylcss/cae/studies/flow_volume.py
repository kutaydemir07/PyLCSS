# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The space inside a hollow part, such as the bore of a pipe or the inside of a housing."""

from __future__ import annotations

from typing import Any

from .settings import StudyError

__all__ = ["enclosed_space"]


def _lids(shape: Any, solids: list[Any]) -> list[Any]:
    """A flat face over every hole in a flat face of the part."""
    import cadquery as cq

    lids = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        for wire in face.innerWires():
            try:
                lid = cq.Face.makeFromWires(wire)
            except (ValueError, RuntimeError):
                continue
            # The wire may also be the foot of something that stands on the face.
            if not _starts_in_material(wire, lid, solids):
                lids.append(lid)
    return lids


def _starts_in_material(wire: Any, lid: Any, solids: list[Any]) -> bool:
    """Whether there is material just inside the edge of a lid."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN

    edge = max(wire.Edges(), key=lambda item: item.Length())
    place, along, normal = edge.positionAt(0.5), edge.tangentAt(0.5), lid.normalAt()
    step = normal.cross(along).normalized() * (1e-3 * min(edge.Length(), wire.Length()))
    for point in (place + step, place - step):
        if BRepClass_FaceClassifier(lid.wrapped, point.toPnt(), 1e-9).State() == TopAbs_IN:
            return any(solid.isInside(point, 1e-9) for solid in solids)
    return False


def _is_material(body: Any, solids: list[Any]) -> bool:
    """Whether *body* is one of the solids of the part, not a space between them."""
    from pylcss.cae.solver_backends.openfoam.surface import MM, cad_surface

    size = float(max(body.BoundingBox().xlen, body.BoundingBox().ylen, body.BoundingBox().zlen))
    surface = cad_surface(body.copy(), {"all": range(len(body.Faces()))}, tolerance_mm=0.02 * size, angle_rad=0.5)
    point = tuple(float(part) for part in surface.inside_point(0.0) / MM)
    return any(solid.isInside(point, 1e-6 * size) for solid in solids)


def enclosed_space(part: Any) -> Any:
    """The largest space that the part encloses once its openings are covered, as a CadQuery solid.

    An opening is found where it breaks through a flat face, for example at the end of a pipe or in a
    flange. The cover becomes a face of the space, so that an inlet or outlet can be put on it.
    """
    import cadquery as cq
    from OCP.BOPAlgo import BOPAlgo_MakerVolume
    from OCP.TopTools import TopTools_ListOfShape

    shape = part.val() if isinstance(part, cq.Workplane) and part.size() == 1 else (
        cq.Compound.makeCompound(part.vals()) if isinstance(part, cq.Workplane) else part)
    solids = shape.Solids()
    if not solids:
        raise StudyError("The space inside a part needs a CAD solid.")
    arguments = TopTools_ListOfShape()
    for item in [*solids, *_lids(shape, solids)]:
        arguments.Append(item.wrapped)
    maker = BOPAlgo_MakerVolume()
    maker.SetArguments(arguments)
    maker.SetIntersect(True)
    maker.SetRunParallel(True)
    maker.Perform()
    if maker.HasErrors():
        raise StudyError("The openings of the part could not be closed. Model the flow region as a solid instead.")
    spaces = [body for body in cq.Shape.cast(maker.Shape()).Solids() if not _is_material(body, solids)]
    if not spaces:
        raise StudyError("The part encloses no space. Every opening must lie in a flat face around it.")
    return max(_joined(spaces), key=lambda body: abs(body.Volume()))


def _joined(spaces: list[Any]) -> list[Any]:
    """Spaces that a lid divides, as one. A hole through a wall has a lid on both sides of the wall."""
    groups: list[tuple[list[Any], list[Any]]] = []  # bodies and their faces
    for body in spaces:
        bodies, faces = [body], body.Faces()
        apart = []
        for group in groups:
            if any(face.isSame(other) for face in faces for other in group[1]):
                bodies, faces = [*bodies, *group[0]], [*faces, *group[1]]
            else:
                apart.append(group)
        groups = [*apart, (bodies, faces)]
    joined = []
    for bodies, _faces in groups:
        whole = bodies[0].fuse(*bodies[1:]) if len(bodies) > 1 else bodies[0]
        joined.extend(whole.Solids())
    return joined
