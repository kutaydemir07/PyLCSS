# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The design space of a generative study, put together from the bodies of its parts.

One body is the space that the design may fill. The preserved bodies stay as they are and become one piece with the
design. Obstacles stay free: a screw with its tool, a moving neighbor or a cable. A preserved body can lie outside of
the design space as long as it touches it.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from ..settings import StudyError
from ..study_items import DESIGN_SPACE, OBSTACLE, PRESERVED

if TYPE_CHECKING:
    from ..geometry_cache import GeometryCache
    from ..model import Study
    from ..study_items import Part

# Volume in mm³ from which two bodies count as overlapping, as a share of the smaller one
_OVERLAP = 1e-4


def design_part(study: Study) -> Part:
    """The part that is the design space. It also has the material."""
    return next((part for part in study.parts if part.role == DESIGN_SPACE), None) or study.part()


def parts_with_role(study: Study, role: str) -> list[Part]:
    return [part for part in study.parts if part.role == role]


def body_issues(study: Study) -> Iterator[str]:
    """What is wrong with the roles, without building the geometry."""
    spaces = parts_with_role(study, DESIGN_SPACE)
    if not spaces:
        yield "Give one body the role Design space."
    elif len(spaces) > 1:
        names = ", ".join(part.name for part in spaces)
        yield f"Only one body can be the design space, and {names} are. Give the others the role Preserved or Obstacle."
    obstacles = {part.name for part in parts_with_role(study, OBSTACLE)}
    for condition in (*study.acting_supports(), *study.acting_loads()):
        if condition.needs_selection() and condition.selection.get_property("part") in obstacles:
            yield f"{condition.name()}: an obstacle has no material. Select a face of the design space or of a preserved body."


def _solids(study: Study, cache: GeometryCache, part: Part) -> list[Any]:
    from pylcss.cae.design_studio.topology_optimization.geometry.non_design import design_domain_shape

    try:
        return design_domain_shape(cache.shape(part)).Solids()
    except ValueError as exc:
        raise StudyError(f"{part.name}: the body has to be a closed solid.") from exc


def _shared_volume(first: Any, second: Any) -> float:
    a, b = first.BoundingBox(), second.BoundingBox()
    if any(getattr(a, f"{axis}max") <= getattr(b, f"{axis}min") or getattr(b, f"{axis}max") <= getattr(a, f"{axis}min")
           for axis in "xyz"):
        return 0.0
    return sum(solid.Volume() for solid in first.intersect(second).Solids())


def assemble(study: Study, cache: GeometryCache) -> dict[str, Any] | None:
    """The body that the design may fill, with the preserved and the obstacle solids. None for a single body."""
    if len(study.parts) == 1:
        return None
    space = design_part(study)
    preserved = [(part, solid) for part in parts_with_role(study, PRESERVED) for solid in _solids(study, cache, part)]
    obstacles = [(part, solid) for part in parts_with_role(study, OBSTACLE) for solid in _solids(study, cache, part)]
    solids = _solids(study, cache, space)
    body = solids[0].fuse(*solids[1:]) if len(solids) > 1 else solids[0]
    if obstacles:
        body = body.cut(*(solid for _part, solid in obstacles))
        if not body.Solids():
            raise StudyError(f"The obstacles leave nothing of {space.name}. Make them smaller.")
    for part, solid in preserved:
        for other, taken in obstacles:
            if _shared_volume(solid, taken) > _OVERLAP * min(solid.Volume(), taken.Volume()):
                raise StudyError(f"{other.name} cuts into {part.name}. An obstacle cannot overlap a preserved body.")
    if preserved:
        body = body.fuse(*(solid for _part, solid in preserved))
    if not body.isValid():
        raise StudyError("The bodies could not be joined to one design space. Check for faces that nearly coincide.")
    pieces = body.Solids()
    if len(pieces) > 1:
        # An obstacle can cut off a piece of the design space. It has no use, unless a preserved body is on it.
        carrying = [piece for piece in pieces if any(_shared_volume(piece, solid) > 0.0 for _part, solid in preserved)]
        if len(carrying) > 1 or (carrying and not any(_shared_volume(carrying[0], solid) > 0.0 for solid in solids)):
            alone = [part.name for part, solid in preserved
                     if any(abs(piece.Volume() - solid.Volume()) < _OVERLAP * solid.Volume()
                            and _shared_volume(piece, solid) > 0.0 for piece in pieces)]
            raise StudyError(
                f"{', '.join(dict.fromkeys(alone))} does not touch the design space. Move it or enlarge the design space."
                if alone else "The obstacles split the design space, and preserved bodies lie on both sides.")
        body = carrying[0] if carrying else max(pieces, key=lambda piece: piece.Volume())
    return {"body": body, "preserved": tuple(solid for _part, solid in preserved),
            "preserved_names": tuple(part.name for part, _solid in preserved),
            "obstacles": tuple((part.name, solid) for part, solid in obstacles)}


def check_obstacles_on_grid(bodies: dict[str, Any], bounds: Any, shape: tuple[int, int, int]) -> None:
    """An obstacle thinner than the elements would leave no gap in the design."""
    from pylcss.cae.design_studio.topology_optimization.integration.voxelization import design_domain_grid

    lower, upper = (np.asarray(corner, dtype=float) for corner in bounds)
    for name, solid in bodies["obstacles"]:
        box = solid.BoundingBox()
        if (np.array([box.xmax, box.ymax, box.zmax]) <= lower).any() or (np.array([box.xmin, box.ymin, box.zmin]) >= upper).any():
            continue  # outside of the design space, where nothing can grow
        cells = design_domain_grid(solid, bounds, shape)
        if cells is None or not cells.any():
            raise StudyError(f"{name} is thinner than the elements, so the design would ignore it. Use smaller elements.")
