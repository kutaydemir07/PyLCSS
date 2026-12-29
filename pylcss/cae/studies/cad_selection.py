# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Find faces, edges and vertices of a CAD shape by a rule."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import cadquery as cq
import numpy as np

from pylcss.cae.solver_backends.selection import nodes_matching_condition

from .settings import StudyError

STOCK_DIRECTIONS = ("<X", ">X", "<Y", ">Y", "<Z", ">Z")
_COLLECTIONS = {"Face": "faces", "Edge": "edges", "Vertex": "vertices"}


def plural(entity: str) -> str:
    """faces, edges, vertices or mesh faces."""
    entity = entity.lower()
    return "vertices" if entity == "vertex" else f"{entity}s"


def _workplane(shape: Any) -> cq.Workplane:
    if hasattr(shape, "toCompound"):  # an assembly
        shape = shape.toCompound()
    return shape if isinstance(shape, cq.Workplane) else cq.Workplane("XY").newObject([shape])


def cad_entities(shape: Any, entity: str) -> list[Any]:
    """All faces, edges or vertices of a CAD shape; a pick is stored as a position in this list."""
    return getattr(_workplane(shape), _COLLECTIONS[entity])().vals()


def entities_on_body(entities: list[Any], body: Any, entity: str) -> list[Any]:
    """The faces, edges or vertices that belong to *body*, one of the solids of the shape."""
    own: dict[int, list[Any]] = {}
    for one in cad_entities(body, entity):
        own.setdefault(one.hashCode(), []).append(one)
    return [one for one in entities if any(one.isSame(other) for other in own.get(one.hashCode(), ()))]


def select_on_cad(shape: Any, rule: Any) -> list[Any]:
    """The entities of a CAD shape that a ``SelectionRule`` names."""
    what = rule.entity.lower()
    if rule.method == "Tag":
        found = getattr(_workplane(shape), _COLLECTIONS[rule.entity])(tag=rule.tag).vals()
        return _some(found, f"No {plural(what)} found with tag {rule.tag!r}.")
    entities = cad_entities(shape, rule.entity)
    if not entities:
        others = [name for name, other in (("an edge", "Edge"), ("a vertex", "Vertex")) if cad_entities(shape, other)]
        raise StudyError(f"This part has no {what} to select."
                         + (f" Select {' or '.join(others)} instead." if others else ""))

    if rule.method == "Direction":
        return _some(_in_direction(shape, rule), f"No {plural(what)} found by the selection.")
    if rule.method == "NearestToPoint":
        return cq.NearestToPointSelector(rule.point).filter(entities)
    if rule.method == "Index":
        if not 0 <= rule.number < len(entities):
            raise StudyError(f"{rule.entity} index {rule.number} is out of range (0..{len(entities) - 1}).")
        return [entities[rule.number]]
    if rule.method == "Largest Area":
        if rule.entity == "Vertex":
            raise StudyError("A vertex has no area. Use nearest point, index, direction or coordinate range.")
        return [max(entities, key=lambda one: one.Area() if rule.entity == "Face" else one.Length())]

    centers = np.asarray([one.Center().toTuple() for one in entities])
    if rule.method == "Box":
        inside = np.flatnonzero(np.all((centers >= rule.low) & (centers <= rule.high), axis=1))
        return _some([entities[i] for i in inside], f"No {what} centers lie inside the specified box.")
    if rule.method == "Coordinate Range":
        inside = nodes_matching_condition(SimpleNamespace(p=centers.T), rule.expression, label="Coordinate range")
        return _some([entities[i] for i in inside],
                     f"No {what} centers matched coordinate expression {rule.expression!r}.")
    raise StudyError("The selection matched nothing.")


def _some(entities: list[Any], message: str) -> list[Any]:
    if not entities:
        raise StudyError(message)
    return entities


def _in_direction(shape: Any, rule: Any) -> list[Any]:
    if rule.direction in STOCK_DIRECTIONS:
        # Without the string parser of CadQuery, which threads would share.
        vector = cq.Vector(*(float(axis == rule.direction[1]) for axis in "XYZ"))
        selector = cq.selectors.DirectionMinMaxSelector(vector, rule.direction[0] == ">")
    else:
        selector = rule.direction
    try:
        return getattr(_workplane(shape), _COLLECTIONS[rule.entity])(selector).vals()
    except Exception as exc:
        if "parse" not in type(exc).__name__.lower():
            raise
        raise StudyError(
            f"'{rule.direction}' is not a valid direction. Use <X, >X, <Y, >Y, <Z or >Z, or a CadQuery "
            "selector such as |Z or >Z[-2].") from None
