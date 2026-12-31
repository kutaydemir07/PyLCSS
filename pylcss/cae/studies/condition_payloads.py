# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Supports and loads as records for a solver, on the meshed bodies of the parts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .acting_conditions import entities_for
from .coordinate_systems import apply_to_load, apply_to_support
from .load_factors import scale_load
from .plane_model import turned_in_plane
from .settings import StudyError
from .solvers import ROOM_TEMPERATURE_C
from .time_curves import add_time_behavior

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .model import Study
    from .study_items import Part

# Loads that several bodies share by the size of their selected faces, because the value is the total.
_TOTAL_LOADS = frozenset({"force", "bearing_load", "moment", "concentrated_heat_flux"})

_Payload = Callable[[Any, Any], dict[str, Any]]


@dataclass(frozen=True)
class Body:
    """A meshed body. A part has several when its CAD file holds separate solids."""

    name: str
    shape: Any
    mesh: Any


# -- selections ------------------------------------------------------------------------
def selection_target(study: Study, condition: Any, cache: GeometryCache) -> tuple[Part, Any]:
    """The part that a support or load acts on, and the shape or mesh that its selection searches."""
    part = study.part(condition.selection.get_property("part") or None)
    return part, cache.shape(part, study.mesh if part.geometry.is_mesh_source() else None)


def resolve_selection(condition: Any, target: Any) -> dict[str, Any] | None:
    """The selected entities; None when the solver finds the nodes, or nothing has to be selected."""
    selection = condition.selection
    if selection.is_condition() or (not condition.needs_selection() and selection.lacks_picks()):
        return None
    try:
        return selection.resolve(target)
    except StudyError as exc:
        raise StudyError(f"{condition.name()}: {exc}") from exc


# -- records ---------------------------------------------------------------------------
def support_payload(study: Study, support: Any, selection: Any, mesh: Any) -> dict[str, Any]:
    record = apply_to_support(study, support, support.payload(selection, mesh))
    return add_time_behavior(study, support, record)


def load_record(study: Study, load: Any, selection: Any, mesh: Any = None) -> dict[str, Any]:
    """A load in global axes, before its time curve."""
    record = load.payload(selection, mesh, entities=entities_for(study, load))
    if study.is_plane and load.load_type == "Rotational Velocity":
        record = turned_in_plane(record, study.mesh.get_property("mesh_type"))
    return apply_to_load(study, load, record)


def load_payload(study: Study, load: Any, selection: Any, mesh: Any) -> dict[str, Any]:
    record = load_record(study, load, selection, mesh)
    if record["type"] == "body_temperature":
        record["reference_temperature"] = (
            study.solver.initial_temperature() if study.kind == "fea" else ROOM_TEMPERATURE_C)
    return add_time_behavior(study, load, record)


class ConditionPayloads:
    """The supports and loads that act in a study. Without *bodies* they are not tied to a mesh."""

    def __init__(self, study: Study, cache: GeometryCache, bodies: dict[str, list[Body]] | None = None) -> None:
        self.study = study
        self.cache = cache
        self.bodies = bodies

    def supports(self) -> list[dict[str, Any]]:
        return [record for support in self.study.acting_supports() for record in self._support(support)]

    def loads(self) -> dict[str, list[dict[str, Any]]]:
        """The records of every load that a load case uses, by its name."""
        names = self.study.topology_case_load_names()
        return {load.name(): self._load(load) for load in self.study.acting_loads()
                if names is None or load.name() in names}

    def _support(self, support: Any) -> list[dict[str, Any]]:
        return self._on_bodies(support, lambda selection, mesh: support_payload(self.study, support, selection, mesh))

    def _load(self, load: Any) -> list[dict[str, Any]]:
        def payload(selection: Any, mesh: Any) -> dict[str, Any]:
            return load_payload(self.study, load, selection, mesh)

        if load.needs_selection():
            return self._on_bodies(load, payload)
        part = load.selection.get_property("part")
        if part and load.can_act_on_one_part():
            return [payload(None, body.mesh) for body in self._bodies_of(self.study.part(part))]
        return [payload(None, None)]  # the whole model

    def _bodies_of(self, part: Part) -> list[Body]:
        return [Body(part.name, None, None)] if self.bodies is None else self.bodies[part.name]

    def _on_bodies(self, condition: Any, payload: _Payload) -> list[dict[str, Any]]:
        """One record for each body that the selection lies on. A total load is divided between them."""
        part, target = selection_target(self.study, condition, self.cache)
        bodies = self._bodies_of(part)
        if len(bodies) == 1:
            mesh = bodies[0].mesh
            if part.geometry.is_mesh_source() and mesh is not None and condition.selection.entity() != "Vertex":
                target = mesh  # the solver gives an imported first-order shell midside nodes
            return [payload(resolve_selection(condition, target), mesh)]
        found = (_nodes_on_bodies(condition, bodies) if condition.selection.is_condition()
                 else _entities_on_bodies(condition, target, bodies))
        if len(found) == 1:
            body, selection, _size = found[0]
            return [payload(selection, body.mesh)]
        total = sum(size for _body, _selection, size in found)
        records = []
        for body, selection, size in found:
            record = payload(selection, body.mesh)
            if condition.KIND == "load" and size <= 0.0:
                continue  # the nodes touch this body only along an edge or in a point
            if record.get("type") in _TOTAL_LOADS:
                record = scale_load(record, size / total)
            records.append(
                {**record, "name": f"{condition.name()} ({body.name})", "condition_name": condition.name()})
        return records


def _entities_on_bodies(
    condition: Any, shape: Any, bodies: Iterable[Body],
) -> list[tuple[Body, dict[str, Any], float]]:
    """The bodies with selected faces, edges or vertices, and the area, length or number of those."""
    from .cad_selection import entities_on_body

    entities = resolve_selection(condition, shape)["entities"]
    what = condition.selection.entity()
    found = []
    for body in bodies:
        own = entities_on_body(entities, body.shape, what)
        if own:
            size = {"Face": lambda one: one.Area(), "Edge": lambda one: one.Length(), "Vertex": lambda one: 1.0}[what]
            found.append((body, {"entities": own}, float(sum(map(size, own)))))
    if not found:
        raise StudyError(f"{condition.name()}: the selected geometry is on none of the bodies.")
    return found


def _nodes_on_bodies(condition: Any, bodies: Iterable[Body]) -> list[tuple[Body, None, float]]:
    """The bodies with nodes that fulfill a mesh condition, and the area that these nodes cover."""
    from pylcss.cae.solver_backends.selection import nodes_matching_condition

    expression = str(condition.selection.get_property("condition") or "").strip()
    nodes = [(body, nodes_matching_condition(body.mesh, expression, None, label=condition.name())) for body in bodies]
    nodes = [(body, ids) for body, ids in nodes if ids.size]
    if not nodes:
        raise StudyError(f"{condition.name()}: expression {expression!r} matched no mesh nodes.")
    return [(body, None, size) for (body, _ids), size in zip(nodes, _covered_sizes(nodes))]


def _covered_sizes(nodes: list[tuple[Body, np.ndarray]]) -> list[float]:
    """The area the nodes cover on each body; their edge length or number when no face is covered."""
    from pylcss.cae.solver_backends.element_faces import edge_weights, surface_weights

    for weights in (surface_weights, edge_weights):
        sizes = [sum(weights(body.mesh, ids).values()) for body, ids in nodes]
        if any(sizes):
            return sizes
    return [float(ids.size) for _body, ids in nodes]
