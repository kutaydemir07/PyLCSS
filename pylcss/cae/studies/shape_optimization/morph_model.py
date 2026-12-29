# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Morphed versions of one meshed design."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.selection import nodes_matching_geometries

from ..conditions import LOCAL_FRAME_SUPPORT_TYPES
from ..settings import StudyError
from .mesh_check import ContactCheck, MorphRejected, QualityLimit, checked_mesh
from .mesh_motion import MorphBody
from .morph_fields import StressField, unit_field
from .trial_model import Conditions, DesignModel, rebind_conditions, resolve_conditions
from .variables import neutral_value, picked_faces


class MorphModel:
    """Moves the nodes of a design model for given values of the morphing variables."""

    def __init__(
        self, study: Any, model: DesignModel, variables: Sequence[Mapping[str, Any]],
        stress: StressField | None = None,
    ):
        settings = study.solver
        self.model = model
        self.variables = list(variables)
        self.supports = resolve_conditions(model.components, model.supports, is_load=False)
        self.cases = [(name, resolve_conditions(model.components, loads, is_load=True)) for name, loads in model.cases]
        frozen, pinned = _fixed_nodes(study, model, self.supports, self.cases)
        self.bodies = [MorphBody(component["mesh"], *masks)
                       for component, *masks in zip(model.components, frozen, pinned)]
        self.fields = []
        for variable in self.variables:
            part = model.bodies_of(variable)
            self.fields.append(unit_field(
                variable, self.bodies, part, picked=_picked_triangles(variable, model, self.bodies, part),
                stress=stress, symmetry_plane=str(settings.get_property("symmetry_plane")),
            ))
        quality = float(settings.get_property("mesh_quality_min_jacobian"))
        self._limits = [QualityLimit(body, quality) for body in self.bodies]
        self._contacts = None
        if len(self.bodies) > 1:
            self._contacts = ContactCheck(
                self.bodies, [component["name"] for component in model.components],
                float(settings.get_property("connection_tolerance_mm") or 0.0))

    @property
    def neutral(self) -> np.ndarray:
        """Values that leave the mesh as it is."""
        return np.array([neutral_value(variable) for variable in self.variables])

    def points(self, values: Sequence[float]) -> list[np.ndarray]:
        """Node coordinates of every body."""
        amounts = np.asarray(values, dtype=float) - self.neutral
        return [body.points + sum(amount * field[index] for amount, field in zip(amounts, self.fields))
                for index, body in enumerate(self.bodies)]

    def design(self, values: Sequence[float]) -> tuple[DesignModel, list[np.ndarray], float]:
        """The morphed model, the movement of every node and the lowest element quality."""
        points = self.points(values)
        meshes, qualities = zip(*(checked_mesh(*item) for item in zip(self.bodies, points, self._limits)))
        points = [np.asarray(mesh.p).T for mesh in meshes]
        if self._contacts is not None:
            self._contacts.check(points)
        components = [{**component, "mesh": mesh, "scope_mesh": component["mesh"]}
                      for component, mesh in zip(self.model.components, meshes)]
        model = DesignModel(
            components, rebind_conditions(self.supports, components),
            [(name, rebind_conditions(loads, components)) for name, loads in self.cases], self.model.part_bodies)
        movement = [np.linalg.norm(now - body.points, axis=1) for now, body in zip(points, self.bodies)]
        return model, movement, min(qualities)

    def meshes(self, values: Sequence[float]) -> bool:
        """Whether the mesh can take *values*."""
        try:
            for item in zip(self.bodies, self.points(values), self._limits):
                checked_mesh(*item)
        except MorphRejected:
            return False
        return True

    def reach(self, index: int, value: float) -> float:
        """The value of one variable alone, or the farthest one toward it that the mesh can take."""
        start = self.neutral
        target = start.copy()
        target[index] = value
        if self.meshes(target):
            return value
        low, high = 0.0, 1.0
        for _ in range(8):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if self.meshes(start + middle * (target - start)) else (low, middle)
        return float(start[index] + 0.95 * low * (value - start[index]))

    def dragged(self, index: int, values: Sequence[float]) -> list[str]:
        """Supports, loads and neighbours that a variable moves at *values* although they have to stay.

        A scaled region takes the support and load faces inside it along; other variables leave
        them where they are. A coupled neighbour would bend when its own supports or loads hold it.
        """
        variable, field = self.variables[index], self.fields[index]
        own = self.model.bodies_of(variable)
        amount = max(np.asarray(values, dtype=float) - neutral_value(variable), key=abs)
        tolerance = [0.5 * body.surface.edge for body in self.bodies]
        found = {}
        records = []
        if variable["kind"] == "region_scale":
            records += [("support", record) for record in self.supports]
            records += [("load", record) for _name, loads in self.cases for record in loads]
        for role, (body, template, nodes) in records:
            if body < 0 or not self.bodies[body].frozen[nodes].any():
                continue
            shift = float(np.linalg.norm(amount * field[body][nodes].mean(axis=0)))
            if shift > tolerance[body]:
                name = str(template.get("name") or role)
                found[name] = f"moves the {role} {name} by {shift:.3g} mm"
        skin = cKDTree(np.vstack([self.bodies[i].points[self.bodies[i].surface.nodes] for i in own]))
        for number, body in enumerate(self.bodies):
            if number in own or not body.frozen.any() or not np.any(field[number]):
                continue
            nodes = body.surface.nodes
            near = nodes[skin.query(body.points[nodes])[0] <= max(0.25, 0.6 * body.surface.edge)]
            shift = float(np.linalg.norm(amount * field[number][near].mean(axis=0))) if near.size else 0.0
            if shift > tolerance[number]:
                name = self.model.components[number]["name"]
                found[name] = f"pushes {name} by {shift:.3g} mm, which its own supports or loads hold"
        return list(found.values())


def _picked_triangles(variable, model, bodies, part) -> dict[int, np.ndarray] | None:
    """Triangles of the picked faces of a variable."""
    from ..selection import SelectionSettings

    faces = picked_faces(variable)
    if not faces or variable["kind"] not in {"region_scale", "face_offset"}:
        return None
    if len(part) != 1:
        raise StudyError(f"{variable['name']}: picked faces need a part with one solid. "
                         "Use a coordinate expression for this part instead.")
    component = model.components[part[0]]
    scope = SelectionSettings("Region")
    for name, value in (("part", variable["part"]), ("selector_type", "Picked"), ("entity_type", "Face")):
        scope.set_property(name, value)
    scope.set_picked_entities(faces)
    entities = scope.resolve(component["shape"])["entities"]
    triangles = bodies[part[0]].surface.picked(component["mesh"], entities) if entities else np.zeros(0, dtype=bool)
    if not triangles.any():
        raise StudyError(f"{variable['name']}: the picked faces match no mesh nodes. Pick them again.")
    return {part[0]: triangles}


def _fixed_nodes(
    study, model: DesignModel, supports: Conditions, cases: Sequence[tuple[str, Conditions]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per body, the nodes that nothing may push and the nodes that may not move at all."""
    settings = study.solver
    sizes = [np.asarray(component["mesh"].p).shape[1] for component in model.components]
    frozen, pinned = ([np.zeros(size, dtype=bool) for size in sizes] for _ in range(2))
    held = list(supports) if settings.get_property("freeze_supports") else []
    if settings.get_property("freeze_loads"):
        held += [record for _name, loads in cases for record in loads]
    for body, _record, nodes in held:
        if body >= 0:
            frozen[body][nodes] = True
    # These supports read the axes of their original CAD faces.
    for body, record, nodes in supports:
        if body >= 0 and record.get("support_type") in LOCAL_FRAME_SUPPORT_TYPES:
            pinned[body][nodes] = True
    for name in settings.get_property("protected_selection_sets") or []:
        scope = study.selection_sets[name]
        bodies = model.part_bodies.get(scope.get_property("part") or "", [])
        if len(bodies) != 1:
            raise StudyError(f"Optimization: the selection {name!r} must hold faces of a part with one solid.")
        component = model.components[bodies[0]]
        entities = scope.resolve(component["shape"])["entities"]
        nodes = nodes_matching_geometries(component["mesh"], entities) if entities else []
        if not len(nodes):
            raise StudyError(f"Optimization: the selection {name!r} matches no mesh nodes.")
        pinned[bodies[0]][nodes] = True
    return frozen, pinned
