# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Checks of a morphed mesh: element quality and bodies that penetrate each other."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from pylcss.cae.solver_backends.mesh import tet10_connectivity
from pylcss.cae.solver_backends.tet10_geometry import (
    jacobian_ratio_bounds,
    straighten_folded_tet10,
    tet10_geometry_stamp,
    valid_jacobians,
)

from .mesh_motion import MorphBody
from .surface import clone_mesh_with_points, mesh_corner_cells

_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


class MorphRejected(ValueError):
    """A design whose mesh cannot be used."""


def element_quality(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Mean ratio of the corner tetrahedra: 1 for a regular one, 0 for a flat one, negative when inverted.

    Source: Liu and Joe, "Relationship between tetrahedron shape measures", BIT 34 (1994).
    """
    corners = points[cells[:, :4]]
    six_volumes = np.linalg.det(corners[:, 1:] - corners[:, :1])
    edges = sum(np.sum((corners[:, j] - corners[:, i]) ** 2, axis=1) for i, j in _EDGES)
    return np.sign(six_volumes) * 12.0 * np.cbrt((0.5 * six_volumes) ** 2) / np.maximum(edges, 1e-300)


class QualityLimit:
    """Lowest element quality that a morphed mesh may have.

    An element that is already below the limit in the original mesh, such as a flat one across a
    thin plate, may lose half of its own quality.
    """

    def __init__(self, body: MorphBody, limit: float):
        self.cells = mesh_corner_cells(body.mesh)
        quality = element_quality(body.points, self.cells)
        self._sign = np.sign(quality)
        self._lowest = np.minimum(limit, 0.5 * np.abs(quality))

    def lowest_quality(self, points: np.ndarray) -> tuple[float, int]:
        """Lowest quality of the elements and the number of elements below the limit."""
        quality = self._sign * element_quality(points, self.cells)
        return float(quality.min()), int(np.count_nonzero(quality < self._lowest))


def checked_mesh(body: MorphBody, points: np.ndarray, limit: QualityLimit) -> tuple[Any, float]:
    """The mesh of *body* at *points* and its lowest quality; folded curved edges are straightened."""
    lowest, bad = limit.lowest_quality(points)
    if bad:
        raise MorphRejected(f"{bad} elements are too distorted (lowest quality {lowest:.2g}).")
    quadratic = tet10_connectivity(body.mesh)
    if quadratic is None:
        return clone_mesh_with_points(body.mesh, points), lowest
    points, cells = points.copy(), quadratic.T
    held = np.flatnonzero(body.frozen & np.all(points == body.points, axis=1))
    straighten_folded_tet10(points, cells)
    points[held] = body.points[held]
    folded = int(np.count_nonzero(~valid_jacobians(jacobian_ratio_bounds(points, cells))))
    if folded:
        raise MorphRejected(f"{folded} elements are folded.")
    mesh = clone_mesh_with_points(body.mesh, points)
    object.__setattr__(mesh, "tet10_jacobians_verified", tet10_geometry_stamp(points, cells))
    return mesh, lowest


class ContactCheck:
    """Finds bodies that penetrate each other more than in the baseline."""

    def __init__(self, bodies: Sequence[MorphBody], names: Sequence[str], connection_tolerance_mm: float):
        self.bodies, self.names = bodies, names
        self._pairs = []
        for i, body in enumerate(bodies):
            # Triangles on a curved contact differ by a fraction of the element size.
            allowed = max(0.5 * connection_tolerance_mm, 0.15 * body.surface.edge)
            for j in range(len(bodies)):
                if j != i:
                    self._pairs.append((i, j, self._depth(i, j, [b.points for b in bodies]), allowed))

    def _depth(self, i: int, j: int, points: Sequence[np.ndarray]) -> np.ndarray:
        """How deep the surface nodes of body *i* lie inside body *j*, 0 outside."""
        import trimesh
        from trimesh.proximity import signed_distance

        own = points[i][self.bodies[i].surface.nodes]
        other = points[j][self.bodies[j].surface.nodes]
        depth = np.zeros(len(own))
        near = np.all((own >= other.min(axis=0)) & (own <= other.max(axis=0)), axis=1)
        if near.any():
            skin = trimesh.Trimesh(points[j], self.bodies[j].surface.triangles, process=False)
            depth[near] = np.maximum(0.0, signed_distance(skin, own[near]))
        return depth

    def check(self, points: Sequence[np.ndarray]) -> None:
        moved = [not np.array_equal(body.points, now) for body, now in zip(self.bodies, points)]
        for i, j, before, allowed in self._pairs:
            if not (moved[i] or moved[j]):
                continue
            added = float((self._depth(i, j, points) - before).max(initial=0.0))
            if added > allowed:
                raise MorphRejected(f"{self.names[i]} penetrates {self.names[j]} by {added:.2g} mm.")
