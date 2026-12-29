# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Spreads the motion of some surface nodes over the rest of a body.

Nodes without a given motion follow a harmonic field: the solution of the Laplace equation
between the moved and the fixed nodes. It varies linearly between two parallel faces, so a
thickness change stretches all elements across the thickness alike.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, splu
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.mesh import tet10_connectivity

from ..settings import StudyError
from .surface import Surface, mesh_corner_cells, mesh_points_nx3, outer_surface

# A direct solution is faster below this number of unknowns.
_DIRECT_UNKNOWNS = 4000
_MAX_MITRE = 2.5


class MorphBody:
    """One solid body with the nodes that must stay where they are.

    *frozen* marks the support and load faces. They may grow in their own surface, for example a
    bore whose wall gets thicker, but nothing may push them. *pinned* nodes do not move at all.
    """

    def __init__(self, mesh: Any, frozen: np.ndarray | None = None, pinned: np.ndarray | None = None):
        self.mesh = mesh
        self.points = mesh_points_nx3(mesh)
        self.surface: Surface = outer_surface(mesh)
        none = np.zeros(len(self.points), dtype=bool)
        self.pinned = none if pinned is None else pinned
        self.frozen = self.pinned if frozen is None else frozen | self.pinned

    def spread(self, motion: np.ndarray) -> np.ndarray:
        """Continue the motion of the surface nodes into the volume."""
        cells = mesh_corner_cells(self.mesh)
        known = np.ones(len(self.points), dtype=bool)
        known[cells] = False
        known[self.surface.nodes] = True
        out = harmonic_motion(self.points, cells, known, motion)
        quadratic = tet10_connectivity(self.mesh)
        if quadratic is not None:
            nodes = quadratic.T
            for a, b, mid in ((0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)):
                out[nodes[:, mid]] = 0.5 * (out[nodes[:, a]] + out[nodes[:, b]])
            out[self.surface.nodes] = motion[self.surface.nodes]
        return out


def harmonic_motion(points: np.ndarray, cells: np.ndarray, known: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Solve the Laplace equation for the nodes of *cells* (triangles or tetrahedra) that are not *known*."""
    out = np.where(known[:, None], motion, 0.0)
    free = np.flatnonzero(~known)
    if not free.size or not np.any(out):
        return out
    stiffness = _laplace_matrix(points, cells)
    rows = stiffness[free]
    matrix = rows[:, free].tocsc()
    right = -(rows @ out)
    diagonal = matrix.diagonal()
    if np.any(diagonal <= 0.0):
        raise StudyError("The mesh has elements without volume and cannot be morphed.")
    if free.size <= _DIRECT_UNKNOWNS:
        out[free] = splu(matrix).solve(right)
        return out
    preconditioner = diags(1.0 / diagonal)
    for axis in range(3):
        if np.any(right[:, axis]):
            solution, failed = cg(matrix, right[:, axis], rtol=1e-6, maxiter=5000, M=preconditioner)
            if failed:
                raise StudyError("The motion of the mesh could not be calculated.")
            out[free, axis] = solution
    return out


def _laplace_matrix(points: np.ndarray, cells: np.ndarray) -> Any:
    """Stiffness matrix of the Laplace operator on linear triangles or tetrahedra."""
    corners = points[cells]
    count = cells.shape[1]
    if count == 4:
        jacobian = corners[:, 1:] - corners[:, :1]
        volume = np.abs(np.linalg.det(jacobian)) / 6.0
        inner = np.linalg.inv(jacobian).transpose(0, 2, 1)
        gradients = np.concatenate((-inner.sum(axis=1, keepdims=True), inner), axis=1)
    else:
        # The gradient of a corner is the opposite edge turned by 90 degrees over twice the area.
        edges = corners[:, [2, 0, 1]] - corners[:, [1, 2, 0]]
        volume = 0.5 * np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
        gradients = edges / np.maximum(2.0 * volume, 1e-300)[:, None, None]
    local = volume[:, None, None] * np.einsum("eik,ejk->eij", gradients, gradients)
    size = len(points)
    rows = np.repeat(cells, count, axis=1).ravel()
    columns = np.tile(cells, (1, count)).ravel()
    return coo_matrix((local.ravel(), (rows, columns)), shape=(size, size)).tocsr()


def offset_directions(body: MorphBody, moving: np.ndarray) -> np.ndarray:
    """Motion of every node of the *moving* triangles that shifts each of them by 1 along its normal.

    At a sharp edge the node moves along the mitre, so both faces keep their distance. Where a
    moving face meets a face that stays, the node slides along the face that stays.
    """
    surface = body.surface
    slide = ~moving & ~np.isin(surface.patches, np.unique(surface.patches[moving]))
    normals = surface.normals
    size = len(body.points)
    weight = np.sqrt(surface.areas / surface.areas.max()) * (moving | slide)
    matrix = np.zeros((size, 3, 3))
    right = np.zeros((size, 3))
    products = weight[:, None, None] * np.einsum("ij,ik->ijk", normals, normals)
    pushes = (weight * moving)[:, None] * normals
    for column in range(3):
        np.add.at(matrix, surface.triangles[:, column], products)
        np.add.at(right, surface.triangles[:, column], pushes)
    nodes = np.unique(surface.triangles[moving])
    scale = np.trace(matrix[nodes], axis1=1, axis2=2)
    regular = matrix[nodes] + 1e-4 * scale[:, None, None] * np.eye(3)
    motion = np.linalg.solve(regular, right[nodes][:, :, None])[:, :, 0]
    length = np.linalg.norm(motion, axis=1)
    out = np.zeros((size, 3))
    out[nodes] = motion * np.minimum(1.0, _MAX_MITRE / np.maximum(length, 1e-12))[:, None]
    return out


def exposed_triangles(bodies: list[MorphBody], axis: int, sign: float) -> list[np.ndarray]:
    """Mask of the triangles of each body that can be seen from outside along *axis*."""
    plane = [k for k in range(3) if k != axis]
    corners = np.concatenate([body.points[body.surface.triangles] for body in bodies])
    flat, height = corners[:, :, plane], sign * corners[:, :, axis]
    centres = flat.mean(axis=1)
    reach = np.linalg.norm(flat - centres[:, None], axis=2).max(axis=1)
    edge_a, edge_b = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    covers = np.flatnonzero(np.abs(area) > 1e-9 * np.maximum(reach, 1e-12) ** 2)
    facing = np.concatenate([sign * body.surface.normals[:, axis] for body in bodies]) > 0.0
    queries = np.flatnonzero(facing)
    level = height.mean(axis=1)
    tolerance = 1e-6 * max(float(np.ptp(height)), 1e-9)
    hidden = np.zeros(len(corners), dtype=bool)
    # Triangles of similar size are searched together, so that a large one does not widen the
    # search around every small one.
    octave = np.floor(np.log2(np.maximum(reach[covers], 1e-12))).astype(int)
    for size in np.unique(octave):
        group = covers[octave == size]
        tree = cKDTree(centres[group])
        for start in range(0, len(queries), 2000):
            part = queries[start:start + 2000]
            pairs = cKDTree(centres[part]).sparse_distance_matrix(
                tree, float(reach[group].max()), output_type="coo_matrix")
            point, cover = part[pairs.row], group[pairs.col]
            offset = centres[point] - flat[cover, 0]
            a = (offset[:, 0] * edge_b[cover, 1] - offset[:, 1] * edge_b[cover, 0]) / area[cover]
            b = (edge_a[cover, 0] * offset[:, 1] - edge_a[cover, 1] * offset[:, 0]) / area[cover]
            inside = (a > 1e-6) & (b > 1e-6) & (a + b < 1.0 - 1e-6)
            above = (height[cover, 0] + a * (height[cover, 1] - height[cover, 0])
                     + b * (height[cover, 2] - height[cover, 0]))
            hidden[point[inside & (above > level[point] + tolerance)]] = True
    seen = facing & ~hidden
    return np.split(seen, np.cumsum([len(body.surface.triangles) for body in bodies])[:-1])
