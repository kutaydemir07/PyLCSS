# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Geometry of quadratic tetrahedra in CalculiX node order."""

from itertools import combinations_with_replacement
from math import factorial

import numpy as np


_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_GRAD_L = np.vstack((-np.ones(3), np.eye(3)))
# Jacobians vary linearly in a quadratic tetrahedron. Store the four vertex
# shape gradients and interpolate Jacobians from these on any sub-tetrahedron.
_L = np.eye(4)
_VERTEX_GRAD = np.stack(
    [(4 * _L[:, i, None] - 1) * _GRAD_L[i] for i in range(4)]
    + [4 * (_L[:, i, None] * _GRAD_L[j] + _L[:, j, None] * _GRAD_L[i]) for i, j in _EDGES],
    axis=2,
)

# det(J) is cubic. Its Bernstein coefficients bound it over the entire
# reference tetrahedron, including between the solver integration points.
_POWERS = np.array([np.bincount(t, minlength=4)
                    for t in combinations_with_replacement(range(4), 3)])
_SITES = _POWERS / 3.
_MULT = np.array([6 / np.prod([factorial(k) for k in row]) for row in _POWERS])
_TO_BERNSTEIN = np.linalg.inv(_MULT * np.prod(_SITES[:, None, :] ** _POWERS, axis=2)).T
_TOL = 1e-12


def _lower_bounds(vertices, reference, depth=0):
    matrices = (_SITES @ vertices.reshape(-1, 4, 9)).reshape(-1, 20, 3, 3)
    samples = np.linalg.det(matrices) / reference[:, None]
    lower = np.min(samples @ _TO_BERNSTEIN, axis=1)
    # A negative coefficient alone does not prove a fold. Subdivide only
    # ambiguous cells. An unresolved near-singularity is conservatively rejected.
    if depth < 12:
        ambiguous = (lower <= _TOL) & np.all(samples > _TOL, axis=1)
        for idx in np.flatnonzero(ambiguous):
            v = vertices[idx]
            i, j = max(_EDGES, key=lambda edge: np.linalg.norm(v[edge[0]] - v[edge[1]]))
            halves = np.stack([v, v])
            halves[0, i] = halves[1, j] = (v[i] + v[j]) / 2
            lower[idx] = _lower_bounds(halves, np.repeat(reference[idx], 2), depth + 1).min()
    return lower


def jacobian_ratio_bounds(points, cells):
    """Lower bound of det(J) relative to the signed corner determinant per cell."""
    bounds = np.empty(len(cells))
    for start in range(0, len(cells), 2048):
        batch = cells[start:start + 2048]
        xyz = points[batch] - points[batch[:, :1]]
        reference = np.linalg.det(xyz[:, 1:4])
        block = np.full(len(batch), -np.inf)
        valid = np.isfinite(reference) & (reference != 0) & np.isfinite(xyz).all(axis=(1, 2))
        vertices = _VERTEX_GRAD @ xyz[valid, None]
        block[valid] = _lower_bounds(vertices, reference[valid])
        bounds[start:start + len(batch)] = block
    return bounds


def valid_jacobians(bounds):
    return np.isfinite(bounds) & (bounds > _TOL)


def tet10_geometry_stamp(points, cells):
    """Digest of node coordinates (N, 3) and Tet10 cells (E, 10).

    A mesh whose Jacobians were verified carries this stamp, so the solver
    deck writers skip a second check of the very same geometry.
    """
    import hashlib

    digest = hashlib.blake2b(digest_size=16)
    for array in (np.ascontiguousarray(points, dtype=np.float64),
                  np.ascontiguousarray(cells, dtype=np.int64)):
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def straighten_folded_tet10(points, cells):
    """Move midside nodes of folded curved elements to their edge midpoints.

    Meshers place midside nodes on the CAD geometry. Where that folds an
    element, its edges are straightened, as commercial meshers do, and
    neighbours the move folds are straightened in turn. A straight-sided
    element with positive corner volume has a constant positive Jacobian.
    Each midside node moves at most once, so this ends. ``points`` is changed
    in place. Returns the counts of straightened elements and moved nodes.
    """
    moved = np.zeros(len(points), dtype=bool)
    straightened = np.zeros(len(cells), dtype=bool)
    candidates = np.arange(len(cells))
    while len(candidates):
        folded = candidates[~valid_jacobians(jacobian_ratio_bounds(points, cells[candidates]))]
        nodes = []
        for local, (first, second) in enumerate(_EDGES, start=4):
            midpoint = .5 * (points[cells[folded, first]] + points[cells[folded, second]])
            node = cells[folded, local]
            curved = ~moved[node] & np.any(points[node] != midpoint, axis=1)
            points[node[curved]] = midpoint[curved]
            moved[node[curved]] = True
            nodes.append(node[curved])
        nodes = np.unique(np.concatenate(nodes))
        if not len(nodes):
            break  # Folded elements with no curved edge left are rejected by quality checks.
        straightened[folded] = True
        candidates = np.flatnonzero(np.isin(cells, nodes).any(axis=1))
    return int(np.count_nonzero(straightened)), int(np.count_nonzero(moved))


def tet10_volumes(points, cells):
    """Integrate the cubic determinant exactly with the five-point tetrahedron rule."""
    sites = np.vstack((np.full(4, .25), (np.ones((4, 4)) + 2 * np.eye(4)) / 6))
    weights = np.array([-.8, .45, .45, .45, .45])
    gradients = np.einsum("qv,vdi->qdi", sites, _VERTEX_GRAD)
    volumes = np.empty(len(cells))
    for start in range(0, len(cells), 2048):
        batch = cells[start:start + 2048]
        xyz = points[batch] - points[batch[:, :1]]
        determinants = np.linalg.det(gradients @ xyz[:, None])
        volumes[start:start + len(batch)] = np.abs(determinants @ weights) / 6
    return volumes


def tet_nodal_volume_weights(points, cells):
    """Consistent nodal volume integrals ``integral(N_a dV)`` for Tet4 or Tet10."""
    n_points = len(points)
    nodal = np.zeros(n_points, dtype=float)
    if cells.shape[1] == 4:
        corners = points[cells]
        elem_vol = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
        np.add.at(nodal, cells, (elem_vol * 0.25)[:, None])
        return nodal
    from skfem.quadrature import get_quadrature_tet

    # Degree-5 rule integrates quadratic N_a times cubic det(J) exactly.
    sites_ref, raw_weights = get_quadrature_tet(5)
    weights = np.asarray(raw_weights, dtype=float)
    weights = weights / (6.0 * float(np.sum(weights)))
    bary = np.column_stack((1.0 - sites_ref.sum(axis=0), sites_ref.T))
    shape_values = np.column_stack(
        (
            bary * (2.0 * bary - 1.0),
            *[4.0 * bary[:, i] * bary[:, j] for i, j in _EDGES],
        )
    )
    gradients = np.einsum("qv,vdi->qdi", bary, _VERTEX_GRAD)
    for start in range(0, len(cells), 2048):
        batch = cells[start:start + 2048]
        xyz = points[batch] - points[batch[:, :1]]
        det_j = np.abs(np.linalg.det(gradients @ xyz[:, None]))
        local = (det_j * weights[None, :]) @ shape_values
        np.add.at(nodal, batch, local)
    return nodal


def triangle_quadrature(xyz):
    """Shape values and weighted oriented area vectors for Tri3 or Tri6 faces."""
    from skfem.quadrature import get_quadrature_tri

    sites, weights = get_quadrature_tri(5)
    bary = np.column_stack((1 - sites.sum(axis=0), sites.T))
    grad = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    if xyz.shape[1] == 6:
        edges = ((0, 1), (1, 2), (2, 0))
        values = np.column_stack((bary * (2 * bary - 1),
                                  *[4 * bary[:, i] * bary[:, j] for i, j in edges]))
        gradients = np.stack(
            [(4 * bary[:, i, None] - 1) * grad[i] for i in range(3)] +
            [4 * (bary[:, i, None] * grad[j] + bary[:, j, None] * grad[i]) for i, j in edges],
            axis=2)
    else:
        values = bary
        gradients = grad.T[None, :, :]
    tangent = gradients @ (xyz - xyz[:, :1])[:, None]
    vectors = np.cross(tangent[:, :, 0], tangent[:, :, 1]) * weights[None, :, None]
    return values, vectors


def inward_face_quadrature(mesh, faces, *, points_override=None):
    """Integrate on CalculiX S1..S4 of positively oriented tetrahedra."""
    from .mesh import mesh_to_tet4, mesh_to_tet10, tet10_connectivity

    local = np.array(((0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 8, 7),
                      (1, 2, 3, 5, 9, 8), (0, 2, 3, 6, 9, 7)))
    if tet10_connectivity(mesh) is None:
        points, cells = mesh_to_tet4(mesh, [])
        local = local[:, :3]
    else:
        points, cells = mesh_to_tet10(mesh, [])
    if points_override is not None:
        override = np.asarray(points_override, dtype=float)
        if override.shape == points.shape:
            points = override
    elements, sides = np.asarray(faces, dtype=int).T - 1
    nodes = cells[elements[:, None], local[sides]]
    values, vectors = triangle_quadrature(points[nodes])
    inward_sign = np.array([1., -1., -1., 1.])[sides]
    return nodes, values, vectors * inward_sign[:, None, None]
