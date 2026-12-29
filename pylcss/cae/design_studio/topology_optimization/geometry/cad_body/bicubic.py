# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Bicubic patches on a net of quads.

Every quad gives one patch with 16 Bezier points, which are weighted sums of the points of the net. The
points of a patch have the index ``i + 4 * j``: *i* runs from corner 0 to corner 1, *j* from corner 0
to corner 3. The matrices have the row ``16 * patch + index``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .quad_net import QuadNet

CORNER = np.array([0, 3, 15, 12])
_INTERIOR = np.array([5, 6, 10, 9])
# The points on edge k that lie next to its start and next to its end
_NEAR_START = np.array([1, 7, 14, 8])
_NEAR_END = np.array([2, 11, 13, 4])

# Position on edge k of a patch at the share t of its length
EDGE_POSITION = (lambda t: (t, 0 * t), lambda t: (1 + 0 * t, t),
                 lambda t: (1 - t, 1 + 0 * t), lambda t: (0 * t, 1 - t))


def bernstein(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    s = 1.0 - t
    return np.stack([s**3, 3 * t * s**2, 3 * t**2 * s, t**3], axis=-1)


def bernstein_slope(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    s = 1.0 - t
    return np.stack([-3 * s**2, 3 * s**2 - 6 * t * s, 6 * t * s - 3 * t**2, 3 * t**2], axis=-1)


def _bernstein_curvature(t: np.ndarray) -> np.ndarray:
    return np.stack([6 - 6 * t, 18 * t - 12, 6 - 18 * t, 6 * t], axis=-1)


def patch_matrix(net: QuadNet) -> sparse.csr_matrix:
    """The Bezier points of all patches from the points of the net.

    Four quads around every corner give the uniform bicubic B-spline. Other corners get the
    approximation of Loop and Schaefer, "Approximating Catmull-Clark subdivision surfaces with bicubic
    patches", ACM Transactions on Graphics 27(1), 2008. Neighbors share the points on their border.
    """
    count, quads = len(net), net.quads
    valence = net.valence[quads].astype(float)
    columns = np.stack([quads, np.roll(quads, -1, 1), np.roll(quads, 1, 1), np.roll(quads, -2, 1)], axis=-1)
    weights = np.stack([valence, np.full_like(valence, 2), np.full_like(valence, 2), np.ones_like(valence)],
                       axis=-1) / (valence + 5.0)[..., None]
    interior = sparse.csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(4 * count), 4), columns.ravel())),
        shape=(4 * count, net.vertex_count))
    around = sparse.csr_matrix((1.0 / net.valence[net.origin], (net.origin, np.arange(4 * count))),
                               shape=(net.vertex_count, 4 * count))
    # Rows: the interior point at every corner of a quad, then the corner point of every vertex
    points = sparse.vstack([interior, around @ interior]).tocsr()

    corner = np.arange(4 * count).reshape(count, 4)
    twins = net.twins.reshape(count, 4)
    twin_end = 4 * (twins // 4) + (twins % 4 + 1) % 4
    parts = [
        (_INTERIOR, corner, 1.0), (CORNER, 4 * count + quads, 1.0),
        (_NEAR_START, corner, 0.5), (_NEAR_START, twin_end, 0.5),
        (_NEAR_END, np.roll(corner, -1, axis=1), 0.5), (_NEAR_END, twins, 0.5),
    ]
    rows = np.concatenate([(16 * np.arange(count)[:, None] + index).ravel() for index, _, _ in parts])
    columns = np.concatenate([source.ravel() for _, source, _ in parts])
    values = np.repeat([weight for _, _, weight in parts], 4 * count)
    select = sparse.csr_matrix((values, (rows, columns)), shape=(16 * count, points.shape[0]))
    return (select @ points).tocsr()


def common_tangent_planes(patches: np.ndarray, net: QuadNet) -> np.ndarray:
    """Move the points next to every irregular corner into one plane.

    The patches of Loop and Schaefer do not have the same tangent plane there. Both patches at an edge
    move its points in the same way, so the surface stays closed.
    """
    patches = np.array(patches, dtype=float)
    after, before = _NEAR_START, np.roll(_NEAR_END, 1)
    corner = patches[:, CORNER]
    normals = np.cross(patches[:, after] - corner, patches[:, before] - corner)
    total = np.zeros((net.vertex_count, 3))
    np.add.at(total, net.origin, normals.reshape(-1, 3))
    length = np.linalg.norm(total, axis=1, keepdims=True)
    unit = np.divide(total, length, out=np.zeros_like(total), where=length > 0)
    unit[net.valence == 4] = 0.0
    normal = unit[net.quads]
    for index in (after, before):
        height = np.einsum("fkd,fkd->fk", patches[:, index] - corner, normal)
        patches[:, index] -= height[..., None] * normal
    return patches


def _middles(count: int) -> np.ndarray:
    return (np.arange(count) + 0.5) / count


def sample_matrix(patch_points: sparse.csr_matrix, per_side: int) -> sparse.csr_matrix:
    """The points on a grid inside every patch, from what *patch_points* starts from."""
    basis = bernstein(_middles(per_side))
    grid = np.einsum("ai,bj->baji", basis, basis).reshape(per_side**2, 16)
    count = patch_points.shape[0] // 16
    return (sparse.kron(sparse.identity(count, format="csr"), sparse.csr_matrix(grid)) @ patch_points).tocsr()


def sample_areas(patches: np.ndarray, per_side: int) -> np.ndarray:
    """Area that each point of :func:`sample_matrix` stands for, as a vector along the normal."""
    basis, slope = bernstein(_middles(per_side)), bernstein_slope(_middles(per_side))
    grid = patches.reshape(-1, 4, 4, 3)
    along_u = np.einsum("ai,bj,fjid->fbad", slope, basis, grid)
    along_v = np.einsum("ai,bj,fjid->fbad", basis, slope, grid)
    return np.cross(along_u, along_v).reshape(-1, 3) / per_side**2


def bending_matrix(patch_points: sparse.csr_matrix, patches: np.ndarray) -> sparse.csr_matrix:
    """The thin-plate energy of the surface as a quadratic form.

    It is the integral of ``x_ss^2 + 2 x_st^2 + x_tt^2`` over the area. The lengths *s* and *t* on each
    patch come from the size of *patches*.
    """
    position, weight = np.polynomial.legendre.leggauss(4)
    position, weight = (position + 1.0) / 2.0, weight / 2.0
    value, slope, curvature = (
        (basis(position).T * weight) @ basis(position)
        for basis in (bernstein, bernstein_slope, _bernstein_curvature))
    corner = patches[:, CORNER]

    def side(a: int, b: int, c: int, d: int) -> np.ndarray:
        length = 0.5 * (np.linalg.norm(corner[:, a] - corner[:, b], axis=1)
                        + np.linalg.norm(corner[:, c] - corner[:, d], axis=1))
        return np.maximum(length, 1e-12 * length.max())[:, None, None]

    a, b = side(0, 1, 2, 3), side(0, 3, 1, 2)
    blocks = (b / a**3 * np.kron(value, curvature) + 2.0 / (a * b) * np.kron(slope, slope)
              + a / b**3 * np.kron(curvature, value))
    count = len(patches)
    energy = sparse.bsr_matrix((blocks, np.arange(count), np.arange(count + 1)),
                               shape=(16 * count, 16 * count))
    return (patch_points.T @ (energy @ patch_points)).tocsr()


def patch_normals(patches: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unit normals at the positions *u*, *v* of the patches ``[..., 16, 3]``."""
    grid = patches.reshape(*patches.shape[:-2], 4, 4, 3)
    along_u = np.einsum("...i,...j,...jid->...d", bernstein_slope(u), bernstein(v), grid)
    along_v = np.einsum("...i,...j,...jid->...d", bernstein(u), bernstein_slope(v), grid)
    normal = np.cross(along_u, along_v)
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-300)
