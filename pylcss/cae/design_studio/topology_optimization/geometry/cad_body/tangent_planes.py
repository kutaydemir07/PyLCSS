# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Smooth transitions between neighboring CAD faces."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse

from .bicubic import EDGE_POSITION, bernstein, bernstein_slope, patch_normals
from .face_network import FaceNetwork

SAMPLES = 5


def _border(network: FaceNetwork) -> tuple[np.ndarray, np.ndarray]:
    """The half-edges on both sides of every edge between two faces."""
    first = network.net.edges
    second = network.net.twins[first]
    border = network.face_of_patch[first // 4] != network.face_of_patch[second // 4]
    return first[border], second[border]


def _slope_weights(half_edges: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weights of the 16 Bezier points for the slope along each half-edge, and into its patch."""
    along, inward = np.empty((2, len(half_edges), len(t), 16))
    for corner in range(4):
        u, v = EDGE_POSITION[corner](t)
        slope_u = np.einsum("si,sj->sji", bernstein_slope(u), bernstein(v)).reshape(-1, 16)
        slope_v = np.einsum("si,sj->sji", bernstein(u), bernstein_slope(v)).reshape(-1, 16)
        on_edge = half_edges % 4 == corner
        along[on_edge], inward[on_edge] = (
            (slope_u, slope_v), (slope_v, -slope_u), (-slope_u, -slope_v), (-slope_v, slope_u))[corner]
    return along, inward


def tangent_plane_term(network: FaceNetwork, width: float) -> Callable[[np.ndarray], sparse.csr_matrix]:
    """The angle between neighboring faces as a quadratic form for :func:`surface_fit.fit_surface`.

    Two faces have the same tangent plane if the slope into one face is a sum of multiples of the slope
    into the other one and of the slope along the border. The multiples are taken from the current
    surface, so the condition is linear. An angle costs as much as a distance of the angle times *width*
    on a strip of this width.
    """
    first, second = _border(network)
    t = np.linspace(0.0, 1.0, SAMPLES)
    share = np.tile(np.array([0.5, *np.ones(SAMPLES - 2), 0.5]) / (SAMPLES - 1), len(first))
    count = len(share)

    def slopes(half_edges: np.ndarray, weights: np.ndarray) -> sparse.csr_matrix:
        columns = 16 * np.repeat(half_edges // 4, SAMPLES)[:, None] + np.arange(16)
        matrix = sparse.csr_matrix((weights.ravel(), columns.ravel(), 16 * np.arange(count + 1)),
                                   shape=(count, network.patch_points.shape[0]))
        return (matrix @ network.patch_points).tocsr()

    along, into_first = (slopes(first, weights) for weights in _slope_weights(first, t))
    into_second = slopes(second, _slope_weights(second, 1.0 - t)[1])

    def term(unknowns: np.ndarray) -> sparse.csr_matrix:
        a, b, c = along @ unknowns, into_second @ unknowns, into_first @ unknowns

        def dot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.einsum("ij,ij->i", x, y)

        aa, ab, bb, ac, bc = dot(a, a), dot(a, b), dot(b, b), dot(a, c), dot(b, c)
        determinant = aa * bb - ab**2
        regular = determinant > 1e-9 * aa * bb
        determinant[~regular] = 1.0
        multiples = (ac * bb - bc * ab) / determinant, (aa * bc - ab * ac) / determinant
        gap = into_first - along.multiply(multiples[0][:, None]) - into_second.multiply(multiples[1][:, None])
        weight = np.where(regular, np.sqrt(aa) * share * width**3 / np.maximum(dot(c, c), 1e-300), 0.0)
        return (gap.T @ gap.multiply(weight[:, None]).tocsr()).tocsr()

    return term


def border_angles(network: FaceNetwork, patches: np.ndarray) -> np.ndarray:
    """Largest angle in degrees between the two faces at each border edge."""
    t = np.linspace(0.0, 1.0, SAMPLES)

    def normals(half_edges: np.ndarray, t: np.ndarray) -> np.ndarray:
        result = np.empty((len(half_edges), SAMPLES, 3))
        for corner in range(4):
            on_edge = half_edges % 4 == corner
            u, v = EDGE_POSITION[corner](t)
            result[on_edge] = patch_normals(patches[half_edges[on_edge] // 4][:, None], u[None], v[None])
        return result

    first, second = _border(network)
    cosine = np.einsum("ijk,ijk->ij", normals(first, t), normals(second, 1.0 - t))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max(axis=1)
