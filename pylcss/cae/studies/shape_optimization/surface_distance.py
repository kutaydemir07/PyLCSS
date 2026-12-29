# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Nearest points on a triangulated surface."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

_CANDIDATES = 8


class SurfacePoints:
    """Finds the nearest point of a surface given by its triangles ``(F, 3, 3)``."""

    def __init__(self, triangles: np.ndarray):
        self.corners = np.asarray(triangles, dtype=float)
        # Samples on every triangle lead to the triangles near a point, whatever their size.
        a, b, c = self.corners.transpose(1, 0, 2)
        longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                          np.linalg.norm(a - c, axis=1)], axis=0)
        spacing = max(float(np.median(longest)), 1e-9)
        steps = np.clip(np.ceil(longest / spacing), 1, 200).astype(int)
        samples, owners = [], []
        for count in np.unique(steps):
            rows = np.flatnonzero(steps == count)
            i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing="ij")
            u, v = (i[i + j <= count] / count)[None, :, None], (j[i + j <= count] / count)[None, :, None]
            points = a[rows, None] + u * (b - a)[rows, None] + v * (c - a)[rows, None]
            samples.append(points.reshape(-1, 3))
            owners.append(np.repeat(rows, points.shape[1]))
        self._tree = cKDTree(np.vstack(samples))
        self._owner = np.concatenate(owners)

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance to the surface, the triangle that is nearest and the shares of its corners."""
        points = np.asarray(points, dtype=float)
        count = min(_CANDIDATES, len(self._owner))
        found = self._tree.query(points, k=count)[1].reshape(len(points), count)
        best = np.full(len(points), np.inf)
        triangle = np.zeros(len(points), dtype=int)
        shares = np.zeros((len(points), 3))
        for column in range(count):
            candidate = self._owner[found[:, column]]
            weights = _barycentric_shares(points, self.corners[candidate])
            closest = np.einsum("nk,nkj->nj", weights, self.corners[candidate])
            distance = np.linalg.norm(points - closest, axis=1)
            closer = distance < best
            best[closer], triangle[closer], shares[closer] = distance[closer], candidate[closer], weights[closer]
        return best, triangle, shares


def _barycentric_shares(p: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Corner shares of the point nearest to ``p[i]`` on triangle ``corners[i]``.

    Method: C. Ericson, Real-Time Collision Detection, section 5.1.5.
    """
    a, b, c = corners.transpose(1, 0, 2)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-30)

    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    v, w = ratio(vb, va + vb + vc), ratio(vc, va + vb + vc)
    along_bc, along_ac, along_ab = (
        ratio(d4 - d3, (d4 - d3) + (d5 - d6)), ratio(d2, d2 - d6), ratio(d1, d1 - d3))
    zero, one = np.zeros(len(p)), np.ones(len(p))
    # Later regions take precedence, matching the order of the scalar algorithm.
    regions = (
        (np.ones(len(p), dtype=bool), (1.0 - v - w, v, w)),
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (zero, 1.0 - along_bc, along_bc)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1.0 - along_ac, zero, along_ac)),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1.0 - along_ab, along_ab, zero)),
        ((d6 >= 0) & (d5 <= d6), (zero, zero, one)),
        ((d3 >= 0) & (d4 <= d3), (zero, one, zero)),
        ((d1 <= 0) & (d2 <= 0), (one, zero, zero)),
    )
    out = np.zeros((len(p), 3))
    for mask, values in regions:
        out[mask] = np.column_stack(values)[mask]
    return out


def surface_deviation(shape: Any, points_nx3: np.ndarray, *, tolerance: float = 0.002) -> np.ndarray:
    """Distance from every point to the surface of a CadQuery *shape* (tessellated to *tolerance*)."""
    vertices, faces = shape.tessellate(tolerance, 0.05)
    corners = np.array([(v.x, v.y, v.z) for v in vertices], dtype=float)[np.asarray(faces, dtype=int)]
    return SurfacePoints(corners).nearest(points_nx3)[0]
