# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Exact signed distance to a closed triangle mesh.

The nearest triangle comes from a tree of bounding boxes. The sign comes from the angle-weighted
normal of the nearest face, edge or vertex (Baerentzen and Aanaes, IEEE TVCG 11(3), 2005), so it is
right at sharp edges too.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: Triangles in a leaf of the tree.
LEAF = 4


#: Nodes between two exact distances far from the surface.
COARSE_STEP = 4


@njit(cache=True, nogil=True)
def build_tree(lower, upper):
    """Return box corners, children (or first triangle and count) and the triangle order."""
    count = len(lower)
    centers = 0.5 * (lower + upper)
    order = np.arange(count)
    size = 2 * count + 1
    box_low, box_high = np.empty((size, 3)), np.empty((size, 3))
    first, number = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
    ranges = [(0, 0, count)]
    used = 1
    while ranges:
        node, start, stop = ranges.pop()
        for d in range(3):
            low, high, center_low, center_high = np.inf, -np.inf, np.inf, -np.inf
            for i in range(start, stop):
                low, high = min(low, lower[order[i], d]), max(high, upper[order[i], d])
            box_low[node, d], box_high[node, d] = low, high
        if stop - start <= LEAF:
            first[node], number[node] = start, stop - start
            continue
        widest, axis = -1.0, 0
        for d in range(3):
            center_low, center_high = np.inf, -np.inf
            for i in range(start, stop):
                value = centers[order[i], d]
                center_low, center_high = min(center_low, value), max(center_high, value)
            if center_high - center_low > widest:
                widest, axis = center_high - center_low, d
        part = order[start:stop].copy()
        order[start:stop] = part[np.argsort(centers[part, axis])]
        middle = (start + stop) // 2
        first[node] = used
        ranges.append((used, start, middle))
        ranges.append((used + 1, middle, stop))
        used += 2
    return box_low[:used].copy(), box_high[:used].copy(), first[:used].copy(), number[:used].copy(), order


@njit(cache=True, nogil=True, inline="always")
def _box_distance(p, low, high):
    total = 0.0
    for d in range(3):
        gap = max(low[d] - p[d], p[d] - high[d], 0.0)
        total += gap * gap
    return total


@njit(cache=True, nogil=True)
def _closest_on_triangle(p, a, b, c, closest):
    """Write the closest point; return the feature: 0 face, 1-3 edge ab, bc, ca, 4-6 corner a, b, c.

    After Ericson, Real-Time Collision Detection, section 5.1.5.
    """
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        closest[:] = a
        return 4
    bpx, bpy, bpz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        closest[:] = b
        return 5
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3)
        closest[0], closest[1], closest[2] = a[0] + t * abx, a[1] + t * aby, a[2] + t * abz
        return 1
    cpx, cpy, cpz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        closest[:] = c
        return 6
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6)
        closest[0], closest[1], closest[2] = a[0] + t * acx, a[1] + t * acy, a[2] + t * acz
        return 3
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        for d in range(3):
            closest[d] = b[d] + t * (c[d] - b[d])
        return 2
    scale = 1.0 / (va + vb + vc)
    v, w = vb * scale, vc * scale
    closest[0] = a[0] + abx * v + acx * w
    closest[1] = a[1] + aby * v + acy * w
    closest[2] = a[2] + abz * v + acz * w
    return 0


@njit(cache=True, nogil=True)
def _signed_distance(p, limit, corners, normals, box_low, box_high, first, number, stack, trial, closest):
    """Signed distance of ``p``; ``limit`` is a squared upper bound of its size."""
    best, best_face, best_feature = limit, -1, 0
    stack[0] = 0
    depth = 1
    while depth:
        depth -= 1
        node = stack[depth]
        if _box_distance(p, box_low[node], box_high[node]) > best:
            continue
        if number[node]:
            for face in range(first[node], first[node] + number[node]):
                feature = _closest_on_triangle(p, corners[face, 0], corners[face, 1], corners[face, 2], trial)
                squared = (p[0] - trial[0]) ** 2 + (p[1] - trial[1]) ** 2 + (p[2] - trial[2]) ** 2
                if squared < best or best_face < 0 and squared <= best:
                    best, best_face, best_feature = squared, face, feature
                    closest[:] = trial
            continue
        left, right = first[node], first[node] + 1
        if _box_distance(p, box_low[left], box_high[left]) < _box_distance(p, box_low[right], box_high[right]):
            left, right = right, left
        stack[depth], stack[depth + 1] = left, right
        depth += 2
    normal = normals[best_face, best_feature]
    side = ((p[0] - closest[0]) * normal[0] + (p[1] - closest[1]) * normal[1] + (p[2] - closest[2]) * normal[2])
    return -np.sqrt(best) if side > 0.0 else np.sqrt(best)


@njit(cache=True, parallel=True, nogil=True)
def _measure_points(points, tree, corners, normals, distances, closest):
    for block in prange((len(points) + 1023) // 1024):
        stack, trial = np.empty(128, dtype=np.int64), np.empty(3)
        for i in range(1024 * block, min(1024 * (block + 1), len(points))):
            distances[i] = _signed_distance(points[i], np.inf, corners, normals, *tree, stack, trial, closest[i])


@njit(cache=True, parallel=True, nogil=True)
def _measure_grid(x, y, z, tree, corners, normals, out):
    step = 1.0001 * abs(z[1] - z[0]) if len(z) > 1 else 0.0
    slack = 1e-9 * (abs(z[-1] - z[0]) + 1.0)
    for column in prange(len(x) * len(y)):
        i, j = column // len(y), column % len(y)
        stack, trial, closest, p = np.empty(128, dtype=np.int64), np.empty(3), np.empty(3), np.empty(3)
        p[0], p[1] = x[i], y[j]
        distance = np.inf
        for k in range(len(z)):
            p[2] = z[k]
            # The distance changes by at most one step from a sample to the next.
            bound = (abs(distance) + step + slack) ** 2
            distance = _signed_distance(p, bound, corners, normals, *tree, stack, trial, closest)
            out[i, j, k] = distance


@njit(cache=True, parallel=True, nogil=True)
def _measure_near_surface(x, y, z, ix, iy, iz, coarse, band, tree, corners, normals, out):
    """Interpolate between the ``coarse`` nodes where the surface is farther than ``band``."""
    columns = len(iy) - 1
    for block in prange((len(ix) - 1) * columns):
        a, b = block // columns, block % columns
        stack, trial, closest, p = np.empty(128, dtype=np.int64), np.empty(3), np.empty(3), np.empty(3)
        i0, i1, j0, j1 = ix[a], ix[a + 1], iy[b], iy[b + 1]
        i_end, j_end = i1 + (a == len(ix) - 2), j1 + (b == columns - 1)
        for c in range(len(iz) - 1):
            k0, k1 = iz[c], iz[c + 1]
            k_end = k1 + (c == len(iz) - 2)
            nearest = np.inf
            for n in range(8):
                nearest = min(nearest, abs(coarse[a + (n & 1), b + (n >> 1 & 1), c + (n >> 2)]))
            across = np.sqrt((x[i1] - x[i0]) ** 2 + (y[j1] - y[j0]) ** 2 + (z[k1] - z[k0]) ** 2)
            exact = nearest <= band + across
            for i in range(i0, i_end):
                u = (i - i0) / (i1 - i0)
                for j in range(j0, j_end):
                    v = (j - j0) / (j1 - j0)
                    if exact:
                        p[0], p[1] = x[i], y[j]
                        distance = abs(coarse[a, b, c]) + across
                        for k in range(k0, k_end):
                            p[2] = z[k]
                            bound = (1.0001 * (abs(distance) + abs(z[k] - z[k - 1] if k > k0 else 0.0)) + 1e-9) ** 2
                            distance = _signed_distance(p, bound, corners, normals, *tree, stack, trial, closest)
                            out[i, j, k] = distance
                        continue
                    low = ((1 - u) * ((1 - v) * coarse[a, b, c] + v * coarse[a, b + 1, c])
                           + u * ((1 - v) * coarse[a + 1, b, c] + v * coarse[a + 1, b + 1, c]))
                    high = ((1 - u) * ((1 - v) * coarse[a, b, c + 1] + v * coarse[a, b + 1, c + 1])
                            + u * ((1 - v) * coarse[a + 1, b, c + 1] + v * coarse[a + 1, b + 1, c + 1]))
                    for k in range(k0, k_end):
                        out[i, j, k] = low + (high - low) * (k - k0) / (k1 - k0)


class TriangleDistance:
    """Signed distance, positive inside, to a closed and consistently oriented mesh."""

    def __init__(self, vertices, faces):
        vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
        corners = vertices[faces]
        face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        length = np.linalg.norm(face_normals, axis=1)
        valid = length > 0.0
        faces, corners, face_normals = faces[valid], corners[valid], face_normals[valid] / length[valid, None]
        if not len(faces):
            raise ValueError("The surface has no triangles.")
        normals = np.empty((len(faces), 7, 3))
        normals[:, 0] = face_normals
        edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1), axis=-1).reshape(-1, 2)
        _, edge = np.unique(edges[:, 0] * len(vertices) + edges[:, 1], return_inverse=True)
        edge_normals = _sum_by_index(edge, np.repeat(face_normals, 3, axis=0), int(edge.max()) + 1)
        normals[:, 1:4] = edge_normals[edge].reshape(-1, 3, 3)
        ahead, behind = np.roll(corners, -1, axis=1) - corners, np.roll(corners, 1, axis=1) - corners
        cosine = np.einsum("ijk,ijk->ij", ahead, behind) / (
            np.linalg.norm(ahead, axis=2) * np.linalg.norm(behind, axis=2))
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        vertex_normals = _sum_by_index(faces.ravel(), (angle[:, :, None] * face_normals[:, None]).reshape(-1, 3),
                                       len(vertices))
        normals[:, 4:7] = vertex_normals[faces]
        *tree, order = build_tree(corners.min(axis=1), corners.max(axis=1))
        self._tree, self._corners, self._normals = tuple(tree), corners[order], normals[order]

    def at_points(self, points) -> np.ndarray:
        """Signed distance at points."""
        return self._measure(points)[0]

    def closest_points(self, points) -> np.ndarray:
        """Nearest point on the surface to each point."""
        return self._measure(points)[1]

    def _measure(self, points):
        points = np.ascontiguousarray(np.asarray(points, dtype=float).reshape(-1, 3))
        distances, closest = np.empty(len(points)), np.empty((len(points), 3))
        _measure_points(points, self._tree, self._corners, self._normals, distances, closest)
        return distances, closest

    def on_grid(self, axes, band: float | None = None) -> np.ndarray:
        """Signed distance at every node of a regular grid.

        With a ``band`` the distance is exact only up to this size. Farther from the surface it is
        interpolated between every fourth node, which is several times faster.
        """
        axes = [np.ascontiguousarray(np.asarray(axis, dtype=float)) for axis in axes]
        result = np.empty([len(axis) for axis in axes], dtype=np.float32)
        if band is None or min(result.shape) <= 2 * COARSE_STEP:
            _measure_grid(*axes, self._tree, self._corners, self._normals, result)
            return result
        nodes = [np.append(np.arange(0, len(axis) - 1, COARSE_STEP), len(axis) - 1) for axis in axes]
        coarse = self.on_grid([axis[index] for axis, index in zip(axes, nodes)]).astype(float)
        _measure_near_surface(*axes, *nodes, coarse, float(band), self._tree, self._corners, self._normals, result)
        return result


def _sum_by_index(index, values, count) -> np.ndarray:
    return np.stack([np.bincount(index, weights=values[:, d], minlength=count) for d in range(3)], axis=1)


__all__ = ["TriangleDistance"]
