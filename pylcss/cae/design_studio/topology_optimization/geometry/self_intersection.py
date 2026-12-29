# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Find triangles of a surface mesh that cross each other."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .triangle_distance import build_tree

# Rounding allowance as a share of the size of the mesh
ROUNDING = 1e-10

def crossing_faces(vertices: np.ndarray, faces: np.ndarray, *, touching: bool = True,
                   allowed_depth: float = 0.0) -> np.ndarray:
    """Indices of the faces that cross another face.

    With *touching*, faces without a common node may not touch either. Faces with a common node may
    touch there, but nowhere else. Without it, faces may cross each other by *allowed_depth*.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if not len(faces):
        return np.empty(0, dtype=np.int64)
    corners = np.asarray(vertices, dtype=np.float64)[faces]
    low, high = corners.min(axis=1), corners.max(axis=1)
    size = float(np.max(high.max(axis=0) - low.min(axis=0)))
    tolerance = max(ROUNDING * size, 1e-12)
    depth = max(tolerance, allowed_depth)
    low, high = low - tolerance, high + tolerance
    return np.flatnonzero(_crossing(corners, faces, low, high, *build_tree(low, high), tolerance, depth, touching))


@njit(cache=True, parallel=True)
def _crossing(corners, faces, low, high, box_low, box_high, first, number, order, tolerance, depth, touching):
    found = np.zeros(len(faces), np.bool_)
    for a in prange(len(faces)):
        stack = [0]
        while stack:
            node = stack.pop()
            if not _boxes_meet(low[a], high[a], box_low[node], box_high[node]):
                continue
            if number[node] == 0:
                stack.append(first[node])
                stack.append(first[node] + 1)
                continue
            for b in order[first[node]:first[node] + number[node]]:
                if b <= a or not _boxes_meet(low[a], high[a], low[b], high[b]):
                    continue
                common = 0
                for i in range(3):
                    for j in range(3):
                        common += faces[a, i] == faces[b, j]
                if _cross(corners[a], corners[b], tolerance, tolerance if touching and common == 0 else -depth):
                    found[a] = found[b] = True
    return found


@njit(cache=True)
def _boxes_meet(low_a, high_a, low_b, high_b):
    for axis in range(3):
        if low_a[axis] > high_b[axis] or low_b[axis] > high_a[axis]:
            return False
    return True


@njit(cache=True)
def _cross(a, b, tolerance, limit):
    """Separating axis test of two triangles, which are apart from a gap of *limit*.

    Triangles in one plane are only separated by axes in that plane. Triangles in nearly one plane are
    also apart if such an axis shows a gap: the gap along the other axes can be smaller than the tolerance.
    """
    edges_a = _difference(a[1], a[0]), _difference(a[2], a[1]), _difference(a[0], a[2])
    edges_b = _difference(b[1], b[0]), _difference(b[2], b[1]), _difference(b[0], b[2])
    normal_a, normal_b = _product(edges_a[0], edges_a[1]), _product(edges_b[0], edges_b[1])
    in_one_plane = _thickness(normal_a, a, b) <= tolerance and _thickness(normal_b, a, b) <= tolerance
    if not in_one_plane:
        if _gap(normal_a, a, b) > limit or _gap(normal_b, a, b) > limit:
            return False
        for i in range(3):
            for j in range(3):
                if _gap(_product(edges_a[i], edges_b[j]), a, b) > limit:
                    return False
    for i in range(3):
        if (_gap(_product(normal_a, edges_a[i]), a, b) > limit
                or _gap(_product(normal_b, edges_b[i]), a, b) > limit):
            return False
    return True


@njit(cache=True)
def _difference(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@njit(cache=True)
def _product(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def _interval(axis, triangle, origin):
    low, high = np.inf, -np.inf
    for corner in range(3):
        value = 0.0
        for k in range(3):
            value += axis[k] * (triangle[corner, k] - origin[k])
        low, high = min(low, value), max(high, value)
    return low, high


@njit(cache=True)
def _thickness(axis, a, b):
    """Extent of both triangles along *axis*."""
    length = np.sqrt(axis[0]**2 + axis[1]**2 + axis[2]**2)
    if length == 0.0:
        return 0.0
    low_a, high_a = _interval(axis, a, a[0])
    low_b, high_b = _interval(axis, b, a[0])
    return (max(high_a, high_b) - min(low_a, low_b)) / length


@njit(cache=True)
def _gap(axis, a, b):
    """Distance between the triangles along *axis*. It is negative where they overlap."""
    length = np.sqrt(axis[0]**2 + axis[1]**2 + axis[2]**2)
    if length == 0.0:
        return -np.inf
    low_a, high_a = _interval(axis, a, a[0])
    low_b, high_b = _interval(axis, b, a[0])
    return max(low_a - high_b, low_b - high_a) / length
