# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Whether the triangles around a vertex cross each other after a change."""

from __future__ import annotations

import numpy as np
from numba import njit

from .half_edges import previous_in_face
from .source_surface import SMOOTH
from .triangles import triangle_normal


@njit(cache=True)
def _pierces(p, q, t):
    """Whether the segment from ``p`` to ``q`` crosses triangle ``t`` (3 x 3)."""
    n = triangle_normal(t[0, 0], t[0, 1], t[0, 2], t[1, 0], t[1, 1], t[1, 2], t[2, 0], t[2, 1], t[2, 2])
    side_p = (p[0] - t[0, 0]) * n[0] + (p[1] - t[0, 1]) * n[1] + (p[2] - t[0, 2]) * n[2]
    side_q = (q[0] - t[0, 0]) * n[0] + (q[1] - t[0, 1]) * n[1] + (q[2] - t[0, 2]) * n[2]
    if side_p * side_q >= 0.0:
        return False
    share = side_p / (side_p - side_q)
    x, y, z = p[0] + share * (q[0] - p[0]), p[1] + share * (q[1] - p[1]), p[2] + share * (q[2] - p[2])
    for k in range(3):
        a, b = t[k], t[(k + 1) % 3]
        m = triangle_normal(a[0], a[1], a[2], b[0], b[1], b[2], x, y, z)
        if m[0] * n[0] + m[1] * n[1] + m[2] * n[2] < 0.0:
            return False
    return True


@njit(cache=True)
def triangles_cross(ids, shapes, i, j):
    """Whether two triangles that share at most one vertex cross each other."""
    shared, at_i, at_j = 0, 0, 0
    for k in range(3):
        for m in range(3):
            if ids[i, k] == ids[j, m]:
                shared, at_i, at_j = shared + 1, k, m
    if shared > 1:
        return False
    for k in range(3):
        # Edges at the shared vertex touch the other triangle there.
        if shared == 0 or k == (at_i + 1) % 3:
            if _pierces(shapes[i, k], shapes[i, (k + 1) % 3], shapes[j]):
                return True
        if shared == 0 or k == (at_j + 1) % 3:
            if _pierces(shapes[j, k], shapes[j, (k + 1) % 3], shapes[i]):
                return True
    return False


@njit(cache=True)
def gather_triangles(mesh, vertex, skip_one, skip_two, listed, ids, shapes, count):
    """Add the triangles around ``vertex`` to a patch; returns the new count, or -1 when the patch is full."""
    first = np.int64(mesh.outgoing[vertex])
    h = first
    while True:
        face = h // 3
        known = face == skip_one or face == skip_two
        for index in range(count):
            known = known or listed[index] == face
        if not known:
            if count >= len(listed):
                return -1
            listed[count] = face
            for k in range(3):
                ids[count, k] = mesh.corners[3 * face + k]
                shapes[count, k] = mesh.points[ids[count, k]]
            count += 1
        h = np.int64(mesh.twin[previous_in_face(h)])
        if h < 0 or h == first:
            return count


@njit(cache=True)
def folds(mesh, a, b, ring_a, size_a, ring_b, size_b, skip_one, skip_two, x, y, z, listed, ids, shapes):
    """Whether triangles cross near a sharp edge once vertices ``a`` and ``b`` have moved to ``(x, y, z)``.

    Smooth regions cannot fold, because every change there keeps the triangle
    normals. At a sharp edge the two sides can pass through each other.
    """
    sharp = mesh.kind[a] != SMOOTH or mesh.kind[b] != SMOOTH
    for ring, size in ((ring_a, size_a), (ring_b, size_b)):
        for index in range(size):
            sharp = sharp or mesh.kind[ring[index]] != SMOOTH
    if not sharp:
        return False
    count = 0
    for ring, size in ((ring_a, size_a), (ring_b, size_b)):
        for index in range(size):
            count = gather_triangles(mesh, ring[index], skip_one, skip_two, listed, ids, shapes, count)
            if count < 0:
                return True
    for i in range(count):
        for k in range(3):
            if ids[i, k] == a or ids[i, k] == b:
                ids[i, k] = a
                shapes[i, k, 0], shapes[i, k, 1], shapes[i, k, 2] = x, y, z
    for i in range(count):
        if ids[i, 0] != a and ids[i, 1] != a and ids[i, 2] != a:
            continue
        for j in range(count):
            if j != i and triangles_cross(ids, shapes, i, j):
                return True
    return False


def empty_patch():
    """Work arrays for the triangles around a change."""
    return np.empty(512, np.int64), np.empty((512, 3), np.int64), np.empty((512, 3, 3))
