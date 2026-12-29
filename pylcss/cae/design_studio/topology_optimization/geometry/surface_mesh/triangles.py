# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Normal and shape of triangles, and whether they stay valid when a vertex moves."""

from __future__ import annotations

import math

from numba import njit

from .half_edges import next_in_face, previous_in_face

# Triangles at least this good (1 = equilateral) are not improved further.
_GOOD_SHAPE = 0.5
# Triangles worse than this are slivers without a reliable normal.
SLIVER_SHAPE = 0.3
# Largest turn of a triangle normal in one collapse, flip or vertex move.
MINIMUM_NORMAL_COSINE = 0.5


@njit(cache=True, inline="always")
def triangle_normal(ax, ay, az, bx, by, bz, cx, cy, cz):
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx


@njit(cache=True, inline="always")
def triangle_shape(ax, ay, az, bx, by, bz, cx, cy, cz):
    """1 for an equilateral triangle, 0 for a collapsed one."""
    nx, ny, nz = triangle_normal(ax, ay, az, bx, by, bz, cx, cy, cz)
    edges = ((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2
             + (cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2
             + (ax - cx) ** 2 + (ay - cy) ** 2 + (az - cz) ** 2)
    return 3.4641016151377544 * math.sqrt(nx * nx + ny * ny + nz * nz) / edges if edges > 0.0 else 0.0


@njit(cache=True, inline="always")
def squared_distance(points, a, b):
    return ((points[a, 0] - points[b, 0]) ** 2 + (points[a, 1] - points[b, 1]) ** 2
            + (points[a, 2] - points[b, 2]) ** 2)


@njit(cache=True)
def move_quality(points, corners, spokes, count, skip_one, skip_two, x, y, z):
    """How well the triangles around a vertex survive its move to ``(x, y, z)``.

    0 when a triangle degenerates or turns too far, 1 when none gets worse than
    ``_GOOD_SHAPE``, and the worst shape relative to that limit in between.
    """
    quality = 1.0
    for index in range(count):
        h = spokes[index]
        if h // 3 == skip_one or h // 3 == skip_two:
            continue
        o, b, c = corners[h], corners[next_in_face(h)], corners[previous_in_face(h)]
        ox, oy, oz = points[o, 0], points[o, 1], points[o, 2]
        bx, by, bz = points[b, 0], points[b, 1], points[b, 2]
        cx, cy, cz = points[c, 0], points[c, 1], points[c, 2]
        shape = triangle_shape(x, y, z, bx, by, bz, cx, cy, cz)
        old_shape = triangle_shape(ox, oy, oz, bx, by, bz, cx, cy, cz)
        if shape <= 1e-6 < old_shape:
            return 0.0
        # The normal of a sliver is noise, so it cannot veto a better triangle.
        if old_shape > 1e-3:
            nx, ny, nz = triangle_normal(x, y, z, bx, by, bz, cx, cy, cz)
            mx, my, mz = triangle_normal(ox, oy, oz, bx, by, bz, cx, cy, cz)
            lengths = math.sqrt((nx * nx + ny * ny + nz * nz) * (mx * mx + my * my + mz * mz))
            if nx * mx + ny * my + nz * mz < MINIMUM_NORMAL_COSINE * lengths:
                return 0.0
        if shape < old_shape:
            quality = min(quality, shape / _GOOD_SHAPE)
    return quality
