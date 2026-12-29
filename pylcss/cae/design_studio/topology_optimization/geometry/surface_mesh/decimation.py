# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Fewer triangles for a surface, after Garland & Heckbert, SIGGRAPH 1997 (quadric error metrics)."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .half_edges import (
    LARGEST_RING,
    collapse_edge,
    compact_mesh,
    half_edges,
    is_collapsible,
    next_in_face,
    previous_in_face,
    vertex_ring,
)
from .triangles import SLIVER_SHAPE, move_quality, triangle_normal, triangle_shape

# Weight of the pull towards the source vertices, relative to the plane error.
# It spreads the vertices of flat regions, where every plane error is zero.
_POSITION_WEIGHT = 1e-3
# A small well-shaped triangle weighs at least this share of the mean triangle.
_SMALL_TRIANGLE_WEIGHT = 0.3
# Share of the remaining edges considered in one reduction pass, cheapest first.
_COLLAPSE_SHARE = 0.1
# Edges whose normals turn by more than 120 degrees are knife edges. Reduction
# holds them in place with this multiple of the weight of their triangles.
_KNIFE_COSINE, _KNIFE_WEIGHT = -0.5, 5.0


@njit(cache=True)
def _add_plane(q, nx, ny, nz, d, weight):
    """Add the squared distance to a plane to a quadric."""
    q[0] += weight * nx * nx
    q[1] += weight * nx * ny
    q[2] += weight * nx * nz
    q[3] += weight * nx * d
    q[4] += weight * ny * ny
    q[5] += weight * ny * nz
    q[6] += weight * ny * d
    q[7] += weight * nz * nz
    q[8] += weight * nz * d
    q[9] += weight * d * d


@njit(cache=True)
def _vertex_quadrics(points, corners, twin, vertex_count):
    """Area-weighted plane quadrics plus a weak pull to the source position."""
    quadrics = np.zeros((vertex_count, 10))
    total = 0.0
    for face in range(len(corners) // 3):
        a, b, c = corners[3 * face], corners[3 * face + 1], corners[3 * face + 2]
        nx, ny, nz = triangle_normal(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
                                     points[c, 0], points[c, 1], points[c, 2])
        total += math.sqrt(nx * nx + ny * ny + nz * nz) / 6.0
    smallest_weight = _SMALL_TRIANGLE_WEIGHT * total / (len(corners) // 3)
    for face in range(len(corners) // 3):
        a, b, c = corners[3 * face], corners[3 * face + 1], corners[3 * face + 2]
        nx, ny, nz = triangle_normal(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
                                     points[c, 0], points[c, 1], points[c, 2])
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length <= 0.0:
            continue
        # A third of the triangle per corner. Well-shaped small triangles get a
        # minimum weight, otherwise the ends of small features shrink unnoticed.
        area = length / 6.0 + smallest_weight * triangle_shape(
            points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
            points[c, 0], points[c, 1], points[c, 2])
        nx, ny, nz = nx / length, ny / length, nz / length
        d = -(nx * points[a, 0] + ny * points[a, 1] + nz * points[a, 2])
        pull = _POSITION_WEIGHT * area
        for vertex in (a, b, c):
            q = quadrics[vertex]
            x, y, z = points[vertex, 0], points[vertex, 1], points[vertex, 2]
            _add_plane(q, nx, ny, nz, d, area)
            q[0] += pull
            q[3] -= pull * x
            q[4] += pull
            q[6] -= pull * y
            q[7] += pull
            q[8] -= pull * z
            q[9] += pull * (x * x + y * y + z * z)
        # The two faces of a knife edge are almost parallel, so their planes do
        # not hold the edge itself. A plane across the face at the edge does.
        if triangle_shape(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
                          points[c, 0], points[c, 1], points[c, 2]) < SLIVER_SHAPE:
            continue
        for h in range(3 * face, 3 * face + 3):
            other = twin[h]
            if other < 0:
                continue
            u, v, w = corners[other], corners[next_in_face(other)], corners[previous_in_face(other)]
            mx, my, mz = triangle_normal(points[u, 0], points[u, 1], points[u, 2],
                                         points[v, 0], points[v, 1], points[v, 2],
                                         points[w, 0], points[w, 1], points[w, 2])
            size = math.sqrt(mx * mx + my * my + mz * mz)
            if size <= 0.0 or nx * mx + ny * my + nz * mz > _KNIFE_COSINE * size or triangle_shape(
                    points[u, 0], points[u, 1], points[u, 2], points[v, 0], points[v, 1], points[v, 2],
                    points[w, 0], points[w, 1], points[w, 2]) < SLIVER_SHAPE:
                continue
            ex, ey, ez = points[u, 0] - points[v, 0], points[u, 1] - points[v, 1], points[u, 2] - points[v, 2]
            ax, ay, az = ny * ez - nz * ey, nz * ex - nx * ez, nx * ey - ny * ex
            size = math.sqrt(ax * ax + ay * ay + az * az)
            ax, ay, az = ax / size, ay / size, az / size
            d = -(ax * points[u, 0] + ay * points[u, 1] + az * points[u, 2])
            for vertex in (u, v):
                _add_plane(quadrics[vertex], ax, ay, az, d, _KNIFE_WEIGHT * area)
    return quadrics


@njit(cache=True, inline="always")
def _quadric_value(q, x, y, z):
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y
            + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


@njit(cache=True)
def _best_position(points, quadrics, a, b, q):
    """Position of the merged vertex and its error."""
    for index in range(10):
        q[index] = quadrics[a, index] + quadrics[b, index]
    ax, ay, az = points[a, 0], points[a, 1], points[a, 2]
    bx, by, bz = points[b, 0], points[b, 1], points[b, 2]
    mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
    c00 = q[4] * q[7] - q[5] * q[5]
    c01 = q[2] * q[5] - q[1] * q[7]
    c02 = q[1] * q[5] - q[2] * q[4]
    determinant = q[0] * c00 + q[1] * c01 + q[2] * c02
    trace = q[0] + q[4] + q[7]
    if determinant > 1e-12 * trace * trace * trace:
        c11 = q[0] * q[7] - q[2] * q[2]
        c12 = q[1] * q[2] - q[0] * q[5]
        c22 = q[0] * q[4] - q[1] * q[1]
        x = -(c00 * q[3] + c01 * q[6] + c02 * q[8]) / determinant
        y = -(c01 * q[3] + c11 * q[6] + c12 * q[8]) / determinant
        z = -(c02 * q[3] + c12 * q[6] + c22 * q[8]) / determinant
        reach = (bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2
        if (x - mx) ** 2 + (y - my) ** 2 + (z - mz) ** 2 <= reach:
            return x, y, z, _quadric_value(q, x, y, z)
    best = (mx, my, mz, _quadric_value(q, mx, my, mz))
    for candidate in ((ax, ay, az), (bx, by, bz)):
        value = _quadric_value(q, candidate[0], candidate[1], candidate[2])
        if value < best[3]:
            best = (candidate[0], candidate[1], candidate[2], value)
    return best


@njit(cache=True, parallel=True)
def _update_costs(points, corners, twin, outgoing, alive, quadrics, locked, touched, latest, costs):
    """Error of every edge next to a vertex touched in pass ``latest``; infinity when it must stay."""
    face_total = len(corners) // 3
    blocks = min(face_total, 256)
    for block in prange(blocks):
        spokes_a, spokes_b = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
        ring_a, ring_b = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
        q = np.empty(10)
        for h in range(3 * (block * face_total // blocks), 3 * ((block + 1) * face_total // blocks)):
            if not alive[h // 3]:
                costs[h] = np.inf
                continue
            a, b = corners[h], corners[next_in_face(h)]
            if touched[a] != latest and touched[b] != latest:
                continue
            costs[h] = np.inf
            if twin[h] < h or locked[a] or locked[b]:
                continue
            count_a, size_a = vertex_ring(a, corners, twin, outgoing, spokes_a, ring_a)
            count_b, size_b = vertex_ring(b, corners, twin, outgoing, spokes_b, ring_b)
            if count_a < 0 or count_b < 0 or not is_collapsible(
                    h, corners, twin, outgoing, spokes_a, ring_a, size_a, ring_b, size_b):
                continue
            x, y, z, error = _best_position(points, quadrics, a, b, q)
            quality = min(move_quality(points, corners, spokes_a, count_a, h // 3, twin[h] // 3, x, y, z),
                          move_quality(points, corners, spokes_b, count_b, h // 3, twin[h] // 3, x, y, z))
            if quality > 0.0:
                costs[h] = max(error, 0.0) / (quality * quality)


@njit(cache=True)
def _collapse_edges(points, corners, twin, outgoing, alive, quadrics, touched, current, order, limit):
    """Collapse up to ``limit`` of the ordered edges whose surroundings are unchanged in this pass."""
    spokes, ring = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
    q = np.empty(10)
    done = 0
    for h in order:
        if done >= limit:
            break
        a, b = corners[h], corners[next_in_face(h)]
        if not alive[h // 3] or touched[a] == current or touched[b] == current:
            continue
        x, y, z, _ = _best_position(points, quadrics, a, b, q)
        count, _ = vertex_ring(b, corners, twin, outgoing, spokes, ring)
        collapse_edge(h, corners, twin, outgoing, alive, spokes, count)
        points[a, 0], points[a, 1], points[a, 2] = x, y, z
        quadrics[a] = q
        done += 1
        touched[a] = current
        _, size = vertex_ring(a, corners, twin, outgoing, spokes, ring)
        for index in range(size):
            touched[ring[index]] = current
    return done


def decimate_surface(vertices, faces, target_faces: int):
    """Reduce a surface to about ``target_faces`` triangles without changing its topology.

    Boundary vertices stay in place. The result keeps more triangles than
    requested when no further edge can be collapsed safely.
    """
    points = np.array(vertices, dtype=np.float64)
    corners = np.array(faces, dtype=np.int32)
    face_count, target = len(corners), max(4, int(target_faces))
    if face_count <= target:
        return points, corners.astype(np.int64)
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    points -= centre
    twin, outgoing, locked = half_edges(corners, len(points))
    border = twin.reshape(-1, 3) < 0
    locked[corners[border]] = True
    locked[np.roll(corners, -1, axis=1)[border]] = True
    corners = corners.ravel()
    alive = np.ones(face_count, dtype=np.bool_)
    quadrics = _vertex_quadrics(points, corners, twin, len(points))
    touched = np.zeros(len(points), dtype=np.int32)
    costs = np.empty(len(corners))
    latest = 0
    while face_count > target:
        _update_costs(points, corners, twin, outgoing, alive, quadrics, locked, touched, latest, costs)
        # Each pass takes the cheapest edges only, so the order stays close to
        # always collapsing the cheapest edge.
        sample = costs[::max(1, len(costs) // 200_000)]
        sample = sample[np.isfinite(sample)]
        limit = np.quantile(sample, _COLLAPSE_SHARE) if len(sample) > 1000 else np.inf
        chosen = np.flatnonzero((costs <= limit) & (costs < np.inf))
        if not len(chosen):
            break
        chosen = chosen[np.argsort(costs[chosen], kind="stable")]
        latest += 1
        removed = 2 * _collapse_edges(points, corners, twin, outgoing, alive, quadrics, touched, latest, chosen,
                                      (face_count - target + 1) // 2)
        face_count -= removed
    return compact_mesh(points + centre, corners.reshape(-1, 3)[alive])
