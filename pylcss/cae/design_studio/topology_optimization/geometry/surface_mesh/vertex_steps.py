# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The steps of the remeshing that move vertices: smoothing, and fitting to the source surface."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .folding import folds
from .half_edges import LARGEST_RING, next_in_face, previous_in_face, vertex_ring
from .source_surface import CORNER, CREASE, SMOOTH, near_crease, near_source, project_on_source, slide_on_crease
from .triangles import move_quality, triangle_normal


@njit(cache=True, parallel=True)
def smoothed_positions(mesh, source, vertex_count, moved, anchors, deviation):
    """Average of the neighbors, projected back to the source surface or crease."""
    points, corners, twin, outgoing = mesh.points, mesh.corners, mesh.twin, mesh.outgoing
    blocks = min(vertex_count, 256)
    for block in prange(blocks):
        spokes, ring = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
        for vertex in range(block * vertex_count // blocks, (block + 1) * vertex_count // blocks):
            moved[vertex], anchors[vertex] = points[vertex], -1
            first = np.int64(outgoing[vertex])
            kind = mesh.kind[vertex]
            if first < 0 or not mesh.alive[first // 3] or corners[first] != vertex or kind >= CORNER:
                continue
            x = y = z = total = 0.0
            rail = np.int64(-1)
            h = first
            while True:
                back = np.int64(previous_in_face(h))
                following = np.int64(twin[back])
                b, c = corners[next_in_face(h)], corners[back]
                if kind == CREASE:
                    if mesh.crease[h] >= 0:
                        rail = np.int64(mesh.crease[h])
                        x, y, z, total = x + points[b, 0], y + points[b, 1], z + points[b, 2], total + 1.0
                    if following < 0:
                        x, y, z, total = x + points[c, 0], y + points[c, 1], z + points[c, 2], total + 1.0
                else:
                    # Weighting triangle centers by area evens out the triangle sizes.
                    n = triangle_normal(points[vertex, 0], points[vertex, 1], points[vertex, 2],
                                        points[b, 0], points[b, 1], points[b, 2],
                                        points[c, 0], points[c, 1], points[c, 2])
                    area = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                    x += area * (points[vertex, 0] + points[b, 0] + points[c, 0]) / 3.0
                    y += area * (points[vertex, 1] + points[b, 1] + points[c, 1]) / 3.0
                    z += area * (points[vertex, 2] + points[b, 2] + points[c, 2]) / 3.0
                    total += area
                h = following
                if h < 0 or h == first:
                    break
            if total <= 0.0:
                continue
            x, y, z = x / total, y / total, z / total
            if kind == CREASE:
                x, y, z, _, place = slide_on_crease(source, rail, x, y, z)
                place //= 3
            else:
                x, y, z, _, place = project_on_source(source, mesh.anchor[vertex], x, y, z)
            count, _ = vertex_ring(vertex, corners, twin, outgoing, spokes, ring)
            if (count < 0 or not near_source(mesh, source, spokes, count, -1, -1, x, y, z, place, deviation)
                    or not near_crease(mesh, source, spokes, count, -1, x, y, z, deviation)):
                continue
            moved[vertex, 0], moved[vertex, 1], moved[vertex, 2] = x, y, z
            anchors[vertex] = place


@njit(cache=True, parallel=True)
def fitted_positions(mesh, source, vertex_count, moved, anchors, largest):
    """Vertices shifted so the triangles lie half inside and half outside the source.

    Triangles with all vertices on a curved surface cut its bulges off, which
    shrinks a solid. On a quadratic surface the mean gap is 3/4 of the gap at the
    triangle center; each vertex moves by that much along its normal.
    """
    points, corners, twin, outgoing = mesh.points, mesh.corners, mesh.twin, mesh.outgoing
    blocks = min(vertex_count, 256)
    for block in prange(blocks):
        for vertex in range(block * vertex_count // blocks, (block + 1) * vertex_count // blocks):
            anchors[vertex] = -1
            first = np.int64(outgoing[vertex])
            if (first < 0 or not mesh.alive[first // 3] or corners[first] != vertex
                    or mesh.kind[vertex] != SMOOTH):
                continue
            nx = ny = nz = gap = total = 0.0
            h = first
            while True:
                a, b, c = points[vertex], points[corners[next_in_face(h)]], points[corners[previous_in_face(h)]]
                n = triangle_normal(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])
                x, y, z = (a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0
                q = project_on_source(source, mesh.anchor[vertex], x, y, z)
                gap += (q[0] - x) * n[0] + (q[1] - y) * n[1] + (q[2] - z) * n[2]
                total += math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                nx, ny, nz = nx + n[0], ny + n[1], nz + n[2]
                h = np.int64(twin[previous_in_face(h)])
                if h == first:
                    break
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length <= 0.0:
                continue
            shift = min(largest, max(-largest, 0.75 * gap / total)) / length
            moved[vertex, 0] = points[vertex, 0] + shift * nx
            moved[vertex, 1] = points[vertex, 1] + shift * ny
            moved[vertex, 2] = points[vertex, 2] + shift * nz
            anchors[vertex] = mesh.anchor[vertex]


@njit(cache=True)
def move_vertices(mesh, vertex_count, moved, anchors, patch):
    """Apply the smoothed positions that keep the triangles around them valid."""
    spokes, ring = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
    for vertex in range(vertex_count):
        if anchors[vertex] < 0:
            continue
        x, y, z = moved[vertex, 0], moved[vertex, 1], moved[vertex, 2]
        count, size = vertex_ring(vertex, mesh.corners, mesh.twin, mesh.outgoing, spokes, ring)
        if (count < 0 or move_quality(mesh.points, mesh.corners, spokes, count, -1, -1, x, y, z) < 1.0
                or folds(mesh, vertex, vertex, ring, size, ring, 0, -1, -1, x, y, z, *patch)):
            continue
        mesh.points[vertex, 0], mesh.points[vertex, 1], mesh.points[vertex, 2] = x, y, z
        mesh.anchor[vertex] = anchors[vertex]
