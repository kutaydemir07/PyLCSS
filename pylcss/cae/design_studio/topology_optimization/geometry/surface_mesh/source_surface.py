# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The surface before remeshing: its creases, and the closest points on them and on its triangles."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .half_edges import next_in_face, previous_in_face
from .triangles import SLIVER_SHAPE, triangle_normal, triangle_shape

# Vertex kinds, from free to fixed. A pinched vertex joins several fans of triangles.
SMOOTH, CREASE, CORNER, PINCHED = 0, 1, 2, 3


@njit(cache=True)
def _closest_on_triangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    """Barycentric weights of the closest point of a triangle (Ericson, Real-Time Collision Detection)."""
    abx, aby, abz, acx, acy, acz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
    d1 = abx * (px - ax) + aby * (py - ay) + abz * (pz - az)
    d2 = acx * (px - ax) + acy * (py - ay) + acz * (pz - az)
    if d1 <= 0.0 and d2 <= 0.0:
        return 1.0, 0.0, 0.0
    d3 = abx * (px - bx) + aby * (py - by) + abz * (pz - bz)
    d4 = acx * (px - bx) + acy * (py - by) + acz * (pz - bz)
    if d3 >= 0.0 and d4 <= d3:
        return 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3) if d1 > d3 else 0.0
        return 1.0 - t, t, 0.0
    d5 = abx * (px - cx) + aby * (py - cy) + abz * (pz - cz)
    d6 = acx * (px - cx) + acy * (py - cy) + acz * (pz - cz)
    if d6 >= 0.0 and d5 <= d6:
        return 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6) if d2 > d6 else 0.0
        return 1.0 - t, 0.0, t
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 >= d3 and d5 >= d6:
        rest = (d4 - d3) + (d5 - d6)
        t = (d4 - d3) / rest if rest > 0.0 else 0.0
        return 0.0, 1.0 - t, t
    total = va + vb + vc
    if total <= 0.0:
        return 1.0, 0.0, 0.0
    return va / total, vb / total, vc / total


@njit(cache=True)
def _on_face(source, face, x, y, z):
    """Closest point of one source triangle: position, squared distance and weights."""
    a, b, c = source.corners[3 * face], source.corners[3 * face + 1], source.corners[3 * face + 2]
    p = source.points
    u, v, w = _closest_on_triangle(x, y, z, p[a, 0], p[a, 1], p[a, 2], p[b, 0], p[b, 1], p[b, 2],
                                   p[c, 0], p[c, 1], p[c, 2])
    qx = u * p[a, 0] + v * p[b, 0] + w * p[c, 0]
    qy = u * p[a, 1] + v * p[b, 1] + w * p[c, 1]
    qz = u * p[a, 2] + v * p[b, 2] + w * p[c, 2]
    return qx, qy, qz, (qx - x) ** 2 + (qy - y) ** 2 + (qz - z) ** 2, u, v, w


@njit(cache=True)
def project_on_source(source, face, x, y, z):
    """Closest point of the source surface, walking from triangle to triangle.

    The walk stays on the same side of a thin wall, where the nearest triangle
    may belong to the opposite side. Returns position, squared distance, triangle.
    """
    qx, qy, qz, best, u, v, w = _on_face(source, face, x, y, z)
    for _ in range(200):
        if u > 0.0 and v > 0.0 and w > 0.0:
            break
        start, improved = face, False
        for corner, weight in ((0, u), (1, v), (2, w)):
            if weight <= 0.0:
                continue
            first = source.outgoing[source.corners[3 * start + corner]]
            h = first
            while True:
                trial = _on_face(source, h // 3, x, y, z)
                if trial[3] < best * (1.0 - 1e-12):
                    qx, qy, qz, best, u, v, w = trial
                    face, improved = h // 3, True
                h = source.twin[previous_in_face(h)]
                if h < 0 or h == first:
                    break
        if not improved:
            break
    return qx, qy, qz, best, face


@njit(cache=True)
def _on_segment(source, h, x, y, z):
    a, b = source.corners[h], source.corners[next_in_face(h)]
    p = source.points
    dx, dy, dz = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1], p[b, 2] - p[a, 2]
    length = dx * dx + dy * dy + dz * dz
    t = ((x - p[a, 0]) * dx + (y - p[a, 1]) * dy + (z - p[a, 2]) * dz) / length if length > 0.0 else 0.0
    t = min(1.0, max(0.0, t))
    qx, qy, qz = p[a, 0] + t * dx, p[a, 1] + t * dy, p[a, 2] + t * dz
    return qx, qy, qz, (qx - x) ** 2 + (qy - y) ** 2 + (qz - z) ** 2, t


@njit(cache=True)
def slide_on_crease(source, h, x, y, z):
    """Closest point of the source crease through half-edge ``h``, walking along the crease."""
    qx, qy, qz, best, t = _on_segment(source, h, x, y, z)
    for _ in range(200):
        if 0.0 < t < 1.0:
            break
        end = source.corners[h] if t <= 0.0 else source.corners[next_in_face(h)]
        if source.kind[end] != CREASE:
            break
        following = _other_crease(source.corners, source.twin, source.outgoing, source.crease, end, h)
        if following < 0:
            break
        trial = _on_segment(source, following, x, y, z)
        if trial[3] >= best * (1.0 - 1e-12):
            break
        qx, qy, qz, best, t = trial
        h = following
    return qx, qy, qz, best, h


@njit(cache=True)
def _other_crease(corners, twin, outgoing, crease, vertex, known):
    """A crease half-edge at ``vertex`` that is not the edge of ``known``, or -1."""
    first = outgoing[vertex]
    h = np.int64(first)
    while True:
        for half in (h, np.int64(previous_in_face(h))):
            if crease[half] >= 0 and half != known and twin[half] != known:
                return half
        h = np.int64(twin[previous_in_face(h)])
        if h < 0 or h == first:
            return np.int64(-1)


@njit(cache=True)
def find_creases(points, corners, twin, outgoing, pinched, crease_cosine):
    """Crease half-edges and vertex kinds of a surface."""
    crease = np.full(len(corners), -1, np.int32)
    kind = np.zeros(len(points), np.int8)
    normals = np.zeros((len(corners) // 3, 3))
    trust = np.empty(len(normals))
    for face in range(len(normals)):
        a, b, c = corners[3 * face], corners[3 * face + 1], corners[3 * face + 2]
        trust[face] = triangle_shape(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
                                     points[c, 0], points[c, 1], points[c, 2])
        nx, ny, nz = triangle_normal(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2],
                                     points[c, 0], points[c, 1], points[c, 2])
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length > 0.0:
            normals[face, 0], normals[face, 1], normals[face, 2] = nx / length, ny / length, nz / length
    # The normal of a sliver is noise and would show creases that are not there.
    # It takes the normal of its best neighbor; the passes cross rows of slivers.
    for _ in range(4):
        for face in range(len(normals)):
            if trust[face] >= SLIVER_SHAPE:
                continue
            best = -1
            for h in range(3 * face, 3 * face + 3):
                neighbour = twin[h] // 3 if twin[h] >= 0 else -1
                if neighbour >= 0 and trust[neighbour] > (trust[face] if best < 0 else trust[best]):
                    best = neighbour
            if best >= 0:
                normals[face], trust[face] = normals[best], trust[best]
    for h in range(len(corners)):
        other = twin[h]
        if other < 0:
            crease[h] = h
        elif other > h:
            one, two = normals[h // 3], normals[other // 3]
            if one[0] * two[0] + one[1] * two[1] + one[2] * two[2] < crease_cosine:
                crease[h] = crease[other] = h
    for vertex in range(len(points)):
        first = outgoing[vertex]
        if first < 0:
            continue
        # A vertex on one crease may move along it: the distance checks keep its
        # bends. Where a crease ends or several meet the vertex is fixed.
        count = 0
        h = np.int64(first)
        while True:
            back = previous_in_face(h)
            count += (crease[h] >= 0) + (twin[back] < 0)
            h = np.int64(twin[back])
            if h < 0 or h == first:
                break
        kind[vertex] = SMOOTH if count == 0 else CREASE if count == 2 else CORNER
        if pinched[vertex]:
            kind[vertex] = PINCHED
    return crease, kind


@njit(cache=True)
def near_source(mesh, source, spokes, count, skip_one, skip_two, x, y, z, face, limit):
    """Whether triangle centers and edge middles around a vertex at ``(x, y, z)`` stay near the source."""
    points, corners = mesh.points, mesh.corners
    for index in range(count):
        h = spokes[index]
        if h // 3 == skip_one or h // 3 == skip_two:
            continue
        b, c = corners[next_in_face(h)], corners[previous_in_face(h)]
        if project_on_source(source, face, (x + points[b, 0] + points[c, 0]) / 3.0,
                             (y + points[b, 1] + points[c, 1]) / 3.0,
                             (z + points[b, 2] + points[c, 2]) / 3.0)[3] > limit:
            return False
        if project_on_source(source, face, 0.5 * (x + points[b, 0]), 0.5 * (y + points[b, 1]),
                             0.5 * (z + points[b, 2]))[3] > limit:
            return False
    return True


@njit(cache=True)
def near_crease(mesh, source, spokes, count, skip, x, y, z, limit):
    """Whether crease edges from ``(x, y, z)`` to the ring of a vertex, except ``skip``, stay on the source crease.

    An edge that cuts a bend is up to twice as far from it as its middle.
    """
    points, corners = mesh.points, mesh.corners
    for index in range(count):
        h = np.int64(spokes[index])
        back = np.int64(previous_in_face(h))
        for half in (h, back):
            if mesh.crease[half] < 0 or (half == back and mesh.twin[half] >= 0):
                continue
            end = corners[next_in_face(h)] if half == h else corners[back]
            if end != skip and slide_on_crease(source, np.int64(mesh.crease[half]), 0.5 * (x + points[end, 0]),
                                               0.5 * (y + points[end, 1]),
                                               0.5 * (z + points[end, 2]))[3] > 0.25 * limit:
                return False
    return True
