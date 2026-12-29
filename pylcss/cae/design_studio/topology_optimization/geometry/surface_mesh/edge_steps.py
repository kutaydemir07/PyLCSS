# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The steps of the remeshing that change edges: split, collapse and flip."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .folding import folds, gather_triangles, triangles_cross
from .half_edges import (
    LARGEST_RING,
    collapse_edge,
    first_spoke,
    more_than_three,
    next_in_face,
    previous_in_face,
    vertex_ring,
)
from .source_surface import (
    CORNER,
    CREASE,
    PINCHED,
    SMOOTH,
    near_crease,
    near_source,
    project_on_source,
    slide_on_crease,
)
from .triangles import MINIMUM_NORMAL_COSINE, move_quality, squared_distance, triangle_normal, triangle_shape


@njit(cache=True)
def long_edges(mesh, face_count, limit):
    """Edges longer than ``limit`` (squared) that are the longest one of their triangles."""
    corners = mesh.corners
    length = np.zeros(3 * face_count)
    for h in range(3 * face_count):
        if mesh.alive[h // 3]:
            length[h] = squared_distance(mesh.points, corners[h], corners[next_in_face(h)])
    chosen = np.empty(3 * face_count, np.int32)
    count = 0
    for h in range(3 * face_count):
        other = mesh.twin[h]
        if length[h] <= limit or other >= h:
            continue
        # Halving another edge first would leave thin triangles.
        longest = max(length[next_in_face(h)], length[previous_in_face(h)])
        if other >= 0:
            longest = max(longest, length[next_in_face(other)], length[previous_in_face(other)])
        if length[h] >= longest * (1.0 - 1e-9):
            chosen[count] = h
            count += 1
    return chosen[:count].copy()


@njit(cache=True)
def split_edges(mesh, source, vertex_count, face_count, edges):
    """Split the listed edges in the middle."""
    points, corners, twin, crease = mesh.points, mesh.corners, mesh.twin, mesh.crease
    for h in edges:
        a, b = corners[h], corners[next_in_face(h)]
        new, vertex_count = vertex_count, vertex_count + 1
        x, y, z = (0.5 * (points[a, 0] + points[b, 0]), 0.5 * (points[a, 1] + points[b, 1]),
                   0.5 * (points[a, 2] + points[b, 2]))
        mesh.anchor[new] = mesh.anchor[a]
        mesh.kind[new] = SMOOTH
        if crease[h] >= 0:
            mesh.kind[new] = CREASE
            x, y, z, _, rail = slide_on_crease(source, np.int64(crease[h]), x, y, z)
            mesh.anchor[new] = rail // 3
        points[new, 0], points[new, 1], points[new, 2] = x, y, z
        opposite, sharp = twin[h], crease[h]
        parts = np.empty(2, np.int64)
        for side in range(2):
            half = np.int64(h) if side == 0 else np.int64(opposite)
            if half < 0:
                parts[side] = -1
                continue
            # Triangle (a, b, c) becomes (a, new, c) and (new, b, c); on the other
            # side (b, a, d) becomes (new, a, d) and (b, new, d).
            ahead, back = next_in_face(half), previous_in_face(half)
            face, face_count = face_count, face_count + 1
            n0 = 3 * face
            n1, n2 = n0 + 1, n0 + 2
            mesh.alive[face] = True
            apex = corners[back]
            if side == 0:
                corners[n0], corners[n1], corners[n2] = new, b, apex
                corners[ahead] = new
                moved, inner, outer = ahead, n2, n1
            else:
                corners[n0], corners[n1], corners[n2] = b, new, apex
                corners[half] = new
                moved, inner, outer = back, n1, n2
            twin[outer], crease[outer] = twin[moved], crease[moved]
            if twin[outer] >= 0:
                twin[twin[outer]] = outer
            if mesh.outgoing[corners[outer]] == moved:
                mesh.outgoing[corners[outer]] = outer
            twin[moved], twin[inner] = inner, moved
            crease[moved] = crease[inner] = -1
            crease[n0] = sharp
            parts[side] = n0
        twin[parts[0]] = parts[1]
        if parts[1] >= 0:
            twin[parts[1]] = parts[0]
        mesh.outgoing[new] = parts[0]
        mesh.outgoing[b] = parts[0] + 1
        first_spoke(b, twin, mesh.outgoing)
        first_spoke(new, twin, mesh.outgoing)
    return vertex_count, face_count


@njit(cache=True)
def collapse_short_edges(mesh, source, face_count, short, long, deviation, patch):
    """Collapse edges shorter than ``short``; all three limits are squared lengths."""
    points, corners, twin, outgoing, crease, kind = (
        mesh.points, mesh.corners, mesh.twin, mesh.outgoing, mesh.crease, mesh.kind)
    spokes_a, spokes_b = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
    ring_a, ring_b = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
    done = 0
    for h in range(3 * face_count):
        if not mesh.alive[h // 3] or twin[h] >= h:
            continue
        a, b = corners[h], corners[next_in_face(h)]
        if squared_distance(points, a, b) >= short:
            continue
        keep, drop = (a, b) if kind[a] >= kind[b] else (b, a)
        # A crease vertex may only move along its own crease.
        if kind[drop] >= CORNER or kind[keep] == PINCHED or (kind[drop] == CREASE and crease[h] < 0):
            continue
        count_a, size_a = vertex_ring(a, corners, twin, outgoing, spokes_a, ring_a)
        count_b, size_b = vertex_ring(b, corners, twin, outgoing, spokes_b, ring_b)
        if count_a < 0 or count_b < 0:
            continue
        shared = 0
        for i in range(size_a):
            for j in range(size_b):
                shared += ring_a[i] == ring_b[j]
        other = np.int64(twin[h])
        if shared != (1 if other < 0 else 2) or (
                # Two boundaries would be pinched together.
                other >= 0 and size_a > count_a and size_b > count_b) or (
                # Three neighbors could close a small body to a flat tetrahedron.
                size_a == count_a and size_b == count_b and size_a + size_b < 8):
            continue
        allowed = True
        for side in (np.int64(h), other):
            if side < 0:
                continue
            ahead, back = next_in_face(side), previous_in_face(side)
            if (crease[ahead] >= 0 and crease[back] >= 0) or not more_than_three(corners[back], twin, outgoing):
                allowed = False
        if not allowed:
            continue
        x, y, z = points[keep, 0], points[keep, 1], points[keep, 2]
        anchor = np.int64(mesh.anchor[keep])
        if kind[keep] == kind[drop]:
            x, y, z = (0.5 * (points[a, 0] + points[b, 0]), 0.5 * (points[a, 1] + points[b, 1]),
                       0.5 * (points[a, 2] + points[b, 2]))
            if crease[h] >= 0:
                x, y, z, _, rail = slide_on_crease(source, np.int64(crease[h]), x, y, z)
                anchor = rail // 3
            else:
                x, y, z, _, anchor = project_on_source(source, anchor, x, y, z)
        f1, f2 = h // 3, (other // 3 if other >= 0 else np.int64(-1))
        fits = True
        for ring, size in ((ring_a, size_a), (ring_b, size_b)):
            for index in range(size):
                n = ring[index]
                if n != a and n != b and ((points[n, 0] - x) ** 2 + (points[n, 1] - y) ** 2
                                          + (points[n, 2] - z) ** 2 > long):
                    fits = False
        if (not fits or move_quality(points, corners, spokes_a, count_a, f1, f2, x, y, z) <= 0.0
                or move_quality(points, corners, spokes_b, count_b, f1, f2, x, y, z) <= 0.0
                or not near_source(mesh, source, spokes_a, count_a, f1, f2, x, y, z, anchor, deviation)
                or not near_source(mesh, source, spokes_b, count_b, f1, f2, x, y, z, anchor, deviation)
                or not near_crease(mesh, source, spokes_a, count_a, b, x, y, z, deviation)
                or not near_crease(mesh, source, spokes_b, count_b, a, x, y, z, deviation)
                or folds(mesh, a, b, ring_a, size_a, ring_b, size_b, f1, f2, x, y, z, *patch)):
            continue
        for side in (np.int64(h), other):
            if side >= 0:
                one, two = twin[next_in_face(side)], twin[previous_in_face(side)]
                sharp = max(crease[next_in_face(side)], crease[previous_in_face(side)])
                if one >= 0:
                    crease[one] = sharp
                if two >= 0:
                    crease[two] = sharp
        merged = kind[keep]
        collapse_edge(np.int64(h), corners, twin, outgoing, mesh.alive, spokes_b, count_b)
        points[a, 0], points[a, 1], points[a, 2] = x, y, z
        kind[a], mesh.anchor[a] = merged, anchor
        done += 1
    return done


@njit(cache=True)
def flip_edges(mesh, source, face_count, deviation, patch):
    """Flip edges while that raises the worse shape of the two triangles."""
    points, corners, twin, outgoing, crease = mesh.points, mesh.corners, mesh.twin, mesh.outgoing, mesh.crease
    spokes, ring = np.empty(LARGEST_RING, np.int64), np.empty(LARGEST_RING, np.int64)
    done = 0
    for h in range(3 * face_count):
        if not mesh.alive[h // 3] or twin[h] < h or crease[h] >= 0:
            continue
        o = twin[h]
        a, b, c, d = corners[h], corners[o], corners[previous_in_face(h)], corners[previous_in_face(o)]
        if c == d or mesh.kind[c] == PINCHED or mesh.kind[d] == PINCHED:
            continue
        pa, pb, pc, pd = points[a], points[b], points[c], points[d]
        old = min(triangle_shape(pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2]),
                  triangle_shape(pb[0], pb[1], pb[2], pa[0], pa[1], pa[2], pd[0], pd[1], pd[2]))
        new = min(triangle_shape(pc[0], pc[1], pc[2], pa[0], pa[1], pa[2], pd[0], pd[1], pd[2]),
                  triangle_shape(pd[0], pd[1], pd[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2]))
        if new <= old + 1e-3:
            continue
        # Both new triangles must face the way the old pair does.
        n1 = triangle_normal(pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2])
        n2 = triangle_normal(pb[0], pb[1], pb[2], pa[0], pa[1], pa[2], pd[0], pd[1], pd[2])
        mx, my, mz = n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]
        m = math.sqrt(mx * mx + my * my + mz * mz)
        n3 = triangle_normal(pc[0], pc[1], pc[2], pa[0], pa[1], pa[2], pd[0], pd[1], pd[2])
        n4 = triangle_normal(pd[0], pd[1], pd[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2])
        fits = True
        for n in (n3, n4):
            if (n[0] * mx + n[1] * my + n[2] * mz
                    < MINIMUM_NORMAL_COSINE * m * math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])):
                fits = False
        if not fits or not more_than_three(a, twin, outgoing) or not more_than_three(b, twin, outgoing):
            continue
        _, size = vertex_ring(c, corners, twin, outgoing, spokes, ring)
        if size < 0:
            continue
        for index in range(size):
            if ring[index] == d:
                fits = False
        middle = 0.5 * (pc[0] + pd[0]), 0.5 * (pc[1] + pd[1]), 0.5 * (pc[2] + pd[2])
        if not fits or project_on_source(source, mesh.anchor[a], middle[0], middle[1], middle[2])[3] > deviation:
            continue
        if mesh.kind[a] or mesh.kind[b] or mesh.kind[c] or mesh.kind[d]:
            listed, ids, shapes = patch
            ids[0, 0], ids[0, 1], ids[0, 2] = c, a, d
            ids[1, 0], ids[1, 1], ids[1, 2] = d, b, c
            listed[0], listed[1] = h // 3, o // 3
            for index in range(2):
                for k in range(3):
                    shapes[index, k] = points[ids[index, k]]
            count = 2
            for vertex in (a, b, c, d):
                if count > 0:
                    count = gather_triangles(mesh, vertex, -1, -1, listed, ids, shapes, count)
            for index in range(2, count):
                if fits and (triangles_cross(ids, shapes, 0, index) or triangles_cross(ids, shapes, 1, index)):
                    fits = False
            if count < 0 or not fits:
                continue
        n, p, on, op = next_in_face(h), previous_in_face(h), next_in_face(o), previous_in_face(o)
        tn, tp, ton, top = twin[n], twin[p], twin[on], twin[op]
        sn, sp, son, sop = crease[n], crease[p], crease[on], crease[op]
        corners[h], corners[n], corners[p] = d, c, a
        corners[o], corners[on], corners[op] = c, d, b
        for half, partner, sharp in ((n, tp, sp), (p, ton, son), (on, top, sop), (op, tn, sn)):
            twin[half], crease[half] = partner, sharp
            if partner >= 0:
                twin[partner] = half
        outgoing[a], outgoing[b], outgoing[c], outgoing[d] = p, op, n, on
        for vertex in (a, b, c, d):
            first_spoke(vertex, twin, outgoing)
        done += 1
    return done
