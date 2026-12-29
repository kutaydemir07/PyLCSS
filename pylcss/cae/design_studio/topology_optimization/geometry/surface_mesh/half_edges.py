# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""A triangle surface as half-edges.

Half-edge ``h = 3 * f + k`` runs from corner ``k`` of face ``f`` to the next corner, and ``twin[h]`` is
the opposite half-edge or -1 on a boundary. An edge is collapsed only when it passes the link condition,
so a closed surface stays closed and keeps its bodies and handles.
"""

from __future__ import annotations

import numpy as np
from numba import njit

LARGEST_RING = 256


def half_edges(faces: np.ndarray, vertex_count: int):
    """Twin of every half-edge, one outgoing half-edge per vertex and the pinched vertices."""
    origin = faces.ravel().astype(np.int64)
    target = np.roll(faces, -1, axis=1).ravel().astype(np.int64)
    if np.any(origin == target):
        raise ValueError("The surface has a triangle that uses a vertex twice.")
    key = np.minimum(origin, target) * vertex_count + np.maximum(origin, target)
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    same = ordered[1:] == ordered[:-1]
    if np.any(same[1:] & same[:-1]):
        raise ValueError("The surface has an edge with more than two triangles.")
    first = np.flatnonzero(same)
    one, two = order[first], order[first + 1]
    if np.any(origin[one] == origin[two]):
        raise ValueError("The triangles of the surface are not oriented consistently.")
    twin = np.full(len(origin), -1, dtype=np.int32)
    twin[one], twin[two] = two, one
    outgoing = np.full(vertex_count, -1, dtype=np.int32)
    outgoing[origin] = np.arange(len(origin), dtype=np.int32)
    border = np.flatnonzero(twin < 0)
    outgoing[origin[border]] = border
    pinched = _fan_sizes(outgoing, twin) != np.bincount(origin, minlength=vertex_count)
    return twin, outgoing, pinched


@njit(cache=True, inline="always")
def next_in_face(h):
    return h - 2 if h % 3 == 2 else h + 1


@njit(cache=True, inline="always")
def previous_in_face(h):
    return h + 2 if h % 3 == 0 else h - 1


@njit(cache=True)
def _fan_sizes(outgoing, twin):
    """Triangles reached by turning around each vertex from its outgoing half-edge."""
    sizes = np.zeros(len(outgoing), dtype=np.int64)
    for vertex in range(len(outgoing)):
        start = outgoing[vertex]
        if start < 0:
            continue
        h = start
        while True:
            sizes[vertex] += 1
            h = twin[previous_in_face(h)]
            if h < 0 or h == start:
                break
    return sizes


@njit(cache=True)
def vertex_ring(vertex, corners, twin, outgoing, spokes, neighbours):
    """Outgoing half-edges and neighbors of a vertex; returns both counts, or -1 if the ring is too large."""
    start = outgoing[vertex]
    h, count = start, 0
    while True:
        if count + 1 >= len(spokes):
            return -1, -1
        spokes[count] = h
        neighbours[count] = corners[next_in_face(h)]
        count += 1
        back = previous_in_face(h)
        h = twin[back]
        if h == start:
            return count, count
        if h < 0:
            neighbours[count] = corners[back]
            return count, count + 1


@njit(cache=True)
def first_spoke(vertex, twin, outgoing):
    """Start the fan of a boundary vertex at its boundary half-edge."""
    start = outgoing[vertex]
    current = start
    while twin[current] >= 0:
        current = next_in_face(twin[current])
        if current == start:
            break
    outgoing[vertex] = current


@njit(cache=True)
def collapse_edge(h, corners, twin, outgoing, alive, spokes, spoke_count):
    """Merge the target of ``h`` into its origin; ``spokes`` are the half-edges leaving the target."""
    keep = corners[h]
    for index in range(spoke_count):
        corners[spokes[index]] = keep
    first, second = np.int64(h), np.int64(twin[h])
    for side in (first, second):
        if side < 0:
            continue
        alive[side // 3] = False
        # The two halves of the edge that remains: apex to keep, and keep to apex.
        inward, outward = twin[next_in_face(side)], twin[previous_in_face(side)]
        apex = corners[previous_in_face(side)]
        if inward >= 0:
            twin[inward] = outward
        if outward >= 0:
            twin[outward] = inward
        outgoing[apex] = inward if inward >= 0 else next_in_face(outward)
        outgoing[keep] = outward if outward >= 0 else next_in_face(inward)
    for side in (first, second):
        if side >= 0:
            first_spoke(corners[previous_in_face(side)], twin, outgoing)
    first_spoke(keep, twin, outgoing)


@njit(cache=True)
def more_than_three(vertex, twin, outgoing):
    start = outgoing[vertex]
    h = start
    for _ in range(3):
        h = twin[previous_in_face(h)]
        if h < 0:
            return True
        if h == start:
            return False
    return True


@njit(cache=True)
def is_collapsible(h, corners, twin, outgoing, spokes_a, ring_a, size_a, ring_b, size_b):
    """Link condition of an interior edge, so the collapse keeps the topology."""
    shared = 0
    for i in range(size_a):
        for j in range(size_b):
            shared += ring_a[i] == ring_b[j]
    # A merged vertex with three neighbors could close a small body to a flat
    # tetrahedron. A neighbor with three triangles would be left with two.
    return (shared == 2 and size_a + size_b >= 8 and more_than_three(corners[previous_in_face(h)], twin, outgoing)
            and more_than_three(corners[previous_in_face(twin[h])], twin, outgoing))


def compact_mesh(points, faces):
    used, local = np.unique(faces, return_inverse=True)
    return points[used], local.reshape(-1, 3).astype(np.int64)
