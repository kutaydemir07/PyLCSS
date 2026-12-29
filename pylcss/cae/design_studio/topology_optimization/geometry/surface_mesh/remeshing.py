# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Rebuild a surface with triangles of one size, after Botsch & Kobbelt, SGP 2004.

Each round splits long edges, collapses short ones, flips edges, smooths the vertices and projects them to
the source surface.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from .edge_steps import collapse_short_edges, flip_edges, long_edges, split_edges
from .folding import empty_patch
from .half_edges import compact_mesh, half_edges
from .source_surface import find_creases
from .vertex_steps import fitted_positions, move_vertices, smoothed_positions

# A mesh that can grow. ``crease`` is the source half-edge that a sharp edge or
# boundary follows, or -1 for the other edges. ``kind`` says whether a vertex may
# move freely, along its crease or not at all. ``anchor`` is the source triangle
# a vertex lies on.
_Mesh = namedtuple("_Mesh", "points corners twin outgoing alive crease kind anchor")
_Source = namedtuple("_Source", "points corners twin outgoing crease kind")
# Remeshing splits edges above and collapses edges below these multiples of the target length.
_LONG_EDGE, _SHORT_EDGE = 4.0 / 3.0, 4.0 / 5.0


def _grown(mesh, vertices, faces):
    """The mesh with room for that many vertices and faces."""
    def extended(array, size):
        if len(array) >= size:
            return array
        larger = np.zeros((size,) + array.shape[1:], dtype=array.dtype)
        larger[:len(array)] = array
        return larger

    sizes = {"points": vertices, "outgoing": vertices, "kind": vertices, "anchor": vertices, "alive": faces}
    return _Mesh(*(extended(getattr(mesh, name), sizes.get(name, 3 * faces)) for name in _Mesh._fields))


def remesh_surface(vertices, faces, target_length: float, *, crease_angle: float, maximum_deviation: float,
                   iterations: int = 6):
    """Rebuild a surface with edges close to ``target_length`` and well-shaped triangles.

    Edges that turn by more than ``crease_angle`` degrees and boundaries keep
    their course. New triangles stay within ``maximum_deviation`` of the source.
    """
    points = np.array(vertices, dtype=np.float64)
    faces = np.array(faces, dtype=np.int32)
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    points -= centre
    twin, outgoing, pinched = half_edges(faces, len(points))
    corners = faces.ravel()
    crease, kind = find_creases(points, corners, twin, outgoing, pinched, math.cos(math.radians(crease_angle)))
    source = _Source(points, corners, twin, outgoing, crease, kind)
    anchor = np.zeros(len(points), np.int32)
    anchor[corners] = np.arange(len(corners)) // 3
    mesh = _Mesh(points.copy(), corners.copy(), twin.copy(), outgoing.copy(), np.ones(len(faces), np.bool_),
                 crease.copy(), kind.copy(), anchor)
    vertex_count, face_count = len(points), len(faces)
    long, short = (_LONG_EDGE * target_length) ** 2, (_SHORT_EDGE * target_length) ** 2
    deviation = float(maximum_deviation) ** 2
    patch = empty_patch()
    for _ in range(int(iterations)):
        while True:
            edges = long_edges(mesh, face_count, long)
            if not len(edges):
                break
            mesh = _grown(mesh, vertex_count + len(edges), face_count + 2 * len(edges))
            vertex_count, face_count = split_edges(mesh, source, vertex_count, face_count, edges)
        collapse_short_edges(mesh, source, face_count, short, long, deviation, patch)
        flip_edges(mesh, source, face_count, deviation, patch)
        moved, anchors = np.empty((vertex_count, 3)), np.empty(vertex_count, np.int32)
        smoothed_positions(mesh, source, vertex_count, moved, anchors, deviation)
        move_vertices(mesh, vertex_count, moved, anchors, patch)
    flip_edges(mesh, source, face_count, deviation, patch)
    fitted_positions(mesh, source, vertex_count, moved, anchors, 0.5 * float(maximum_deviation))
    move_vertices(mesh, vertex_count, moved, anchors, patch)
    return compact_mesh(mesh.points + centre, mesh.corners[:3 * face_count].reshape(-1, 3)[mesh.alive[:face_count]])
