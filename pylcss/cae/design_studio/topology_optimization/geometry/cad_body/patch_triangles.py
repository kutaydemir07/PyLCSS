# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check that the patches on a net do not cross each other."""

from __future__ import annotations

import numpy as np

from ..self_intersection import crossing_faces
from .bicubic import bernstein
from .quad_net import QuadNet

# Pieces per side of a patch. A patch is one to two voxels long.
PIECES = 6


def patches_cross(net: QuadNet, patches: np.ndarray) -> bool:
    """Whether the surface of the patches ``[quad, 16, 3]`` crosses itself."""
    return len(crossing_faces(*patch_triangles(net, patches, PIECES))) > 0


def patch_triangles(net: QuadNet, patches: np.ndarray, pieces: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles on all patches. Neighbors share the points on their border."""
    basis = bernstein(np.linspace(0.0, 1.0, pieces + 1))
    points = np.einsum("ai,bj,fjid->fabd", basis, basis, patches.reshape(-1, 4, 4, 3))
    number = np.empty(points.shape[:3], dtype=np.int64)

    # The points are numbered from the vertices over the edges to the inside of the patches.
    inside = np.arange(1, pieces)
    zero, end = np.zeros_like(inside), np.full_like(inside, pieces)
    number[:, 0, 0], number[:, -1, 0], number[:, -1, -1], number[:, 0, -1] = net.quads.T
    half_edges = np.arange(4 * len(net)).reshape(-1, 4)
    twins = net.twins.reshape(-1, 4)
    along = ((inside, zero), (end, inside), (pieces - inside, end), (zero, pieces - inside))
    for corner, (row, column) in enumerate(along):
        own, other = half_edges[:, corner, None], twins[:, corner, None]
        place = np.where(own < other, inside, pieces - inside) - 1
        number[:, row, column] = net.vertex_count + np.minimum(own, other) * len(inside) + place
    first = net.vertex_count + 4 * len(net) * len(inside)
    number[:, 1:-1, 1:-1] = first + np.arange(len(net) * len(inside)**2).reshape(-1, len(inside), len(inside))

    vertices = np.zeros((first + len(net) * len(inside)**2, 3))
    vertices[number] = points
    a, b, c, d = number[:, :-1, :-1], number[:, 1:, :-1], number[:, 1:, 1:], number[:, :-1, 1:]
    faces = np.concatenate([np.stack(corners, axis=-1).reshape(-1, 3) for corners in ((a, b, c), (a, c, d))])
    return vertices, faces
