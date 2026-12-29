# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Closed quad mesh of an isosurface, made directly from the grid of samples.

Dual marching cubes: every separate piece of the surface in a grid cell gives one vertex, and every
grid edge that crosses the surface gives one quad. Nielson, "Dual marching cubes", IEEE
Visualization 2004.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Corners of a cell as (x, y, z), and its edges along x, y and z as pairs of corners
_CORNERS = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
_EDGES = [(a, b) for axis in range(3) for a in range(8) for b in range(8)
          if _CORNERS[b][axis] - _CORNERS[a][axis] == 1 and np.abs(_CORNERS[b] - _CORNERS[a]).sum() == 1]


# The edges of the six faces of a cell; face 2 * axis + side
_FACES = [[edge for edge, corners in enumerate(_EDGES)
           if all(_CORNERS[corner][axis] == side for corner in corners)]
          for axis in range(3) for side in (0, 1)]


@lru_cache(maxsize=None)
def _pieces(pattern: int, joined_faces: int = 0) -> tuple[int, ...]:
    """The piece of the surface that crosses each edge of a cell, or -1.

    Bit *i* of *pattern* is set if corner *i* is solid. On a face with two solid corners on a diagonal
    the surface cuts off each solid corner on its own. On the faces whose bit in *joined_faces* is set
    it cuts off the two empty corners instead.
    """
    solid = [bool(pattern >> corner & 1) for corner in range(8)]
    crossed = [edge for edge, (a, b) in enumerate(_EDGES) if solid[a] != solid[b]]
    piece = {edge: edge for edge in crossed}

    def join(first: int, second: int) -> None:
        old, new = piece[first], piece[second]
        for edge in crossed:
            if piece[edge] == old:
                piece[edge] = new

    for number, face in enumerate(_FACES):
        cut = [edge for edge in face if edge in piece]
        if len(cut) == 2:
            join(*cut)
        elif len(cut) == 4:
            for corner in range(8):
                around = [edge for edge in cut if corner in _EDGES[edge]]
                if len(around) == 2 and solid[corner] != bool(joined_faces >> number & 1):
                    join(*around)
    names = {name: index for index, name in enumerate(sorted(set(piece.values())))}
    return tuple(names[piece[edge]] if edge in piece else -1 for edge in range(12))


@lru_cache(maxsize=1)
def _all_pieces() -> np.ndarray:
    return np.array([_pieces(pattern) for pattern in range(256)], dtype=np.int8)


def _manifold_pieces(pattern: np.ndarray) -> np.ndarray:
    """The pieces in all cells, chosen so that no edge of the mesh gets more than two quads.

    An edge gets four quads where the surface crosses all edges of a face and is a single piece in
    both cells beside it. The surface then cuts off the empty corners of this face. Wenger,
    "Isosurfaces: Geometry, Topology, and Algorithms", CRC Press 2013.
    """
    pieces = _all_pieces()[pattern]
    joined = np.zeros(pattern.shape, dtype=np.int64)
    for axis in range(3):
        below, above = [slice(None)] * 3, [slice(None)] * 3
        below[axis], above[axis] = slice(None, -1), slice(1, None)
        below, above = tuple(below), tuple(above)
        single = True
        for cells, side in ((below, 1), (above, 0)):
            on_face = pieces[cells][..., _FACES[2 * axis + side]]
            single = single & (on_face[..., 0] >= 0) & np.all(on_face == on_face[..., :1], axis=-1)
        joined[below] |= single.astype(np.int64) << (2 * axis + 1)
        joined[above] |= single.astype(np.int64) << (2 * axis)
    for cell in zip(*np.nonzero(joined)):
        pieces[cell] = _pieces(int(pattern[cell]), int(joined[cell]))
    return pieces


def isosurface_quads(samples: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices in grid coordinates and outward quads where *samples* reach *level*.

    The samples on the border of the grid must lie below the level.
    """
    samples = np.asarray(samples, dtype=float)
    solid = samples > level
    cells = tuple(size - 1 for size in samples.shape)
    pattern = np.zeros(cells, dtype=np.int64)
    for index, corner in enumerate(_CORNERS):
        pattern |= solid[tuple(slice(c, c + n) for c, n in zip(corner, cells))].astype(np.int64) << index
    pieces = _manifold_pieces(pattern)
    count = pieces.max(axis=-1) + 1
    first = np.concatenate([[0], np.cumsum(count.ravel())[:-1]]).reshape(cells)
    total = int(count.sum())
    sums, hits = np.zeros((total, 3)), np.zeros(total)
    vertex_of_edge = np.where(pieces >= 0, first[..., None] + pieces, -1)
    for edge, (a, b) in enumerate(_EDGES):
        cell = np.nonzero(pieces[..., edge] >= 0)
        ends = [tuple(axis + shift for axis, shift in zip(cell, _CORNERS[corner])) for corner in (a, b)]
        low, high = samples[ends[0]], samples[ends[1]]
        share = (level - low) / (high - low)
        point = np.stack(ends[0], axis=1) + share[:, None] * (_CORNERS[b] - _CORNERS[a])
        vertex = vertex_of_edge[cell + (edge,)]
        np.add.at(sums, vertex, point)
        np.add.at(hits, vertex, 1.0)
    return sums / hits[:, None], np.concatenate(
        [_quads_across(axis, solid, vertex_of_edge) for axis in range(3)])


def _quads_across(axis: int, solid: np.ndarray, vertex_of_edge: np.ndarray) -> np.ndarray:
    """The quads around the grid edges along *axis*, from the four cells that share each edge."""
    along = [slice(None)] * 3
    along[axis] = slice(None, -1)
    after = [slice(None)] * 3
    after[axis] = slice(1, None)
    start, end = solid[tuple(along)], solid[tuple(after)]
    edge = np.nonzero(start != end)
    u, v = [(axis + 1) % 3, (axis + 2) % 3]
    corners = []
    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
        # The cell on the lower side of the edge has the edge on its upper side.
        cell = list(edge)
        cell[u], cell[v] = edge[u] - 1 + du, edge[v] - 1 + dv
        corner = np.zeros(3, dtype=int)
        corner[u], corner[v] = 1 - du, 1 - dv
        number = next(index for index, (a, b) in enumerate(_EDGES)
                      if np.array_equal(_CORNERS[a], corner) and _CORNERS[b][axis] - _CORNERS[a][axis] == 1)
        corners.append(vertex_of_edge[tuple(cell) + (number,)])
    quads = np.stack(corners, axis=1)
    outward = start[edge]
    return np.where(outward[:, None], quads, quads[:, ::-1])
