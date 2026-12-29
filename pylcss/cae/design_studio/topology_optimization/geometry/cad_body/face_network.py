# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One B-spline surface for every rectangle of quads, with shared border curves.

All poles are weighted sums of the same unknowns, so neighbors meet without a gap for any values of
the unknowns.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse

from .cubic_splines import bezier_matrix, piece_matrix, ring_piece_matrix
from .face_layout import Rectangle
from .quad_net import QuadNet


@dataclass
class BorderLine:
    """A straight run of borders through the net. It becomes one cubic B-spline."""

    vertices: list[int]
    edges: list[int]
    closed: bool = False
    # Numbers of its first pole and of its first unknown
    first_pole: int = 0
    first_unknown: int = 0

    @property
    def spans(self) -> int:
        return len(self.edges)

    @property
    def pole_count(self) -> int:
        return self.spans if self.closed else self.spans + 3

    @property
    def unknown_count(self) -> int:
        """The end poles of an open line are points of other lines or corners."""
        return self.spans if self.closed else self.spans + 1

    def pole_at(self, position: int) -> tuple[np.ndarray, np.ndarray]:
        """The unknowns and weights that give the point of the line at an inner vertex."""
        if self.closed:
            return self.first_unknown + (position + np.arange(-1, 2)) % self.spans, np.array([1, 4, 1]) / 6.0
        return self.first_unknown + np.arange(self.spans + 1), piece_matrix(self.spans, position, self.spans)[0, 1:-1]


class _Entries:
    """Entries of a sparse matrix, collected in dense blocks."""

    def __init__(self) -> None:
        self._parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def add(self, rows: np.ndarray, columns: np.ndarray, block: np.ndarray) -> None:
        row, column = np.nonzero(block)
        self._parts.append((rows[row], columns[column], block[row, column]))

    def matrix(self, rows: int, columns: int) -> sparse.csr_matrix:
        row, column, value = (np.concatenate(part) for part in zip(*self._parts))
        return sparse.csr_matrix((value, (row, column)), shape=(rows, columns))


class FaceNetwork:
    """The surfaces of all rectangles as linear functions of their unknowns.

    ``patch_points`` gives the Bezier points of the patches as in :mod:`bicubic`, and
    ``face_of_patch`` the rectangle of each patch.
    """

    def __init__(self, net: QuadNet, rectangles: list[Rectangle]) -> None:
        self.net = net
        self.shapes = [rectangle.shape for rectangle in rectangles]
        self.face_of_patch = np.empty(len(net), dtype=np.int64)
        for number, rectangle in enumerate(rectangles):
            self.face_of_patch[rectangle.half_edges // 4] = number
        self._edge = np.minimum(np.arange(4 * len(net)), net.twins)
        sides = [rectangle.sides() for rectangle in rectangles]
        self.lines, self._place = self._border_lines(sides)
        self._first = np.cumsum([0] + [(m + 3) * (n + 3) for m, n in self.shapes])

        unknowns_of_faces = self._number_unknowns()
        lines = self._line_poles()
        poles = self._face_poles(sides, unknowns_of_faces)
        # Columns of *poles*: the poles of the lines, then the unknowns
        self.poles = (poles[:, :lines.shape[0]] @ lines + poles[:, lines.shape[0]:]).tocsr()
        self.patch_points = (self._patch_points_of_poles(rectangles) @ self.poles).tocsr()

    def _border_lines(self, sides: list[list[np.ndarray]]) -> tuple[list[BorderLine], dict[int, tuple[int, int]]]:
        """Join the borders where a side of a rectangle runs straight through a corner.

        The second value gives the line of each border edge and its position on that line.
        """
        origin, target = self.net.origin.tolist(), self.net.target.tolist()
        following: dict[tuple[int, int], int] = {}
        for side in (side for four in sides for side in four):
            edges = self._edge[side].tolist()
            for half_edge, first, second in zip(side.tolist(), edges, edges[1:]):
                corner = target[half_edge]
                for a, b in ((first, second), (second, first)):
                    if following.setdefault((a, corner), b) != b:
                        raise ValueError("The borders of the CAD faces branch.")
        lines, place = [], {}
        borders = self.net.edges[self.face_of_patch[self.net.edges // 4]
                                 != self.face_of_patch[self.net.twins[self.net.edges] // 4]]
        for edge in borders.tolist():
            if edge in place:
                continue
            line = BorderLine([origin[edge], target[edge]], [edge])
            for _ in range(2):
                # Follow the line to its end, then turn it around and do the same from its start.
                while not line.closed and (after := following.get((line.edges[-1], line.vertices[-1]))) is not None:
                    if after == line.edges[0]:
                        line.closed = True
                        break
                    if after in line.edges:
                        raise ValueError("A border of the CAD faces crosses itself.")
                    line.edges.append(after)
                    line.vertices.append(origin[after] + target[after] - line.vertices[-1])
                line.edges.reverse()
                line.vertices.reverse()
            for position, member in enumerate(line.edges):
                place[member] = len(lines), position
            lines.append(line)
        return lines, place

    def _number_unknowns(self) -> list[int]:
        """Number the corners, the inner poles of the lines and the inner poles of the faces."""
        self._inside: dict[int, tuple[BorderLine, int]] = {}
        for line in self.lines:
            inner = range(line.spans) if line.closed else range(1, line.spans)
            for position in inner:
                if line.vertices[position] in self._inside:
                    raise ValueError("Two borders of the CAD faces cross.")
                self._inside[line.vertices[position]] = line, position
        self._corners: dict[int, int] = {}
        for line in self.lines:
            for vertex in () if line.closed else (line.vertices[0], line.vertices[-1]):
                if vertex not in self._inside:
                    self._corners.setdefault(vertex, len(self._corners))
        count, pole = len(self._corners), 0
        for line in self.lines:
            line.first_unknown, line.first_pole = count, pole
            count += line.unknown_count
            pole += line.pole_count
        first = []
        for m, n in self.shapes:
            first.append(count)
            count += (m + 1) * (n + 1)
        self.unknown_count, self._line_pole_count = count, pole
        return first

    def _line_poles(self) -> sparse.csr_matrix:
        """The poles of the lines from the unknowns."""
        entries = _Entries()
        for line in self.lines:
            unknowns = np.arange(line.unknown_count)
            entries.add(line.first_pole + unknowns + (0 if line.closed else 1),
                        line.first_unknown + unknowns, np.identity(line.unknown_count))
            for vertex, pole in () if line.closed else ((line.vertices[0], 0), (line.vertices[-1], line.spans + 2)):
                if vertex in self._corners:
                    columns, weights = np.array([self._corners[vertex]]), np.ones(1)
                else:
                    other, position = self._inside[vertex]
                    columns, weights = other.pole_at(position)
                entries.add(np.array([line.first_pole + pole]), columns, weights[None])
        return entries.matrix(self._line_pole_count, self.unknown_count)

    def _side_poles(self, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The poles of the line under one side of a rectangle, and their weights for the side."""
        places = [self._place[edge] for edge in self._edge[side].tolist()]
        number, first = places[0]
        line, count = self.lines[number], len(side)
        forward = line.vertices[first] == self.net.origin[side[0]]
        start = first if forward else first - count + 1
        positions = np.arange(start, start + count)
        if line.closed:
            positions = positions % line.spans
        if places != [(number, position) for position in positions[::1 if forward else -1].tolist()]:
            raise ValueError("A side of a CAD face does not follow one border.")
        if line.closed:
            columns = (start - 1 + np.arange(count + 3)) % line.spans
            weights = ring_piece_matrix(count)
        else:
            columns = np.arange(line.spans + 3)
            weights = piece_matrix(line.spans, start, start + count)
        return line.first_pole + columns, weights if forward else weights[::-1]

    def _face_poles(self, sides: list[list[np.ndarray]], first_unknown: list[int]) -> sparse.csr_matrix:
        """The poles of the faces from the poles of the lines and the unknowns."""
        entries = _Entries()
        for number, (m, n) in enumerate(self.shapes):
            grid = self._first[number] + np.arange((m + 3) * (n + 3)).reshape(m + 3, n + 3)
            borders = grid[:, 0], grid[-1], grid[::-1, -1], grid[0, ::-1]
            for rows, side in zip(borders, sides[number]):
                columns, weights = self._side_poles(side)
                # The next side has the last corner too.
                entries.add(rows[:-1], columns, weights[:-1])
            inner = np.arange((m + 1) * (n + 1))
            entries.add(grid[1:-1, 1:-1].ravel(), self._line_pole_count + first_unknown[number] + inner,
                        np.identity(len(inner)))
        return entries.matrix(int(self._first[-1]), self._line_pole_count + self.unknown_count)

    def _patch_points_of_poles(self, rectangles: list[Rectangle]) -> sparse.csr_matrix:
        """The Bezier points of the patches from the poles of the faces."""
        rows, columns, values = [], [], []
        for number, rectangle in enumerate(rectangles):
            cell, point, pole, value = _patches_of_face(*rectangle.shape)
            half_edges = rectangle.half_edges.ravel()[cell]
            rows.append(16 * (half_edges // 4) + _TURNED[half_edges % 4, point])
            columns.append(self._first[number] + pole)
            values.append(value)
        return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                                 shape=(16 * len(self.net), int(self._first[-1])))

    def pole_grids(self, unknowns: np.ndarray) -> list[np.ndarray]:
        """The poles ``[u, v]`` of every face."""
        poles = self.poles @ unknowns
        return [poles[first:first + (m + 3) * (n + 3)].reshape(m + 3, n + 3, 3)
                for first, (m, n) in zip(self._first, self.shapes)]


def _turned_points() -> np.ndarray:
    """For each half-edge that leads to the next column: the Bezier points of the patch, row by row."""
    result = np.empty((4, 16), dtype=np.int64)
    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    for corner, (u, v) in enumerate(((3 - j, i), (i, j), (j, 3 - i), (3 - i, 3 - j))):
        result[corner, (u + 4 * v).ravel()] = (i + 4 * j).ravel()
    return result


_TURNED = _turned_points()


@lru_cache(maxsize=None)
def _patches_of_face(m: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The Bezier points of ``m * n`` patches from the poles of their face.

    Returns the cell in the rectangle, the point in the cell, the pole and its weight.
    """
    parts = []
    along_u, along_v = bezier_matrix(m), bezier_matrix(n)
    for row in range(n):
        for column in range(m):
            u, v = along_u[3 * column:3 * column + 4], along_v[3 * row:3 * row + 4]
            block = np.einsum("ia,jb->jiab", u, v).reshape(16, -1)
            point, pole = np.nonzero(block)
            parts.append((np.full(len(point), row * m + column), point, pole, block[point, pole]))
    return tuple(np.concatenate(part) for part in zip(*parts))
