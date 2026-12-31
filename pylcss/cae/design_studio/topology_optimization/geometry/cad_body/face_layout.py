# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Divide a net of quads into rectangles, one for each CAD face."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quad_net import QuadNet


@dataclass(frozen=True)
class Rectangle:
    """Quads in rows and columns, given by the half-edge at which each quad meets the next column."""

    half_edges: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        """Number of columns and rows."""
        rows, columns = self.half_edges.shape
        return columns, rows

    def sides(self) -> list[np.ndarray]:
        """The half-edges of the four sides, counter-clockwise: bottom, right, top, left."""
        cells = self.half_edges
        return [_turn(cells[0], 3), cells[:, -1], _turn(cells[-1, ::-1], 1), _turn(cells[::-1, 0], 2)]


def _turn(half_edge, corners: int):
    """The half-edge of the same quad that lies a number of corners further."""
    return 4 * (half_edge // 4) + (half_edge % 4 + corners) % 4


def face_borders(net: QuadNet) -> np.ndarray:
    """Mark the half-edges on the borders between the CAD faces.

    A line leaves every irregular corner along each of its edges. It runs straight through regular
    corners, until it reaches a corner that another line has already passed. All lines advance by one
    edge in turn, which keeps them short. Every irregular corner is then the corner of all its faces, and
    each face is a rectangle of quads, or a ring. Eppstein et al., "Motorcycle graphs: canonical quad
    mesh partitioning", Computer Graphics Forum 27(5), 2008.
    """
    border = np.zeros(4 * len(net), dtype=bool)
    passed = net.valence != 4
    fronts = np.flatnonzero(passed[net.origin]).tolist()
    while fronts:
        advancing = []
        for half_edge in fronts:
            if border[half_edge]:
                continue
            twin = net.twins[half_edge]
            border[half_edge] = border[twin] = True
            corner = net.target[half_edge]
            if not passed[corner]:
                passed[corner] = True
                advancing.append(int(net.next_around[net.next_around[twin]]))
        fronts = advancing
    return border


def rectangles(net: QuadNet) -> list[Rectangle]:
    """Cover the net with rectangles that do not cross the borders of the CAD faces.

    A CAD face must not touch itself, not even at a corner: Gmsh cannot mesh it. A ring is therefore cut open.
    """
    twins, border, origin = net.twins.tolist(), face_borders(net).tolist(), net.origin.tolist()
    taken = [False] * len(net)

    def across(half_edge: int) -> int:
        """The next quad straight on, by the half-edge at which it is left again."""
        return _turn(twins[half_edge], 2)

    def walk(half_edge: int) -> list[int]:
        line, seen = [half_edge], {half_edge // 4}
        while not border[line[-1]]:
            following = across(line[-1])
            if taken[following // 4] or following // 4 in seen:
                break
            line.append(following)
            seen.add(following // 4)
        if len(line) > 1 and across(line[-1]) // 4 == line[0] // 4:
            line.pop()
        return line

    def next_row(row: list[int], used: set[int]) -> list[int] | None:
        """The row above *row*, or None if it is not complete."""
        above = []
        for half_edge in row:
            up = _turn(half_edge, 1)
            if border[up]:
                return None
            quad = across(up)
            if taken[quad // 4] or quad // 4 in used:
                return None
            above.append(_turn(quad, 3))
        whole = all(not border[cell] and across(cell) == following
                    for cell, following in zip(above, above[1:]))
        return above if whole and len({cell // 4 for cell in above}) == len(above) else None

    def largest(half_edge: int) -> list[list[int]]:
        # Start in the lower left corner of the free quads.
        corner = _turn(walk(_turn(half_edge, 2))[-1], 2)
        corner = _turn(walk(_turn(corner, 3))[-1], 1)
        rows = [walk(corner)]
        used = {cell // 4 for cell in rows[0]}
        while (row := next_row(rows[-1], used)) is not None:
            rows.append(row)
            used.update(cell // 4 for cell in row)
        return apart(rows)

    def apart(rows: list[list[int]]) -> list[list[int]]:
        """The largest part of the rows, from their start, that has every corner only once."""
        corners = np.array([[*(origin[_turn(cell, 3)] for cell in row), origin[row[-1]]] for row in rows]
                           + [[*(origin[_turn(cell, 2)] for cell in rows[-1]), origin[_turn(rows[-1][-1], 1)]]])
        sizes = sorted(np.ndindex(len(rows), len(rows[0])), key=lambda last: (last[0] + 1) * (last[1] + 1), reverse=True)
        height, width = next(
            ((row + 1, column + 1) for row, column in sizes
             if len(np.unique(corners[:row + 2, :column + 2])) == (row + 2) * (column + 2)), (1, 1))
        return [row[:width] for row in rows[:height]]

    result = []
    for quad in range(len(net)):
        # The rectangle can start elsewhere, so this quad may need another one.
        while not taken[quad]:
            rows = max((largest(4 * quad + edge) for edge in (0, 1)), key=lambda rows: len(rows) * len(rows[0]))
            for row in rows:
                for cell in row:
                    taken[cell // 4] = True
            result.append(Rectangle(np.array(rows)))
    return result
