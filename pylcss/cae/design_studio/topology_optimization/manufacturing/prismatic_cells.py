# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Prismatic cells: walls on the lines of a flat pattern, extruded along one axis.

Lengths are in cell sizes. One cell size is the width of a hexagon across its corners, the edge of
a square or auxetic cell, and the side of a triangle. A ``stretch`` of the pattern in its two
directions keeps the walls equally thick.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_SQRT3 = math.sqrt(3.0)

#: Size of the rectangle after which each pattern repeats
PERIODS: dict[str, tuple[float, float]] = {
    "honeycomb": (0.5 * _SQRT3, 1.5),
    "triangular_honeycomb": (1.0, _SQRT3),
    "square_grid": (1.0, 1.0),
    "auxetic_honeycomb": (1.0, 1.0),
}
#: Axes of the pattern for each extrusion axis
SECTION_AXES: dict[str, tuple[int, int]] = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}

_AUXETIC_WALLS = np.array((
    ((0.0, 0.5), (0.28, 0.5)),
    ((0.72, 0.5), (1.0, 0.5)),
    ((0.28, 0.5), (0.12, 0.14)),
    ((0.28, 0.5), (0.12, 0.86)),
    ((0.72, 0.5), (0.88, 0.14)),
    ((0.72, 0.5), (0.88, 0.86)),
    ((0.12, 0.14), (0.88, 0.14)),
    ((0.12, 0.86), (0.88, 0.86)),
    ((0.50, 0.0), (0.50, 0.14)),
    ((0.50, 0.86), (0.50, 1.0)),
))


def _line_factor(normal: tuple[float, float], stretch: tuple[float, float]) -> float:
    """Factor on the distance to a line with this unit normal when the pattern is stretched."""
    return 1.0 / math.hypot(normal[0] / stretch[0], normal[1] / stretch[1])


def _to_lines(position, spacing: float):
    """Distance to the nearest of many parallel lines, one of them through 0."""
    return np.abs(np.mod(position / spacing + 0.5, 1.0) - 0.5) * spacing


def _squares(x, y, stretch):
    return np.minimum(_to_lines(x, 1.0) * stretch[0], _to_lines(y, 1.0) * stretch[1])


def _triangles(x, y, stretch):
    normals = (0.0, 1.0), (0.5 * _SQRT3, 0.5), (-0.5 * _SQRT3, 0.5)
    first, second, third = (_to_lines(a * x + b * y, 0.5 * _SQRT3) * _line_factor((a, b), stretch) for a, b in normals)
    return np.minimum(first, np.minimum(second, third))


def _auxetic(x, y, stretch):
    x, y = np.mod(x, 1.0) * stretch[0], np.mod(y, 1.0) * stretch[1]
    nearest = np.inf
    for start, end in (_AUXETIC_WALLS * stretch).tolist():
        way = end[0] - start[0], end[1] - start[1]
        along = np.clip(((x - start[0]) * way[0] + (y - start[1]) * way[1]) / (way[0] ** 2 + way[1] ** 2), 0.0, 1.0)
        nearest = np.minimum(nearest, np.hypot(x - start[0] - along * way[0], y - start[1] - along * way[1]))
    return nearest


def _hexagons(x, y, stretch):
    # Rows of hexagons are 0.75 apart, columns 0.5 sqrt(3). The middle of the walls is where the
    # largest distance to the three pairs of edges of a hexagon is zero.
    side, slanted = _line_factor((1.0, 0.0), stretch), _line_factor((0.5, 0.5 * _SQRT3), stretch)
    width = 0.5 * _SQRT3
    nearest = np.inf
    for step in (-1, 0, 1):
        row = np.rint(y / 0.75) + step
        shift = 0.5 * np.mod(row, 2.0)
        dx = np.abs(x - width * (np.rint(x / width - shift) + shift))
        dy = np.abs(y - 0.75 * row)
        border = np.maximum((dx - 0.5 * width) * side, (0.5 * dx + width * dy - 0.5 * width) * slanted)
        nearest = np.minimum(nearest, np.abs(border))
    return nearest


_PATTERNS = {"honeycomb": _hexagons, "triangular_honeycomb": _triangles, "square_grid": _squares,
             "auxetic_honeycomb": _auxetic}


def wall_distance(pattern: str, x: np.ndarray, y: np.ndarray, stretch: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """Distance to the middle of the nearest wall at cell coordinates."""
    return _PATTERNS[pattern](x, y, tuple(float(value) for value in stretch))


@lru_cache(maxsize=64)
def _wall_curve(pattern: str, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Densities and the half wall thickness for them, for a pattern stretched along its second axis."""
    width, height = PERIODS[pattern]
    samples = 384
    x = (np.arange(samples) + 0.5) / samples * width
    rows = max(8, round(samples * height * ratio / width))
    y = (np.arange(rows) + 0.5) / rows * height
    densities = np.linspace(0.001, 0.999, 999)
    return densities, np.quantile(wall_distance(pattern, x[:, None], y[None], (1.0, ratio)), densities)


def half_wall(pattern: str, density, stretch: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """Half the wall thickness of a cell with this relative density."""
    densities, walls = _wall_curve(pattern, round(float(stretch[1]) / float(stretch[0]), 4))
    return np.interp(density, densities, walls) * float(stretch[0])


__all__ = ["PERIODS", "SECTION_AXES", "half_wall", "wall_distance"]
