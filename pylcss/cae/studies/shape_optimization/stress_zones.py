# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The highest stress in every zone of a part, for the search.

When the dimensions change, the highest stress of a part jumps from one notch to another. The
interpolation of the search is smooth and goes wrong at such a jump. A limit on the highest stress
of every zone is the same limit, and each of these stresses changes smoothly.

Stress limits by region: C. Le, J. Norato, T. Bruns, C. Ha and D. Tortorelli, "Stress-based topology
optimization for continua", Structural and Multidisciplinary Optimization 41 (2010) 605-620.
"""

from __future__ import annotations

import numpy as np

# More zones separate the notches better, but every zone is one more limit to interpolate.
_MOST_ZONES = 16


def zone_grid(points: np.ndarray) -> tuple[int, ...]:
    """Number of zones along every axis, so that the zones are about as long as wide."""
    size = np.ptp(points, axis=0)
    grid = np.ones(len(size), dtype=int)
    for longest in range(1, _MOST_ZONES + 1):
        finer = np.maximum(1, np.round(longest * size / size.max()).astype(int))
        if finer.prod() > _MOST_ZONES:
            break
        grid = finer
    return tuple(int(count) for count in grid)


def highest_by_zone(points: np.ndarray, values: np.ndarray, grid: tuple[int, ...]) -> np.ndarray:
    """Highest value of every zone, 0 in a zone without nodes. The grid stretches with the part."""
    low, size = points.min(axis=0), np.maximum(np.ptp(points, axis=0), 1e-12)
    cells = np.minimum(((points - low) / size * grid).astype(int), np.array(grid) - 1)
    highest = np.zeros(int(np.prod(grid)))
    np.fmax.at(highest, np.ravel_multi_index(tuple(cells.T), grid), values)
    return highest
