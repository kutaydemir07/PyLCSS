# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Clean cuts of the cells at the surface of the part."""
from __future__ import annotations

from numba import njit, prange
import numpy as np


#: How fast a cover over a pore gets its own thickness back beyond the film, without a jump at the rim of the pore.
_COVER_SLOPE = 4.0


@njit(cache=True)
def _interpolated(values, x, y, z):
    """Value between the samples, at a position in samples."""
    nx, ny, nz = values.shape
    x, y, z = min(max(x, 0.0), nx - 1.0), min(max(y, 0.0), ny - 1.0), min(max(z, 0.0), nz - 1.0)
    i, j, k = min(int(x), nx - 2), min(int(y), ny - 2), min(int(z), nz - 2)
    u, v, w = x - i, y - j, z - k
    total = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                weight = (u if a else 1.0 - u) * (v if b else 1.0 - v) * (w if c else 1.0 - w)
                if weight > 0.0:
                    total += weight * values[i + a, j + b, k + c]
    return total


@njit(cache=True, parallel=True)
def _extended(level, depth, spacing, films, result):
    nx, ny, nz = level.shape
    outside = -2.0 * spacing.max()
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                here, film = depth[i, j, k], films[i, j, k]
                if not outside < here < film:
                    continue
                left, right = max(i - 1, 0), min(i + 1, nx - 1)
                front, back = max(j - 1, 0), min(j + 1, ny - 1)
                below, above = max(k - 1, 0), min(k + 1, nz - 1)
                gx = (depth[right, j, k] - depth[left, j, k]) / ((right - left) * spacing[0])
                gy = (depth[i, back, k] - depth[i, front, k]) / ((back - front) * spacing[1])
                gz = (depth[i, j, above] - depth[i, j, below]) / ((above - below) * spacing[2])
                length = np.sqrt(gx * gx + gy * gy + gz * gz)
                if length < 0.5:  # The middle of a thin plate has no direction to the inside.
                    continue
                way = (film - here) / length
                below_film = _interpolated(
                    level, i + way * gx / spacing[0], j + way * gy / spacing[1], k + way * gz / spacing[2])
                # A cover that is thick enough keeps its thickness.
                cover = max(level[i, j, k] - below_film, 0.0)
                result[i, j, k] = below_film + min(cover, _COVER_SLOPE * max(below_film, 0.0))


def squared_edges(level: np.ndarray, depth: np.ndarray, spacing, film) -> np.ndarray:
    """Level field of the cells that continues straight through the last ``film`` below the surface.

    Cells that are only cut at the surface end in films and knife edges of any thickness, which cannot be
    printed and give stress peaks. ``depth`` is the distance below the surface, and ``film`` one value or a field.
    """
    result = level.copy()
    _extended(level, depth, np.asarray(spacing, dtype=float),
              np.broadcast_to(np.asarray(film, dtype=np.float32), level.shape), result)
    return result


__all__ = ["squared_edges"]
