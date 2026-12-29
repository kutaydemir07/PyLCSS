# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Volume of sampled level fields, and the wall offset that gives the cells a relative density."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: Width of a histogram bin, in grid spacings.
BIN = 0.02


@njit(parallel=True, cache=True)
def _filled_samples(level, spacing):
    """Sum of the share of each sample cell that is filled, for a level that is a distance."""
    total = 0.0
    for i in prange(level.shape[0]):
        part = 0.0
        for value in level[i].flat:
            part += min(max(value / spacing + 0.5, 0.0), 1.0)
        total += part
    return total


@njit(parallel=True, cache=True)
def _histogram(level, core, spacing, low, width, count):
    slabs = level.shape[0]
    bins = np.zeros((slabs, count))
    for i in prange(slabs):
        for j in range(level.shape[1]):
            for k in range(level.shape[2]):
                weight = min(max(core[i, j, k] / spacing + 0.5, 0.0), 1.0)
                if weight > 0.0:
                    at = (level[i, j, k] - low) / width
                    bins[i, int(min(max(at, 0.0), count - 1.0))] += weight
    total = np.zeros(count)
    for i in range(slabs):
        total += bins[i]
    return total


def filled_volume(level: np.ndarray, spacing) -> float:
    """Volume where ``level`` is positive, in mm³."""
    return float(_filled_samples(level, float(np.mean(spacing))) * np.prod(spacing))


class CellDensity:
    """Relative density of the cells inside a region, as a function of the offset of their walls.

    ``level`` is the level field of the cells, and the region is where ``core`` is positive.
    """

    def __init__(self, level: np.ndarray, core: np.ndarray, spacing):
        step = float(np.mean(spacing))
        # Far from a strut the level of an irregular network is minus infinity.
        finite = level[np.isfinite(level)]
        low, high = float(finite.min()), float(finite.max())
        width = max(BIN * step, (high - low) / 100_000)
        count = max(1, int(np.ceil((high - low) / width)))
        self.weights = _histogram(level, core, step, low, width, count)
        self.levels = low + (np.arange(count) + 0.5) * width
        self.step, self.samples = step, float(self.weights.sum())
        self.volume = self.samples * float(np.prod(spacing))

    def at(self, offset: float) -> float:
        filled = np.clip((self.levels + offset) / self.step + 0.5, 0.0, 1.0)
        return float(self.weights @ filled) / self.samples

    def offset_for(self, density: float) -> float:
        """Offset in mm that gives the cells this mean relative density."""
        low, high = -float(self.levels[-1]) - self.step, -float(self.levels[0]) + self.step
        for _ in range(50):
            middle = 0.5 * (low + high)
            if self.at(middle) < density:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


__all__ = ["CellDensity", "filled_volume"]
