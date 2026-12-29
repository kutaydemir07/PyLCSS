# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Designs of several overlapping boxes, weighted so that they act as one uniform sample."""

from __future__ import annotations

import numpy as np

from .contracts import BoolArray, FloatArray


class SamplePool:
    """Keep all tested designs, so that no evaluation is used only once.

    Every batch is uniform in its own box, so a region covered by several boxes holds
    more designs than others. The weight of a design is one over the number of designs
    expected per volume at its position, summed over all boxes that contain it. This is
    the balance heuristic of E. Veach, L. Guibas, "Optimally Combining Sampling
    Techniques for Monte Carlo Rendering" (1995), https://doi.org/10.1145/218380.218498.
    """

    def __init__(self, dimension: int) -> None:
        self._points = np.zeros((dimension, 0))
        self._bad = np.zeros(0, dtype=bool)
        self._density = np.zeros(0)
        self._boxes: list[tuple[FloatArray, float]] = []
        self._reference = 0.0  # keeps the densities near 1 in many dimensions

    def add(self, bounds: FloatArray, points: FloatArray, bad: BoolArray) -> None:
        """Add designs that were drawn uniformly from ``bounds``."""
        count = points.shape[1]
        log_density = np.log(count) - np.sum(np.log(bounds[:, 1] - bounds[:, 0]))
        if not self._boxes:
            self._reference = log_density
        density = float(np.exp(log_density - self._reference))
        self._density += density * _inside(self._points, bounds)
        own = np.full(count, density)
        for box, box_density in self._boxes:
            own += box_density * _inside(points, box)
        self._boxes.append((bounds.copy(), density))
        self._points = np.hstack((self._points, points))
        self._bad = np.append(self._bad, bad)
        self._density = np.append(self._density, own)

    def within(self, bounds: FloatArray) -> tuple[FloatArray, BoolArray, FloatArray]:
        """Return the designs in ``bounds``, which of them are bad, and their weights."""
        chosen = _inside(self._points, bounds)
        return self._points[:, chosen], self._bad[chosen], 1.0 / self._density[chosen]


def _inside(points: FloatArray, bounds: FloatArray) -> BoolArray:
    return np.all((points >= bounds[:, :1]) & (points <= bounds[:, 1:]), axis=0)


__all__ = ["SamplePool"]
