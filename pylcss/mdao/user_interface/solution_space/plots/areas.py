# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Calculate which color each place between the evaluated designs gets."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from PySide6 import QtCore
from scipy.spatial import cKDTree

__all__ = ["AreaThread", "color_areas"]

logger = logging.getLogger(__name__)

_PREVIEW, _FINE = (100, 3), (500, 5)  # pixels per side, designs that vote on a pixel
# A sampled range ends this many mean gaps, at most, before the axis does.
_BORDER = 10


def color_areas(
    points: np.ndarray, labels: np.ndarray, ranges: Sequence[tuple[float, float]], pixels: int, voters: int
) -> np.ndarray:
    """The label of most of the nearest points for each pixel, x first; 0 where nothing was sampled."""
    low, high = np.array(ranges, dtype=float).T
    places = (points - low) / (high - low)
    tree = cKDTree(places)
    middles = (np.arange(pixels) + 0.5) / pixels
    grid = np.stack(np.meshgrid(middles, middles, indexing="ij"), axis=-1).reshape(-1, 2)
    _distance, nearest = tree.query(grid, k=np.arange(1, min(voters, len(points)) + 1))
    votes = np.stack([np.count_nonzero(labels[nearest] == label, axis=1) for label in range(labels.max() + 1)])
    found = votes.argmax(axis=0)
    first, last = places.min(axis=0), places.max(axis=0)
    margin = _BORDER / len(points) * (last - first)
    found[np.any((grid < first - margin) | (grid > last + margin), axis=1)] = 0
    return found.reshape(pixels, pixels)


class AreaThread(QtCore.QThread):
    """Sends a coarse picture first and then the fine one."""

    preview_ready = QtCore.Signal(object)
    result_ready = QtCore.Signal(object)

    def __init__(self, points: np.ndarray, labels: np.ndarray, ranges: Sequence[tuple[float, float]]) -> None:
        super().__init__()
        self._input = points, labels, list(ranges)
        self._cancelled = False

    def stop(self) -> None:
        """Ask the thread to stop."""
        self._cancelled = True

    def run(self) -> None:
        try:
            for signal, detail in ((self.preview_ready, _PREVIEW), (self.result_ready, _FINE)):
                found = color_areas(*self._input, *detail)
                if self._cancelled:
                    return
                signal.emit(found)
        except Exception:
            logger.exception("The areas of the plot could not be calculated")
