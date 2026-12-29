# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What moving each side of a box costs, estimated from designs around the box.

Let ``q`` be the share of bad designs in a box and ``b`` the share of bad designs on one
of its sides. Moving that side outwards by a small part ``s`` of the interval width
multiplies the volume by ``1 + s`` and raises ``q`` by ``s * (b - q)``. The largest box
with a given ``q`` therefore has the same excess ``b - q`` on all sides that can move
(Karush-Kuhn-Tucker conditions of the problem in https://doi.org/10.1002/nme.4450).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .contracts import FloatArray
from .sample_pool import SamplePool

# Depths of the layer that a side is judged by, relative to the interval width. Limits on
# single variables are known sharply and need a thin layer; where good designs turn bad
# gradually, only a thick layer holds enough designs to compare two sides.
_DEPTHS = (0.15, 0.05, 0.015, 0.005)
_CONSISTENT = 2.0  # standard errors
_PATH_STEPS = 4  # bisections of the last step along a path
_OUTWARDS = np.array([[-1.0, 1.0]])


class BoxSides:
    """Estimates for boxes inside ``region``, from the designs of a pool."""

    def __init__(
        self,
        pool: SamplePool,
        region: FloatArray,
        core: Optional[FloatArray] = None,
    ) -> None:
        self._points, bad, self._weights = pool.within(region)
        self._bad_weights = self._weights * bad
        self._region = region
        self._core = core

    def bad_share(self, box: FloatArray) -> float:
        inside = np.all(
            (self._points >= box[:, :1]) & (self._points <= box[:, 1:]), axis=0
        )
        total = np.sum(self._weights[inside])
        return float(np.sum(self._bad_weights[inside]) / total) if total > 0 else 1.0

    def costs(self, box: FloatArray) -> FloatArray:
        """Return the excess of bad designs on each side as ``(dimension, 2)``."""
        inside = (self._points >= box[:, :1]) & (self._points <= box[:, 1:])
        missed = np.sum(~inside, axis=0)
        share = np.ones_like(box)
        for row, width in enumerate(box[:, 1] - box[:, 0]):
            # Inside the box, or outside of it only in this variable.
            beside = (missed == 0) | ((missed == 1) & ~inside[row])
            weights = self._weights[beside]
            bad_weights = self._bad_weights[beside]
            for side in (0, 1):
                distances = np.abs(self._points[row, beside] - box[row, side]) / width
                share[row, side] = _share_at_side(distances, weights, bad_weights)
        return np.maximum(share - self.bad_share(box), 0.0)

    def move(self, box: FloatArray, steps: FloatArray) -> FloatArray:
        """Move each side outwards by a share of its interval width."""
        moved = box + _OUTWARDS * steps * (box[:, 1:] - box[:, :1])
        if self._core is not None:
            moved = np.column_stack(
                (
                    np.minimum(moved[:, 0], self._core[:, 0]),
                    np.maximum(moved[:, 1], self._core[:, 1]),
                )
            )
        return np.column_stack(
            (
                np.maximum(moved[:, 0], self._region[:, 0]),
                np.minimum(moved[:, 1], self._region[:, 1]),
            )
        )

    def balance(self, box: FloatArray, costs: FloatArray, step: float) -> FloatArray:
        """Move cheap sides outwards and expensive ones inwards."""
        typical = _typical_cost(box, costs)
        if typical == 0.0:
            return box
        return self.move(box, step * np.clip(1.0 - costs / typical, -1.0, 1.0))

    def fit(
        self, box: FloatArray, costs: FloatArray, share: float
    ) -> Optional[FloatArray]:
        """Grow or shrink the box until its share of bad designs is ``share``.

        Shrinking moves the expensive sides most, growing the cheap ones. Returns
        ``None`` if the share is out of reach within a moderate change of the volume.
        """
        typical = _typical_cost(box, costs)
        relative = costs / typical if typical > 0.0 else np.zeros_like(costs)
        inwards = np.minimum(relative, 3.0)
        outwards = np.clip(2.0 - relative, 0.0, 2.0)

        def along(length: float) -> FloatArray:
            return self.move(box, length * (outwards if length > 0.0 else inwards))

        stride = 0.1 / box.shape[0]
        length = 0.0
        if self.bad_share(box) <= share:
            while length < 0.5:
                larger = along(length + stride)
                if self.bad_share(larger) > share or np.array_equal(
                    larger, along(length)
                ):
                    break
                length += stride
        else:
            while True:
                length -= stride
                smaller = along(length)
                if length < -30 * stride or np.any(smaller[:, 1] <= smaller[:, 0]):
                    return None
                if self.bad_share(smaller) <= share:
                    break
        too_long = length + stride
        for _ in range(_PATH_STEPS):
            middle = 0.5 * (length + too_long)
            if self.bad_share(along(middle)) <= share:
                length = middle
            else:
                too_long = middle
        return along(length)

    def shrink(self, box: FloatArray, costs: FloatArray, step: float) -> FloatArray:
        """Move every side inwards in proportion to its cost, at most by ``step``."""
        largest = np.max(costs)
        return self.move(box, -step * costs / largest) if largest > 0.0 else box


def _share_at_side(
    distances: FloatArray, weights: FloatArray, bad_weights: FloatArray
) -> float:
    """Return the share of bad designs at distance zero.

    Uses the thickest layer that agrees with all thinner ones (O. Lepski, "On a Problem
    of Adaptive Estimation in Gaussian White Noise", 1991).
    """
    estimate = 1.0
    lowest, highest = 0.0, 1.0
    for depth in reversed(_DEPTHS):
        near = distances <= depth
        count = np.count_nonzero(near)
        if not count:
            continue
        share = float(np.sum(bad_weights[near]) / np.sum(weights[near]))
        if not lowest <= share <= highest:
            break
        estimate = share
        smoothed = (share * count + 1.0) / (count + 2.0)
        error = _CONSISTENT * np.sqrt(smoothed * (1.0 - smoothed) / count)
        lowest, highest = max(lowest, share - error), min(highest, share + error)
    return estimate


def _typical_cost(box: FloatArray, costs: FloatArray) -> float:
    """Return the mean cost of the sides that do not lie on the design space."""
    movable = np.column_stack((box[:, 0] > 1e-12, box[:, 1] < 1.0 - 1e-12))
    return float(np.mean(costs[movable])) if np.any(movable) else 0.0


__all__ = ["BoxSides"]
