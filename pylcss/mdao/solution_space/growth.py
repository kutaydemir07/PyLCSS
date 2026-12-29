# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""Phase I: grow a box and cut bad designs off, until its volume no longer grows."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .contracts import BoolArray, FloatArray, Report, ShouldStop

# Draws designs from a box, returns them and which are good.
Sampler = Callable[[FloatArray, int], tuple[FloatArray, BoolArray]]
Trimmer = Callable[[FloatArray, FloatArray, BoolArray], FloatArray]

GROWTH_DESIGNS = 200  # per round
# Share of good designs that growth aims for; 0.5 to 0.6 is recommended in
# D. Tröndle, "Computation of Generalized Solution Spaces" (Basel, 2020), 2.4.2.
_TARGET_SHARE = 0.6
_FEWEST_GOOD = 0.1  # with fewer good designs, the cuts cannot be placed
_FIRST_GROWTH = 0.5
_MAX_GROWTH = 2.0
_MAX_ROUNDS = 100
_WINDOW = 6  # rounds that are averaged


def grow_box(
    box: FloatArray,
    sample: Sampler,
    trim: Trimmer,
    should_stop: ShouldStop,
    report: Report,
    *,
    designs_per_round: int = GROWTH_DESIGNS,
    max_rounds: int = _MAX_ROUNDS,
) -> FloatArray:
    """Return the grown box.

    The growth rate follows ``g_k = (a / a_target) * g_(k-1)`` with the share ``a``
    of good designs in the grown box, as in L. Graff, H. Harbrecht, M. Zimmermann,
    "On the computation of solution spaces in high dimensions" (2016),
    https://doi.org/10.1007/s00158-016-1454-x.
    """
    # At most a fourfold volume in the first step, also in high dimensions.
    growth = min(_FIRST_GROWTH, 0.5 * (4.0 ** (1.0 / max(1, len(box))) - 1.0))
    log_volumes: list[float] = []
    for number in range(1, max_rounds + 1):
        if should_stop():
            break
        candidate = expand_box(box, growth)
        if np.array_equal(candidate, box):
            break  # it fills the design space
        designs, good = sample(candidate, designs_per_round)
        share = float(np.mean(good))
        growth = min(growth * max(share / _TARGET_SHARE, 0.25), _MAX_GROWTH)
        if number % 5 == 0:
            report(f"growing the box, round {number}")
        if share < _FEWEST_GOOD:
            continue
        box = trim(candidate, designs, good)
        log_volumes.append(float(np.sum(np.log(box[:, 1] - box[:, 0]))))
        if has_settled(log_volumes, _WINDOW, tolerance=1e-4):
            break
    return box


def expand_box(box: FloatArray, growth: float) -> FloatArray:
    """Move every side outwards by a share of the interval width, up to 0 and 1.

    Growth relative to the box, not to the design space, follows the paper above,
    Section 3.1. A tight variable then does not slow down the growth of the others.
    """
    step = growth * (box[:, 1] - box[:, 0])
    return np.column_stack(
        (np.maximum(0.0, box[:, 0] - step), np.minimum(1.0, box[:, 1] + step))
    )


def has_settled(log_volumes: list[float], window: int, tolerance: float) -> bool:
    """Tell whether the mean volume stopped growing beyond its scatter.

    Single volumes scatter by several percent between samples, so the mean of the last
    ones is compared with the mean of those before them.
    """
    if len(log_volumes) < 2 * window:
        return False
    earlier = np.array(log_volumes[-2 * window : -window])
    recent = np.array(log_volumes[-window:])
    scatter = np.sqrt((np.var(earlier, ddof=1) + np.var(recent, ddof=1)) / window)
    return float(np.mean(recent) - np.mean(earlier)) <= max(tolerance, scatter)


__all__ = ["GROWTH_DESIGNS", "Sampler", "Trimmer", "expand_box", "grow_box", "has_settled"]
