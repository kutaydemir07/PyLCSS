# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Design variables that only take some values, such as a number of teeth.

The allowed values are ``lower``, ``lower + step`` and so on, up to ``upper``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ["covered_share", "nearest_step", "step_count"]


def step_count(lower: float, upper: float, step: float) -> int:
    """How many values are allowed."""
    # 0 to 1 in steps of 0.1 has 11 values, although 1 / 0.1 may be just below 10.
    return math.floor((upper - lower) / step * (1 + 1e-9) + 1e-9) + 1


def nearest_step(values: np.ndarray | float, lower: float, upper: float, step: float) -> np.ndarray:
    """Move each value to the nearest one that is allowed."""
    number = np.round((np.asarray(values, dtype=float) - lower) / step)
    moved = lower + step * np.clip(number, 0, step_count(lower, upper, step) - 1)
    # 0.1 * 3 is 0.30000000000000004; twelve digits of the largest value are enough.
    largest = max(abs(lower), abs(upper), step)
    return np.round(moved, max(0, 11 - math.floor(math.log10(largest))))


def covered_share(ranges: np.ndarray, whole: np.ndarray, steps: Sequence[float]) -> np.ndarray:
    """How much of each row of *whole* the row of *ranges* covers, from 0 to 1.

    Both hold a lower and an upper side per row. With a step it is the share of the allowed
    values, so a single one of ten is 0.1; without one, and where *whole* is one value, it is
    the ratio of the widths, and 1. A range that ends before it starts covers nothing.
    """
    shares = np.ones(len(ranges))
    for row, ((low, high), (lower, upper), step) in enumerate(zip(ranges, whole, steps)):
        if not low <= high:
            shares[row] = 0.0
        elif upper > lower:
            shares[row] = step_count(low, high, step) / step_count(lower, upper, step) if step else (
                (high - low) / (upper - lower))
    return np.clip(shares, 0.0, 1.0)
