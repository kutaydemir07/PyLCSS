# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The limits of the outputs, and which designs meet them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import BoolArray, FloatArray, SampleBatch

FAILED_EVALUATION = -1  # ``violation_idx`` of a design without usable outputs
_ROUNDING = 1e-12  # a limit missed by less than this share of itself counts as met


@dataclass(frozen=True)
class Limits:
    """Lower and upper limit of every output; infinite where there is none."""

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        lower, upper = np.array(self.lower, float), np.array(self.upper, float)
        if lower.ndim != 1 or lower.size == 0 or upper.shape != lower.shape:
            raise ValueError("The limits must be equally long, non-empty vectors.")
        if np.any(np.isnan(lower) | np.isnan(upper)):
            raise ValueError("A limit must be a number.")
        if np.any(lower > upper):
            raise ValueError("A lower limit is above the upper limit of its quantity of interest.")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def output_count(self) -> int:
        return self.lower.size

    def are_same_as(self, other: Limits) -> bool:
        return np.array_equal(self.lower, other.lower) and np.array_equal(
            self.upper, other.upper
        )

    def met_by(self, values: FloatArray) -> BoolArray:
        """Return which columns of outputs are finite and within all limits.

        A limit missed by rounding, relative to the limit itself, counts as met.
        """
        lower = self.lower - _rounding_of(self.lower)
        upper = self.upper + _rounding_of(self.upper)
        inside = (values >= lower[:, None]) & (values <= upper[:, None])
        return np.all(inside & np.isfinite(values), axis=0)

    def scales(self, values: FloatArray) -> FloatArray:
        """Return the size of every limit, so that slacks in different units compare.

        The size is the magnitude of the limit or the width of its interval, whichever
        is smaller. A limit of zero has no magnitude; the typical magnitude of the
        output in ``values`` replaces it. Upper limits come first, then lower limits.
        """
        limits = np.concatenate((self.upper, self.lower))
        widths = np.tile(self.upper - self.lower, 2)
        typical = np.tile(typical_magnitudes(values), 2)
        size = np.where(limits == 0.0, typical, np.abs(limits))
        size = np.where(size > 0.0, size, np.inf)
        size = np.where(widths > 0.0, np.minimum(size, widths), size)
        return np.where(np.isfinite(size), size, 1.0)

    def judge(self, points: FloatArray, values: FloatArray) -> SampleBatch:
        """Classify evaluated designs, given as columns of inputs and outputs.

        ``violation_idx`` names the limit with the smallest slack relative to its size,
        upper limits first, then lower limits, or ``FAILED_EVALUATION``.
        """
        with np.errstate(invalid="ignore"):
            slack = np.vstack(
                (self.upper[:, None] - values, values - self.lower[:, None])
            )
        finite = np.all(np.isfinite(values), axis=0)
        relative = slack / self.scales(values)[:, None]
        relative[:, ~finite] = -np.inf
        good = self.met_by(values)
        return {
            "points": points,
            "qoi_values": values,
            "is_good": good,
            "is_bad": ~good,
            "violation_idx": np.where(
                finite, np.argmin(relative, axis=0), FAILED_EVALUATION
            ),
        }


def typical_magnitudes(values: FloatArray) -> FloatArray:
    """Return the median magnitude of each output, 0 where it is always zero."""
    typical = np.zeros(values.shape[0])
    for row, output in enumerate(np.abs(values)):
        used = output[np.isfinite(output) & (output > 0.0)]
        if used.size:
            typical[row] = np.median(used)
    return typical


def _rounding_of(limits: FloatArray) -> FloatArray:
    return np.where(np.isfinite(limits), _ROUNDING * np.abs(limits), 0.0)


__all__ = ["FAILED_EVALUATION", "Limits", "typical_magnitudes"]
