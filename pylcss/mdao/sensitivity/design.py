# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The designs whose outputs give the Sobol indices.

Two independent matrices A and B hold one design per row. For every input i, AB_i is A with
column i of B, and BA_i is B with column i of A (Saltelli 2002,
doi:10.1016/S0010-4655(02)00280-1). The rows with one number in all these matrices form one
base sample.

The design without BA_i has twice the base samples for the same number of evaluations. Its S1
and ST are not more accurate, and it gives no S2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from pylcss.mdao.steps import nearest_step, step_count

__all__ = ["DISTRIBUTIONS", "SaltelliDesign", "SampledInput", "runs_per_base_sample"]

FloatArray = NDArray[np.float64]

DISTRIBUTIONS = ("unif", "logunif", "norm")
_NORMAL_RANGE = 3.0  # standard deviations between the mean and each end of the range


@dataclass(frozen=True)
class SampledInput:
    """An input that varies between two limits.

    ``norm`` is a normal distribution around the middle of the range, cut off at the
    limits, which lie three standard deviations away. With a ``step``, ``unif`` gives every
    allowed value the same probability, and the others round to the nearest one.
    """

    name: str
    low: float
    high: float
    distribution: str = "unif"
    step: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite([self.low, self.high]).all() or self.low >= self.high:
            raise ValueError(f"The design variable {self.name!r} needs a minimum below its maximum.")
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(f"The design variable {self.name!r} has the unknown distribution {self.distribution!r}.")
        if self.distribution == "logunif" and self.low <= 0.0:
            raise ValueError(f"The design variable {self.name!r} needs a minimum above zero for log-uniform sampling.")

    def values(self, probability: FloatArray) -> FloatArray:
        """The values of designs that are spread evenly over the probabilities."""
        values = self.positions(probability)
        return nearest_step(values, self.low, self.high, self.step) if self.step else values

    def positions(self, probability: FloatArray) -> FloatArray:
        """The values that the input stays below with these probabilities, between the steps too."""
        if self.distribution == "logunif":
            values = np.exp(np.log(self.low) + probability * np.log(self.high / self.low))
        elif self.distribution == "norm":
            tail = ndtr(-_NORMAL_RANGE)
            deviations = ndtri(tail + probability * (1.0 - 2.0 * tail))
            values = 0.5 * (self.low + self.high) + deviations * (self.high - self.low) / (2.0 * _NORMAL_RANGE)
        elif self.step:  # half a step more to both sides, as much as any other value has
            values = self.low + (probability * self.levels - 0.5) * self.step
        else:
            values = self.low + probability * (self.high - self.low)
        return np.clip(values, self.low, self.high)


    @property
    def levels(self) -> int | None:
        """How many values the input can have, if it has steps."""
        return step_count(self.low, self.high, self.step) if self.step else None


def runs_per_base_sample(inputs: int) -> int:
    return 2 * inputs + 2


class SaltelliDesign:
    """Base samples from a scrambled Sobol sequence.

    The columns of a base sample are A, B, AB_1 to AB_d and BA_1 to BA_d. A larger design
    with the same seed starts with the same base samples.
    """

    def __init__(self, inputs: Sequence[SampledInput], base_samples: int, *, seed: int = 0) -> None:
        if not inputs:
            raise ValueError("Sensitivity analysis needs at least one design variable that varies.")
        if len({item.name for item in inputs}) != len(inputs):
            raise ValueError("Every design variable needs its own name.")
        exponent = int(base_samples).bit_length() - 1
        if base_samples < 2 or base_samples != 1 << exponent:
            raise ValueError("The number of base samples must be a power of two.")
        self.inputs = tuple(inputs)
        self.base_samples = int(base_samples)
        self.seed = int(seed)

        count = len(self.inputs)
        sequence = qmc.Sobol(2 * count, scramble=True, rng=np.random.default_rng(self.seed))
        points = sequence.random_base2(exponent)
        self._probabilities = points[:, :count], points[:, count:]  # of A and B
        self._values = tuple(
            np.column_stack([item.values(part[:, index]) for index, item in enumerate(self.inputs)])
            for part in self._probabilities
        )
        mixed = np.eye(count, dtype=bool)
        self._from_b = np.vstack([np.zeros((1, count), bool), np.ones((1, count), bool), mixed, ~mixed])

    @property
    def shape(self) -> tuple[int, int]:
        """Base samples and designs per base sample."""
        return self.base_samples, runs_per_base_sample(len(self.inputs))

    def columns(self, numbers: NDArray[np.integer]) -> dict[str, FloatArray]:
        """The input values of the designs with these numbers, counted base sample by base sample."""
        base, column = np.divmod(numbers, len(self._from_b))
        a, b = self._values
        return {
            item.name: np.where(self._from_b[column, index], b[base, index], a[base, index])
            for index, item in enumerate(self.inputs)
        }

    def probabilities(self, index: int) -> tuple[FloatArray, FloatArray]:
        """Where the values of one input in A and in B lie in its distribution."""
        a, b = self._probabilities
        return a[:, index], b[:, index]
