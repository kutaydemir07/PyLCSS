# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""The share of good designs that a box must hold, and the test with new random designs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .box_problem import BoxProblem
from .confidence import attempt_level, good_fraction_lower_bound, smallest_test
from .contracts import FloatArray, SampleBatch

__all__ = ["FinalTest", "Requirement", "check_box", "first_test_size"]


@dataclass(frozen=True)
class Requirement:
    """The share of good designs that a box must hold, and how it is tested."""

    good_share: float = 0.99
    confidence: float = 0.95
    test_designs: int = 2000

    def __post_init__(self) -> None:
        if not 0.0 < self.good_share < 1.0 or not 0.0 < self.confidence < 1.0:
            raise ValueError("The good share and the confidence must be between 0 and 1.")
        if self.test_designs < 1:
            raise ValueError("The final test needs at least one design.")


@dataclass(frozen=True)
class FinalTest:
    """Independent random designs from a finished box."""

    samples: SampleBatch
    lower_bound: float  # of the true share of good designs
    passed: bool

    @property
    def count(self) -> int:
        return int(self.samples["is_good"].size)

    @property
    def good(self) -> int:
        return int(np.count_nonzero(self.samples["is_good"]))


def first_test_size(requirement: Requirement, available: float) -> int:
    """Return how many designs a test takes, fewer under an evaluation limit."""
    level = attempt_level(requirement.confidence, 1)
    return max(
        smallest_test(requirement.good_share, level),
        int(min(requirement.test_designs, 0.25 * available)),
    )


def check_box(
    problem: BoxProblem, bounds: FloatArray, requirement: Requirement, rng: np.random.Generator
) -> FinalTest:
    """Test a box that was not computed, given with the range of every model input."""
    count = max(
        requirement.test_designs, smallest_test(requirement.good_share, requirement.confidence)
    )
    _designs, samples = problem.sample(problem.space.box(bounds), count, rng)
    good = int(np.count_nonzero(samples["is_good"]))
    lower_bound = good_fraction_lower_bound(good, count, requirement.confidence)
    return FinalTest(samples, lower_bound, lower_bound >= requirement.good_share)
