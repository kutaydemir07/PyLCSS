# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Types of the solution-space package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int_]


class EvaluatableProblem(Protocol):
    """What the algorithms need from a model."""

    def evaluate_matrix(self, values: FloatArray) -> FloatArray:
        """Evaluate all quantities of interest for column-oriented samples."""


class SampleBatch(TypedDict):
    """Evaluated samples, as the solvers return them and the page shows them."""

    points: FloatArray
    is_good: BoolArray
    is_bad: BoolArray
    qoi_values: FloatArray
    violation_idx: IntArray


@dataclass(frozen=True)
class SolveSummary:
    """What a solution-space result is worth, for display next to the box."""

    status: str  # "verified", "unverified", "degenerate", "not_found", "cancelled"
    message: str
    good_fraction: float = float("nan")  # share of good designs in the final test
    good_fraction_lower_bound: float = float("nan")  # at ``confidence``
    confidence: float = 0.95
    target_good_fraction: float = 0.99
    sample_count: int = 0  # independent designs in the final test
    evaluations: int = 0
    seed: int | None = None
    degenerate_variables: tuple[int, ...] = ()  # indices with practically no width


Report = Callable[[str], None]  # receives one line about the current step
ShouldStop = Callable[[], bool]


__all__ = [
    "BoolArray",
    "EvaluatableProblem",
    "FloatArray",
    "IntArray",
    "Report",
    "SampleBatch",
    "ShouldStop",
    "SolveSummary",
]
