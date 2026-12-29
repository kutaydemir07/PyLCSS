# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Counting and limiting of model evaluations during one solve."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

import numpy as np

from ..problem import ModelEvaluationError
from .contracts import EvaluatableProblem, FloatArray


class EvaluationLimitReached(RuntimeError):
    """Raised instead of starting a batch that would exceed the limit."""


class CountedProblem:
    """Forward evaluations to a model, count them, and enforce an optional limit."""

    def __init__(
        self, problem: EvaluatableProblem, max_evaluations: Optional[int] = None
    ) -> None:
        self._problem = problem
        # Steps and names, for the solvers.
        self.design_variables = getattr(problem, "design_variables", ())
        self.quantities_of_interest = getattr(problem, "quantities_of_interest", ())
        self._limit = max_evaluations
        self._reserved = 0
        self._output_count: Optional[int] = None
        self._lock = threading.Lock()
        self.evaluations = 0

    @property
    def available(self) -> float:
        """Evaluations that may still be used, not counting the reserved ones."""
        if self._limit is None:
            return float("inf")
        return max(0, self._limit - self._reserved - self.evaluations)

    @contextmanager
    def reserve(self, count: int) -> Iterator[None]:
        """Keep ``count`` evaluations back for a later step."""
        with self._lock:
            self._reserved += count
        try:
            yield
        finally:
            with self._lock:
                self._reserved -= count

    def evaluate_matrix(self, values: FloatArray) -> FloatArray:
        count = values.shape[1]
        with self._lock:
            if count > self.available:
                raise EvaluationLimitReached(
                    f"The limit of {self._limit} model evaluations is reached."
                )
            self.evaluations += count
        try:
            outputs = np.asarray(self._problem.evaluate_matrix(values), dtype=float)
        except ModelEvaluationError:
            # A small batch may lie entirely where the model cannot be evaluated.
            # That only means bad designs once the model has worked elsewhere.
            if self._output_count is None:
                raise
            return np.full((self._output_count, count), np.nan)
        if outputs.ndim == 2:
            self._output_count = outputs.shape[0]
        return outputs


__all__ = ["CountedProblem", "EvaluationLimitReached"]
