# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""A model, its design space and its limits, as the box algorithms use them."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .contracts import EvaluatableProblem, FloatArray, SampleBatch
from .design_space import DesignSpace, latin_hypercube
from .evaluation import CountedProblem
from .limits import Limits


class BoxProblem:
    """Evaluate normalized designs, which are columns with values from 0 to 1."""

    def __init__(
        self,
        model: EvaluatableProblem,
        space: DesignSpace,
        limits: Limits,
        max_evaluations: Optional[int] = None,
    ) -> None:
        self.counter = CountedProblem(model, max_evaluations)
        self.space = space
        self.limits = limits

    @property
    def dimension(self) -> int:
        return self.space.dimension

    @property
    def cell_widths(self) -> FloatArray:
        """Width of one allowed value for each variable, 0 without a step."""
        return self.space.cell_widths

    def outputs(self, designs: FloatArray, held: FloatArray) -> FloatArray:
        """Return one row per output for free and held inputs of equal column count."""
        return self._evaluate(self.space.values(designs, held))

    def evaluate(self, designs: FloatArray, rng: np.random.Generator) -> SampleBatch:
        """Evaluate designs with random values of the held ranges."""
        values = self.space.values(
            designs, self.space.random_held(designs.shape[1], rng)
        )
        return self.limits.judge(values, self._evaluate(values))

    def sample(
        self, box: FloatArray, count: int, rng: np.random.Generator
    ) -> tuple[FloatArray, SampleBatch]:
        """Draw designs uniformly from a box; return them normalized and evaluated."""
        designs = latin_hypercube(box, count, rng)
        return designs, self.evaluate(designs, rng)

    def on_steps(self, box: FloatArray) -> FloatArray:
        """Move the sides of a box so that it starts and ends on allowed values."""
        return self.space.on_steps(box)

    def _evaluate(self, values: FloatArray) -> FloatArray:
        outputs = np.atleast_2d(self.counter.evaluate_matrix(values))
        expected = (self.limits.output_count, values.shape[1])
        if outputs.shape != expected:
            raise ValueError(
                f"The model returned results of shape {outputs.shape} instead of {expected}."
            )
        return outputs


__all__ = ["BoxProblem"]
