# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""New samples for the plots of one or several boxes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from .box_problem import BoxProblem
from .contracts import FloatArray, SampleBatch
from .samples import merge_samples

# The numbers of the variables and, after them, outputs that a plot shows, with the range of each axis
PlotAxes = Mapping[int, tuple[float, float]]


def sample_for_plots(
    problem: BoxProblem,
    boxes: Sequence[FloatArray],
    plots: Sequence[PlotAxes],
    count: int,
    rng: np.random.Generator,
    *,
    others_at_center: bool = False,
) -> list[SampleBatch]:
    """Return one batch of about ``count`` samples per plot, bad designs first.

    ``boxes`` hold the range of every model input. In a plot of design variables, these
    take values from the whole range of their axes, so that the limits of the good region
    outside of the box are visible; the other variables stay in the box, or with
    ``others_at_center`` at its center. A plot with an output shows designs from the box.
    """
    per_box = max(1, math.ceil(count / max(1, len(boxes))))
    free_row = np.cumsum(problem.space.free) - 1
    batches = []
    for axes in plots:
        inputs = [axis for axis in axes if axis < problem.space.free.size]
        shown = [int(free_row[axis]) for axis in inputs if problem.space.free[axis]]
        parts = []
        for bounds in boxes:
            region = problem.space.box(bounds)
            if others_at_center and shown:
                others = np.setdiff1d(np.arange(problem.dimension), shown)
                region[others] = np.mean(region[others], axis=1, keepdims=True)
            if len(inputs) == len(axes):
                on_display = np.array(bounds, dtype=float)
                on_display[inputs] = [axes[axis] for axis in inputs]
                region[shown] = np.clip(problem.space.box(on_display)[shown], 0.0, 1.0)
            parts.append(problem.sample(region, per_box, rng)[1])
        batches.append(merge_samples(parts, bad_first=True))
    return batches


__all__ = ["PlotAxes", "sample_for_plots"]
