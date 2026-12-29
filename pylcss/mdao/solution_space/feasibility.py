# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Limits and objectives in comparable units, for the search of a good design."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import numpy as np

from .box_problem import BoxProblem
from .contracts import BoolArray, FloatArray
from .limits import Limits, typical_magnitudes

# Stands in for the margin of a design that the model cannot evaluate.
_FAILED_MARGIN = -10.0


class Feasibility:
    """How far normalized designs, given as columns, stay inside all limits.

    Held ranges are represented by a few scenarios, and a design only counts as good
    when it meets the limits in all of them. ``reference_outputs`` are outputs of designs
    from the whole design space; they set the units of the margins.
    """

    def __init__(
        self,
        problem: BoxProblem,
        rng: np.random.Generator,
        reference_outputs: FloatArray,
        objectives: Optional[Mapping[int, float]] = None,
    ) -> None:
        self._problem = problem
        self._limits = problem.limits
        self._scenarios = problem.space.held_scenarios(rng)
        self._objectives = dict(objectives or {})  # weight per output index
        self._scales = _spread_scales(problem.limits, reference_outputs)
        self._limited = np.isfinite(
            np.concatenate((problem.limits.upper, problem.limits.lower))
        )
        typical = typical_magnitudes(reference_outputs)
        self._objective_scales = np.where(typical > 0.0, typical, 1.0)

    @property
    def dimension(self) -> int:
        return self._problem.dimension

    @property
    def cell_widths(self) -> FloatArray:
        return self._problem.cell_widths

    @property
    def scenario_count(self) -> int:
        return self._scenarios.shape[1]

    def outputs(self, designs: FloatArray) -> FloatArray:
        """Return the outputs as ``(output, scenario, design)``."""
        count = designs.shape[1]
        values = self._problem.outputs(
            np.tile(designs, self.scenario_count),
            np.repeat(self._scenarios, count, axis=1),
        )
        return values.reshape(-1, self.scenario_count, count)

    def margins(self, designs: FloatArray) -> FloatArray:
        """Return one row per limit and scenario; negative means violated."""
        return self.margins_of(self.outputs(designs))

    def margins_of(self, values: FloatArray) -> FloatArray:
        """Return the margins of outputs given as ``(output, scenario, design)``."""
        lower, upper = self._limits.lower, self._limits.upper
        with np.errstate(invalid="ignore"):
            slack = np.concatenate(
                (upper[:, None, None] - values, values - lower[:, None, None])
            )
        relative = slack[self._limited] / self._scales[self._limited, None, None]
        relative[:, ~np.all(np.isfinite(values), axis=0)] = _FAILED_MARGIN
        return relative.reshape(-1, values.shape[2])

    def have_failed(self, margins: FloatArray) -> BoolArray:
        """Return for each column of ``margins`` whether the model gave no value there."""
        return np.all(margins == _FAILED_MARGIN, axis=0)

    def worst_margin(self, designs: FloatArray) -> FloatArray:
        """Return the smallest margin of each design over limits and scenarios."""
        return np.min(self.margins(designs), axis=0, initial=np.inf)

    def worst_margin_of_samples(self, outputs: FloatArray) -> FloatArray:
        """Return the smallest margin of designs whose outputs are known."""
        return np.min(self.margins_of(outputs[:, None, :]), axis=0, initial=np.inf)

    def missed_output(self, design: FloatArray) -> int:
        """Return the output whose limit a design misses most in the first scenario."""
        margins = self.margins_of(self.outputs(design[:, None])[:, :1])
        outputs = np.tile(np.arange(self._limits.output_count), 2)[self._limited]
        return int(outputs[np.argmin(margins[:, 0])])

    def objective_of(self, values: FloatArray) -> FloatArray:
        """Return the weighted objective for outputs given as ``(output, design)``.

        Every output is divided by its typical magnitude, so that the weights
        compare objectives in different units.
        """
        total = np.zeros(values.shape[1])
        for index, weight in self._objectives.items():
            total += weight * values[index] / self._objective_scales[index]
        return np.where(np.isfinite(total), total, 1e10)


def _spread_scales(limits: Limits, outputs: FloatArray) -> FloatArray:
    """Scale each limit by how much its output varies over the design space.

    The width of an interval is used where it is smaller. Compared with the size of
    the limit itself, the spread also suits outputs with a large constant part.
    """
    spread = np.zeros(limits.output_count)
    for row, output in enumerate(outputs):
        finite = output[np.isfinite(output)]
        if finite.size:
            low, high = np.percentile(finite, (5.0, 95.0))
            spread[row] = high - low
    spread = np.tile(spread, 2)
    widths = np.tile(limits.upper - limits.lower, 2)
    size = np.where(widths > 0.0, np.minimum(spread, widths), spread)
    return np.where(size > 0.0, size, limits.scales(outputs))


__all__ = ["Feasibility"]
