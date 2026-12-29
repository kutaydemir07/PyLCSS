# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Searches for good designs: one with room around it, and one with the best objective.

A box can only grow from a design with room on all sides. A design on a corner of the
good region shares its surroundings with bad designs in all but one of ``2 ** n``
directions, which stops the growth with many variables. The searches here therefore
maximize the smallest margin to all limits instead of only meeting them.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from ..numerics import minimize_lshade
from .contracts import FloatArray, ShouldStop
from .evaluation import EvaluationLimitReached
from .feasibility import Feasibility

# A design with this margin on every limit (relative to the width or spread) has
# enough room; searching deeper would only move it away from its surroundings.
MARGIN_GOAL = 0.25
# A limit missed by less than this (same unit) counts as met by a search result.
MET_LIMIT = 1e-6

_DIFFERENCE_STEP = 1e-6
_GLOBAL_EVALUATIONS_PER_VARIABLE = 2000
_FEWEST_GLOBAL_EVALUATIONS = 10_000


@dataclass(frozen=True)
class FoundDesign:
    """A normalized design and its smallest margin; negative if a limit is missed."""

    design: FloatArray
    margin: float

    @property
    def is_good(self) -> bool:
        return self.margin >= -MET_LIMIT


class _SearchEnded(Exception):
    """Leaves a running optimizer; the best design so far is kept."""


class _BestDesign:
    """Remember the design with the largest margin that a search has seen."""

    def __init__(self, start: FloatArray, goal: float, should_stop: ShouldStop) -> None:
        self.design = np.asarray(start, dtype=float).copy()
        self.margin = -np.inf
        self._goal = goal
        self._should_stop = should_stop

    def record(self, designs: FloatArray, margins: FloatArray) -> None:
        best = int(np.argmax(margins))
        if margins[best] > self.margin:
            self.design, self.margin = designs[:, best].copy(), float(margins[best])
        if self.margin >= self._goal or self._should_stop():
            raise _SearchEnded

    def found(self) -> FoundDesign:
        return FoundDesign(self.design, self.margin)


class _BatchDerivatives:
    """A vector function of one design, with its differences from one batch.

    A batch costs a vectorized model hardly more than a single design.
    """

    def __init__(
        self,
        function: Callable[[FloatArray], FloatArray],
        cell_widths: FloatArray,
        upper: FloatArray,
    ) -> None:
        self._function = function  # designs as columns -> values as columns
        # Variables with a step only change from one allowed value to the next.
        self._steps = np.where(cell_widths > 0.0, cell_widths, _DIFFERENCE_STEP)
        self._upper = upper
        self._key = b""
        self._values = np.zeros(0)

    def values(self, design: FloatArray) -> FloatArray:
        key = design.tobytes()
        if key != self._key:
            self._values = self._function(design[:, None])[:, 0]
            self._key = key
        return self._values

    def gradients(self, design: FloatArray) -> FloatArray:
        """Return one row per value and one column per variable."""
        values = self.values(design)
        forward = design + self._steps <= self._upper
        steps = np.where(forward, self._steps, -self._steps)
        shifted = self._function(design[:, None] + np.diag(steps))
        return (shifted - values[:, None]) / steps


def find_interior_design(
    feasibility: Feasibility,
    start: FloatArray,
    region: FloatArray,
    should_stop: ShouldStop,
) -> FoundDesign:
    """Climb from ``start`` to a design in ``region`` that is far from all limits.

    Maximizes ``t`` subject to ``margin_j(x) >= t`` for every limit ``j``.
    """
    lower, upper = region.T
    start = np.clip(start, lower, upper)
    best = _BestDesign(start, MARGIN_GOAL, should_stop)

    def recorded_margins(designs: FloatArray) -> FloatArray:
        margins = feasibility.margins(designs)
        best.record(designs, np.min(margins, axis=0, initial=np.inf))
        return margins

    margins = _BatchDerivatives(recorded_margins, feasibility.cell_widths, upper)
    goal_gradient = np.append(np.zeros(start.size), -1.0)

    def residual_gradients(variables: FloatArray) -> FloatArray:
        gradients = margins.gradients(variables[:-1])
        return np.column_stack((gradients, np.full(len(gradients), -1.0)))

    try:
        start_margin = np.min(margins.values(start), initial=np.inf)
        _minimize_slsqp(
            lambda variables: -variables[-1],
            np.append(start, start_margin),
            jac=lambda _variables: goal_gradient,
            bounds=[*zip(lower, upper), (None, MARGIN_GOAL)],
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda variables: (
                        margins.values(variables[:-1]) - variables[-1]
                    ),
                    "jac": residual_gradients,
                }
            ],
            options={"maxiter": 100, "ftol": 1e-6},
        )
    except (_SearchEnded, EvaluationLimitReached):
        pass
    return best.found()


def find_good_design(
    feasibility: Feasibility,
    start: FloatArray,
    region: FloatArray,
    rng: np.random.Generator,
    should_stop: ShouldStop,
) -> FoundDesign:
    """Search the whole region until one design meets all limits.

    For regions where climbing from single designs ends before the first good one.
    """
    lower, upper = region.T
    widths = upper - lower
    best = _BestDesign(np.clip(start, lower, upper), 0.0, should_stop)

    def evaluate(rows: FloatArray) -> tuple[FloatArray, FloatArray]:
        designs = lower[:, None] + widths[:, None] * rows.T
        margins = feasibility.margins(designs)
        smallest = np.min(margins, axis=0, initial=np.inf)
        best.record(designs, smallest)
        return -smallest, -np.sum(np.minimum(margins, 0.0), axis=0)

    evaluations = max(
        _FEWEST_GLOBAL_EVALUATIONS, _GLOBAL_EVALUATIONS_PER_VARIABLE * lower.size
    )
    try:
        minimize_lshade(
            evaluate,
            lower.size,
            evaluations,
            rng,
            start=np.divide(
                best.design - lower, widths, out=np.zeros(lower.size), where=widths > 0
            ),
        )
    except (_SearchEnded, EvaluationLimitReached):
        pass
    return best.found()


def find_optimal_design(
    feasibility: Feasibility,
    start: FloatArray,
    region: FloatArray,
    should_stop: ShouldStop,
) -> Optional[tuple[FloatArray, float]]:
    """Improve the objective from ``start``; return the best good design and its value.

    The result is at least as good as ``start`` and ``None`` only if neither the
    start nor any design of the search meets the limits.
    """
    lower, upper = region.T
    best: Optional[tuple[FloatArray, float]] = None

    def objective_and_margins(designs: FloatArray) -> FloatArray:
        nonlocal best
        if should_stop():
            raise _SearchEnded
        outputs = feasibility.outputs(designs)
        objectives = feasibility.objective_of(np.mean(outputs, axis=1))
        margins = feasibility.margins_of(outputs)
        good = np.min(margins, axis=0, initial=np.inf) >= -MET_LIMIT
        allowed = np.where(good, objectives, np.inf)
        smallest = int(np.argmin(allowed))
        if allowed[smallest] < (np.inf if best is None else best[1]):
            best = designs[:, smallest].copy(), float(allowed[smallest])
        return np.vstack((objectives, margins))

    values = _BatchDerivatives(objective_and_margins, feasibility.cell_widths, upper)
    try:
        _minimize_slsqp(
            lambda design: values.values(design)[0],
            np.clip(start, lower, upper),
            jac=lambda design: values.gradients(design)[0],
            bounds=list(zip(lower, upper)),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda design: values.values(design)[1:],
                    "jac": lambda design: values.gradients(design)[1:],
                }
            ],
            options={"maxiter": 200},
        )
    except (_SearchEnded, EvaluationLimitReached):
        pass
    return best


def _minimize_slsqp(
    objective: Callable[[FloatArray], float], start: FloatArray, **settings: Any
) -> OptimizeResult:
    with warnings.catch_warnings():
        # SciPy clips line-search steps to the bounds and warns about it.
        warnings.filterwarnings("ignore", "Values in x were outside", RuntimeWarning)
        return minimize(objective, start, method="SLSQP", **settings)


__all__ = [
    "MARGIN_GOAL",
    "MET_LIMIT",
    "FoundDesign",
    "find_good_design",
    "find_interior_design",
    "find_optimal_design",
]
