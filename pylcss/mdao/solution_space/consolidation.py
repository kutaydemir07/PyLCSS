# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""Phase II: the largest box that holds the required share of good designs.

The consolidation of the publication cuts off every bad design of a small sample, until a
sample has none left. The cuts follow the scatter of that sample and add up: with 20
variables the intervals ended 18% shorter than possible. Here the sides move by small
steps until all of them cost the same share of good designs (see :mod:`.box_sides`). The
estimates use all designs tested so far, also those of Phase I.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .box_problem import BoxProblem
from .box_sides import BoxSides
from .box_test import FinalTest, Requirement, first_test_size
from .confidence import (
    allowed_bad_share,
    attempt_level,
    good_fraction_lower_bound,
    smallest_test,
)
from .contracts import FloatArray, Report, ShouldStop
from .evaluation import EvaluationLimitReached
from .growth import has_settled
from .sample_pool import SamplePool
from .steps_in_boxes import add_values

_MAX_FINAL_TESTS = 6
_FINAL_TEST_CHANCE = 0.9  # wanted probability that a box passes its first final test

# The sides are balanced where bad designs are frequent enough to compare them.
_BALANCING_BAD_SHARE = 0.08
_BALANCING_DESIGNS = 30  # per variable and round, within these limits
_BALANCING_DESIGNS_LIMITS = (100, 300)
_BALANCING_SPREAD = 0.4  # width of the tested surroundings, divided by the dimension
_MAX_BALANCING_ROUNDS = 40
_WINDOW = 5  # rounds that are averaged

_MAX_TIGHTENING_ROUNDS = 40
_TIGHTENING_DESIGNS = 300
_CHECKING_DESIGNS = 1000  # before the final test
_TIGHTENING_SPREAD = 0.2
_PATIENCE = 6  # rounds of shrinking after which the bad share must have dropped

_MAX_STRIDE = 0.15  # movement of a side in one round, relative to the interval width


class Consolidation:
    """Shape, tighten and test one normalized box."""

    def __init__(
        self,
        problem: BoxProblem,
        box: FloatArray,
        pool: SamplePool,
        rng: np.random.Generator,
        requirement: Requirement,
        *,
        core: Optional[FloatArray],
        should_stop: ShouldStop,
        report: Report,
    ) -> None:
        self.box = box
        self.test: Optional[FinalTest] = None
        self.cut_short = False  # by the evaluation limit
        self._stuck = False  # a smaller box does not hold a larger share
        self._problem = problem
        self._pool = pool
        self._rng = rng
        self._required = requirement
        self._core = core
        self._should_stop = should_stop
        self._report = report
        self._stride = min(1.0 / len(box), _MAX_STRIDE)

    def run(self) -> None:
        """Set ``box`` and ``test``, the last test with designs that did not shape it."""
        required, counter = self._required, self._problem.counter
        test_designs = first_test_size(required, counter.available)
        tightening = _CHECKING_DESIGNS + 4 * _TIGHTENING_DESIGNS
        tightening = int(min(tightening, 0.3 * counter.available))
        self._report("Adjusting the sides of the box")
        with counter.reserve(test_designs + tightening):
            costs = self._balance_sides()
        caution = 1.0
        for attempt in range(1, _MAX_FINAL_TESTS + 1):
            level = attempt_level(required.confidence, attempt)
            count = max(test_designs, smallest_test(required.good_share, level))
            bad_share = caution * allowed_bad_share(
                count, required.good_share, level, _FINAL_TEST_CHANCE
            )
            # Under an evaluation limit, a failed test must not have been the last one.
            with counter.reserve(count if attempt > 1 else 2 * count):
                costs = self._tighten(costs, bad_share)
            if self._problem.cell_widths.any():
                self._use_steps(bad_share)
            if self._should_stop():
                break
            self._report(f"Testing the box with {count} new designs")
            try:
                self.test = self._final_test(count, level)
            except EvaluationLimitReached:
                self.cut_short = True
                break
            if self.test.passed or not self.test.good or self._stuck:
                break
            found = 1.0 - self.test.good / self.test.count
            caution *= float(np.clip(bad_share / found, 0.25, 0.8))

    # ---- Steps ---------------------------------------------------------------

    def _balance_sides(self) -> FloatArray:
        """Move the sides until the volume no longer grows; return their costs."""
        dimension = len(self.box)
        count = int(np.clip(_BALANCING_DESIGNS * dimension, *_BALANCING_DESIGNS_LIMITS))
        history: list[FloatArray] = []
        settled_at = 0
        for number in range(1, _MAX_BALANCING_ROUNDS + 1):
            if self._should_stop() or self.cut_short:
                break
            sides = self._sides_after(count, _BALANCING_SPREAD)
            costs = sides.costs(self.box)
            # Decreasing steps average out the scatter of the estimates (H. Robbins,
            # S. Monro, "A Stochastic Approximation Method", 1951).
            step = 1.0 / (1.0 + (number - settled_at) / 2) if settled_at else 1.0
            moved = sides.balance(self.box, costs, step * self._stride)
            fitted = sides.fit(moved, sides.costs(moved), _BALANCING_BAD_SHARE)
            if fitted is None:
                self.box = sides.shrink(moved, costs, self._stride)
                history.clear()
                continue
            self.box = fitted
            history.append(fitted)
            if settled_at:
                if number >= settled_at + _WINDOW:
                    break
            elif has_settled([_log_volume(box) for box in history], _WINDOW, 0.01):
                settled_at = number
        if history:
            self.box = np.mean(history[-_WINDOW:], axis=0)
        return self._sides(_TIGHTENING_SPREAD).costs(self.box)

    def _tighten(self, costs: FloatArray, bad_share: float) -> FloatArray:
        """Lower the share of bad designs step by step to ``bad_share``."""
        current = max(_BALANCING_BAD_SHARE, bad_share)
        checked = False
        visited: list[tuple[FloatArray, float]] = []
        failures = 0
        for _ in range(_MAX_TIGHTENING_ROUNDS):
            if self._should_stop():
                break
            wanted = max(bad_share, 0.5 * current)
            sides = self._sides(_TIGHTENING_SPREAD)
            visited.append((self.box, sides.bad_share(self.box)))
            fitted = sides.fit(self.box, costs, wanted)
            if fitted is not None and _log_volume(self.box) - _log_volume(fitted) < 1.2:
                self.box, current = fitted, wanted
                failures = 0
                if checked:
                    return costs
                checked = current == bad_share
            else:
                failures += 1
                if failures > _PATIENCE and visited[-1][1] > 0.8 * visited[-failures][1]:
                    self.box = _largest_as_good(visited)
                    self._stuck = True
                    return costs
                self.box = sides.shrink(self.box, costs, self._stride)
                checked = False
            count = _CHECKING_DESIGNS if checked else _TIGHTENING_DESIGNS
            sides = self._sides_after(count, _TIGHTENING_SPREAD)
            costs = 0.5 * _relative(costs) + 0.5 * _relative(sides.costs(self.box))
        return costs

    def _use_steps(self, bad_share: float) -> None:
        """Let the box start and end on allowed values, with as many of them as possible."""

        def share_of_bad(part: FloatArray, count: int) -> float:
            designs, samples = self._problem.sample(part, count, self._rng)
            self._pool.add(part, designs, samples["is_bad"])
            return float(np.mean(samples["is_bad"]))

        self.box = self._problem.on_steps(self.box)
        try:
            current = share_of_bad(self.box, _CHECKING_DESIGNS)
            self.box = add_values(
                self.box, self._problem.cell_widths, current, bad_share, share_of_bad
            )
        except EvaluationLimitReached:
            self.cut_short = True

    def _final_test(self, count: int, level: float) -> FinalTest:
        """Every attempt could let a box pass by luck, so each is stricter."""
        designs, samples = self._problem.sample(self.box, count, self._rng)
        self._pool.add(self.box, designs, samples["is_bad"])
        good = int(np.count_nonzero(samples["is_good"]))
        lower_bound = good_fraction_lower_bound(good, count, level)
        return FinalTest(samples, lower_bound, lower_bound >= self._required.good_share)

    # ---- Estimates -----------------------------------------------------------

    def _sides_after(self, count: int, spread: float) -> BoxSides:
        """Test new designs in and closely around the box, then estimate again."""
        region = self._surroundings(spread)
        try:
            designs, samples = self._problem.sample(region, count, self._rng)
        except EvaluationLimitReached:
            self.cut_short = True  # go on with the designs tested so far
        else:
            self._pool.add(region, designs, samples["is_bad"])
        return self._sides(spread)

    def _sides(self, spread: float) -> BoxSides:
        return BoxSides(self._pool, self._surroundings(spread), self._core)

    def _surroundings(self, spread: float) -> FloatArray:
        """Widen the box; its volume grows by the same factor in any dimension."""
        margin = spread / len(self.box) * (self.box[:, 1] - self.box[:, 0])
        return np.column_stack(
            (
                np.maximum(0.0, self.box[:, 0] - margin),
                np.minimum(1.0, self.box[:, 1] + margin),
            )
        )


def _largest_as_good(visited: list[tuple[FloatArray, float]]) -> FloatArray:
    """Return the largest box whose bad share is not clearly above the last one."""
    allowed = 1.25 * visited[-1][1]
    return max((box for box, share in visited if share <= allowed), key=_log_volume)


def _log_volume(box: FloatArray) -> float:
    return float(np.sum(np.log(box[:, 1] - box[:, 0])))


def _relative(costs: FloatArray) -> FloatArray:
    largest = np.max(costs)
    return costs / largest if largest > 0.0 else costs


__all__ = ["Consolidation"]
