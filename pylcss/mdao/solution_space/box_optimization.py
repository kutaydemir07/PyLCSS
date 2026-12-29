# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""The largest box around a starting box: growth, consolidation and a final test."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .box_problem import BoxProblem
from .box_test import FinalTest, Requirement, first_test_size
from .consolidation import Consolidation
from .contracts import BoolArray, FloatArray, Report, ShouldStop
from .evaluation import EvaluationLimitReached
from .growth import GROWTH_DESIGNS, Trimmer, grow_box
from .sample_pool import SamplePool
from .steps_in_boxes import PartOfProblem
from .trimming import trim_box

# A variable with less than this share of its design range has practically no width.
MINIMUM_WIDTH = 1e-7

_SCOUTING_ROUNDS = 8
_GROWTH_RESERVE = 0.3  # share of a limited budget that growth leaves for the rest


@dataclass(frozen=True)
class OptimizedBox:
    """A normalized box and the final test that it went through, if any."""

    box: FloatArray
    test: Optional[FinalTest] = None
    limit_reached: bool = False

    @property
    def has_width(self) -> bool:
        return bool(np.all(variables_with_width(self.box)))

    @property
    def is_verified(self) -> bool:
        return self.has_width and self.test is not None and self.test.passed


def optimize_box(
    problem: BoxProblem,
    start: FloatArray,
    rng: np.random.Generator,
    requirement: Requirement,
    *,
    core: Optional[FloatArray] = None,
    should_stop: ShouldStop,
    report: Report,
) -> OptimizedBox:
    """Return the largest box around ``start`` with the required share of good designs.

    The result contains the box ``core`` if one is given; it must hold enough good
    designs itself.
    """
    result = _optimize(
        problem, start, rng, requirement, core=core, should_stop=should_stop, report=report
    )
    stepped = problem.cell_widths > 0.0
    if not result.is_verified or not stepped.any() or stepped.all():
        return result
    # The ranges with steps are settled now, so the other ones can fill the space left.
    rest = PartOfProblem(problem, result.box, stepped)
    again = _optimize(
        rest,
        result.box[~stepped],
        rng,
        requirement,
        core=None if core is None else core[~stepped],
        should_stop=should_stop,
        report=report,
    )
    if again.is_verified and _volume(again.box) > _volume(result.box[~stepped]):
        return replace(again, box=rest.whole(again.box))
    return result


def _optimize(
    problem: BoxProblem,
    start: FloatArray,
    rng: np.random.Generator,
    requirement: Requirement,
    *,
    core: Optional[FloatArray] = None,
    should_stop: ShouldStop,
    report: Report,
) -> OptimizedBox:
    if not np.all(variables_with_width(start)):
        return OptimizedBox(start)
    pool = SamplePool(problem.dimension)
    counter = problem.counter

    def sample(box: FloatArray, count: int) -> tuple[FloatArray, BoolArray]:
        designs, samples = problem.sample(box, count, rng)
        pool.add(box, designs, samples["is_bad"])
        return designs, samples["is_good"]

    trim: Trimmer = trim_box
    if core is not None:
        trim = _trimmer_around(core, problem, rng)
    reserve = first_test_size(requirement, counter.available)
    reserve += int(min(5 * GROWTH_DESIGNS, _GROWTH_RESERVE * counter.available))
    box, limit_reached = start, False
    report("Growing the box")
    try:
        with counter.reserve(reserve):
            box = grow_box(start, sample, trim, should_stop, report)
    except EvaluationLimitReached:
        limit_reached = True
    if should_stop() or not np.all(variables_with_width(box)):
        return OptimizedBox(box, None, limit_reached)
    consolidation = Consolidation(
        problem,
        box,
        pool,
        rng,
        requirement,
        core=core,
        should_stop=should_stop,
        report=report,
    )
    consolidation.run()
    return OptimizedBox(
        consolidation.box,
        consolidation.test,
        limit_reached or consolidation.cut_short,
    )


def scout_box(
    problem: BoxProblem,
    start: FloatArray,
    rng: np.random.Generator,
    should_stop: ShouldStop,
) -> FloatArray:
    """Grow a box for a few rounds, to compare it with other starts."""

    def sample(box: FloatArray, count: int) -> tuple[FloatArray, BoolArray]:
        designs, samples = problem.sample(box, count, rng)
        return designs, samples["is_good"]

    return grow_box(
        start,
        sample,
        trim_box,
        should_stop,
        lambda _text: None,
        designs_per_round=GROWTH_DESIGNS // 2,
        max_rounds=_SCOUTING_ROUNDS,
    )


def variables_with_width(box: FloatArray) -> BoolArray:
    return box[:, 1] - box[:, 0] >= MINIMUM_WIDTH


def _volume(box: FloatArray) -> float:
    return float(np.prod(box[:, 1] - box[:, 0]))


def _trimmer_around(
    core: FloatArray, problem: BoxProblem, rng: np.random.Generator
) -> Callable[[FloatArray, FloatArray, BoolArray], FloatArray]:
    """Return a trimmer that only cuts designs which are bad because of the growth.

    A core may contain a small share of bad designs, which continue outside of it.
    Cutting them off would undo the growth of the other variables, so a bad design only
    counts if moving the variables outside of the core to its center makes it good.
    """
    center = np.mean(core, axis=1, keepdims=True)

    def trim(box: FloatArray, designs: FloatArray, good: BoolArray) -> FloatArray:
        relevant = good.copy()
        if not good.all():
            bad = designs[:, ~good]
            inside = (bad >= core[:, :1]) & (bad <= core[:, 1:])
            moved = problem.evaluate(np.where(inside, bad, center), rng)
            relevant[~good] = moved["is_good"]
        return trim_box(box, designs[:, relevant], good[relevant], core)

    return trim


__all__ = ["MINIMUM_WIDTH", "OptimizedBox", "optimize_box", "scout_box", "variables_with_width"]
