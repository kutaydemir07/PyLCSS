# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""Solver for a single solution box."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Optional

import numpy as np

from .box_optimization import OptimizedBox, optimize_box, scout_box
from .box_problem import BoxProblem
from .box_test import Requirement
from .contracts import (
    BoolArray,
    EvaluatableProblem,
    FloatArray,
    Report,
    SampleBatch,
    ShouldStop,
    SolveSummary,
)
from .design_search import (
    FoundDesign,
    find_good_design,
    find_interior_design,
    find_optimal_design,
)
from .design_space import DesignSpace
from .evaluation import EvaluationLimitReached
from .feasibility import Feasibility
from .limits import Limits
from .outcome import cancelled, describe_box, nothing_found
from .samples import empty_samples, merge_samples
from .start_boxes import boxes_between_samples, separated_designs, start_box

_SCREENING_BATCH = 1000
_SCREENING_DESIGNS = 5000  # at most, or this many per variable
_SCREENING_DESIGNS_PER_VARIABLE = 200
_ENOUGH_GOOD_DESIGNS = 100
_MAX_STARTS = 4
_EVALUATIONS_PER_START = 4000  # that a limited run must have left for each start
# Boxes between the screening designs are only used if they rest on some good ones
# and a small sample confirms that they are not mostly bad.
_MIN_GOOD_FOR_BOXES = 10
_START_CHECK_SAMPLES = 50
_MIN_START_SHARE = 0.25
_OPTIMUM_NEIGHBORHOOD = 0.1  # share of the design range


class SolutionSpaceSolver:
    """Compute a single axis-aligned solution-space box.

    ``held`` gives ranges that inputs keep, see :class:`DesignSpace`. With
    ``include_objectives`` the box lies at the best design. ``seed`` makes a run
    repeatable; ``None`` uses fresh random numbers, and ``summary.seed`` tells which seed
    was used. ``max_evaluations`` limits the number of evaluated designs.
    """

    def __init__(
        self,
        problem: EvaluatableProblem,
        lower: FloatArray,
        upper: FloatArray,
        required_lower: FloatArray,
        required_upper: FloatArray,
        *,
        held: Optional[FloatArray] = None,
        include_objectives: bool = False,
        requirement: Requirement = Requirement(),
        max_evaluations: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if max_evaluations is not None and max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive, or None for no limit")
        self.problem = problem
        self.space = DesignSpace.of_problem(problem, lower, upper, held=held)
        self.limits = Limits(required_lower, required_upper)
        self.requirement = requirement
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.objectives = _objectives_of(problem) if include_objectives else {}
        self.summary: Optional[SolveSummary] = None
        self.optimum: Optional[FloatArray] = None  # model inputs of the best design

    def solve(
        self,
        report: Report = lambda _text: None,
        should_stop: ShouldStop = lambda: False,
    ) -> tuple[FloatArray, SampleBatch]:
        """Return the range of every input and all samples; ``summary`` explains them.

        The ranges are zero if no box was found. The samples end with those of the
        final test.
        """
        run = _SolveRun(self, report, should_stop)
        bounds, samples, self.summary = run.execute()
        self.optimum = run.optimum
        return bounds, samples

    def grow_around(
        self, core: FloatArray, should_stop: ShouldStop = lambda: False
    ) -> FloatArray:
        """Return the largest verified box that contains the good box ``core``.

        This is ``core`` itself if no larger box can be verified.
        """
        run = _SolveRun(self, lambda _text: None, should_stop)
        box = self.space.box(core)
        result = run.optimize(box, core=box)
        return self.space.bounds(result.box if result.is_verified else box)


class _SolveRun:
    """One run of :class:`SolutionSpaceSolver` with its own random numbers."""

    def __init__(
        self, solver: SolutionSpaceSolver, report: Report, should_stop: ShouldStop
    ) -> None:
        self.report = report
        self.should_stop = should_stop
        self.seed = fresh_seed() if solver.seed is None else int(solver.seed)
        self.rng = np.random.default_rng(self.seed)
        self.space = solver.space
        self.problem = BoxProblem(
            solver.problem, solver.space, solver.limits, solver.max_evaluations
        )
        self.model = solver.problem
        self.requirement = solver.requirement
        self.objectives = solver.objectives
        self.max_evaluations = solver.max_evaluations
        self.closest: Optional[FoundDesign] = None  # best design of all searches
        self.optimum: Optional[FloatArray] = None

    def execute(self) -> tuple[FloatArray, SampleBatch, SolveSummary]:
        no_box = np.zeros((self.space.lower.size, 2))
        designs, screening = self._screen()
        if self.should_stop():
            return no_box, screening, cancelled(self.seed, self._evaluations)
        feasibility = Feasibility(
            self.problem, self.rng, screening["qoi_values"], self.objectives
        )
        starts, limit_reached = self._find_starts(feasibility, designs, screening)
        result = self._optimize_largest(starts)
        if self.should_stop():
            return no_box, screening, cancelled(self.seed, self._evaluations)
        if result is None:
            summary = nothing_found(
                self.model,
                screening["qoi_values"],
                None if limit_reached else self._missed_output(feasibility),
                self.max_evaluations if limit_reached else None,
                evaluations=self._evaluations,
                seed=self.seed,
            )
            return no_box, screening, summary
        summary = describe_box(
            self.model,
            self.space,
            result,
            self.requirement,
            self.max_evaluations,
            evaluations=self._evaluations,
            seed=self.seed,
        )
        if result.test is not None:
            screening = merge_samples([screening, result.test.samples])
        return self.space.bounds(result.box), screening, summary

    @property
    def _evaluations(self) -> int:
        return self.problem.counter.evaluations

    # ---- Starting designs ----------------------------------------------------

    def _screen(self) -> tuple[FloatArray, SampleBatch]:
        """Sample the design space until enough good designs are known."""
        limit = max(
            _SCREENING_DESIGNS, _SCREENING_DESIGNS_PER_VARIABLE * self.space.dimension
        )
        if self.max_evaluations is not None:
            limit = min(limit, max(1, self.max_evaluations // 4))
        whole = np.tile([0.0, 1.0], (self.space.dimension, 1))
        designs: list[FloatArray] = []
        batches: list[SampleBatch] = []
        evaluated = good = 0
        self.report("Testing designs from the whole design space")
        while evaluated < limit and good < _ENOUGH_GOOD_DESIGNS:
            if self.should_stop():
                break
            count = min(_SCREENING_BATCH, limit - evaluated)
            new, batch = self.problem.sample(whole, count, self.rng)
            designs.append(new)
            batches.append(batch)
            evaluated += count
            good += int(np.count_nonzero(batch["is_good"]))
        if not batches:
            samples = empty_samples(
                self.space.lower.size, self.problem.limits.output_count
            )
            return np.zeros((self.space.dimension, 0)), samples
        return np.hstack(designs), merge_samples(batches)

    def _find_starts(
        self, feasibility: Feasibility, designs: FloatArray, screening: SampleBatch
    ) -> tuple[list[FloatArray], bool]:
        """Return starting boxes, and whether the evaluation limit ended the search."""
        starts: list[FloatArray] = []
        search = self._starting_boxes(feasibility, designs, screening)
        if self.objectives:
            search = self._starts_at_the_optimum(feasibility, designs, screening)
        try:
            # The search must leave enough for growing and testing.
            with self.problem.counter.reserve((self.max_evaluations or 0) // 2):
                for start in search:
                    starts.append(start)
        except EvaluationLimitReached:
            return starts, True
        return starts, False

    def _starting_boxes(
        self, feasibility: Feasibility, designs: FloatArray, screening: SampleBatch
    ) -> Iterator[FloatArray]:
        """Yield boxes from which the growth can start, the most promising first."""
        good = screening["is_good"]
        # Samples do not show whether a design survives every value of a held range.
        certain = feasibility.scenario_count == 1
        if certain and np.count_nonzero(good) >= _MIN_GOOD_FOR_BOXES:
            confirmed = False
            for box in boxes_between_samples(designs, good, _MAX_STARTS, self.rng):
                _, is_good = self._sample(box, _START_CHECK_SAMPLES)
                if np.mean(is_good) >= _MIN_START_SHARE:
                    confirmed = True
                    yield box
            if confirmed:
                return
        found = self._interior_designs(feasibility, designs, screening)
        if found:
            columns = np.column_stack([item.design for item in found])
            margins = np.array([item.margin for item in found])
            for design in separated_designs(columns, margins, _MAX_STARTS):
                yield start_box(feasibility, self._sample, design)

    def _starts_at_the_optimum(
        self, feasibility: Feasibility, designs: FloatArray, screening: SampleBatch
    ) -> Iterator[FloatArray]:
        """Yield a starting box close to the best design, which lies on its limits."""
        design = self._optimal_design(feasibility, designs, screening)
        if design is None:
            return
        held = self.space.held_scenarios(self.rng)[:, :1]
        self.optimum = self.space.values(design[:, None], held)[:, 0]
        nearby = np.column_stack(
            (
                np.maximum(0.0, design - _OPTIMUM_NEIGHBORHOOD),
                np.minimum(1.0, design + _OPTIMUM_NEIGHBORHOOD),
            )
        )
        found = find_interior_design(feasibility, design, nearby, self.should_stop)
        yield start_box(feasibility, self._sample, found.design)

    def _optimal_design(
        self, feasibility: Feasibility, designs: FloatArray, screening: SampleBatch
    ) -> Optional[FloatArray]:
        good = screening["is_good"]
        if good.any():
            values = feasibility.objective_of(screening["qoi_values"][:, good])
            starts = separated_designs(designs[:, good], -values, _MAX_STARTS)
        else:
            found = self._interior_designs(feasibility, designs, screening)
            starts = [item.design for item in found]
        self.report("Searching for the best design")
        optima = [
            find_optimal_design(feasibility, start, self._whole(), self.should_stop)
            for start in starts
        ]
        found_optima = [optimum for optimum in optima if optimum is not None]
        if not found_optima:
            return None
        return min(found_optima, key=lambda optimum: optimum[1])[0]

    def _interior_designs(
        self, feasibility: Feasibility, designs: FloatArray, screening: SampleBatch
    ) -> list[FoundDesign]:
        """Climb from the best screening designs, then search the whole space."""
        self.report("Searching for a good design")
        margins = feasibility.worst_margin_of_samples(screening["qoi_values"])
        found = []
        for start in separated_designs(designs, margins, _MAX_STARTS):
            if self.should_stop():
                return []
            found.append(self._climb(feasibility, start))
        good = [item for item in found if item.is_good]
        if good or self.closest is None:
            return good
        self.report("Searching the whole design space for a good design")
        design = find_good_design(
            feasibility, self.closest.design, self._whole(), self.rng, self.should_stop
        )
        self._note(design)
        return [self._climb(feasibility, design.design)] if design.is_good else []

    def _climb(self, feasibility: Feasibility, start: FloatArray) -> FoundDesign:
        found = find_interior_design(feasibility, start, self._whole(), self.should_stop)
        self._note(found)
        return found

    def _note(self, found: FoundDesign) -> None:
        if self.closest is None or found.margin > self.closest.margin:
            self.closest = found

    def _missed_output(self, feasibility: Feasibility) -> int:
        assert self.closest is not None  # the search ended without a good design
        return feasibility.missed_output(self.closest.design)

    def _whole(self) -> FloatArray:
        return np.tile([0.0, 1.0], (self.space.dimension, 1))

    # ---- Boxes ---------------------------------------------------------------

    def _optimize_largest(self, starts: list[FloatArray]) -> Optional[OptimizedBox]:
        """Grow every start for a few steps and finish the most promising box.

        The others are only finished if that box cannot be verified.
        """
        available = self.problem.counter.available
        count = int(min(available / _EVALUATIONS_PER_START, _MAX_STARTS))
        starts = starts[: max(1, count)]
        if len(starts) > 1:
            starts = [
                scout_box(self.problem, start, self.rng, self.should_stop)
                for start in starts
            ]
            starts.sort(key=_volume, reverse=True)
        first: Optional[OptimizedBox] = None
        for start in starts:
            result = self.optimize(start)
            if result.is_verified:
                return result
            first = first or result
            if self.should_stop() or result.limit_reached:
                break
        return first

    def optimize(
        self, start: FloatArray, core: Optional[FloatArray] = None
    ) -> OptimizedBox:
        return optimize_box(
            self.problem,
            start,
            self.rng,
            self.requirement,
            core=core,
            should_stop=self.should_stop,
            report=self.report,
        )

    def _sample(self, box: FloatArray, count: int) -> tuple[FloatArray, BoolArray]:
        designs, batch = self.problem.sample(box, count, self.rng)
        return designs, batch["is_good"]


def fresh_seed() -> int:
    """Return an unpredictable seed that is short enough to type again."""
    return int(np.random.SeedSequence().generate_state(1)[0] >> 1)


def _volume(box: FloatArray) -> float:
    return float(np.prod(box[:, 1] - box[:, 0]))


def _objectives_of(problem: EvaluatableProblem) -> dict[int, float]:
    """Return the weight per output index, negative for maximization."""
    objectives = {}
    for index, output in enumerate(getattr(problem, "quantities_of_interest", ())):
        if output.get("minimize") or output.get("maximize"):
            sign = -1.0 if output.get("maximize") else 1.0
            objectives[index] = sign * float(output.get("weight", 1.0))
    return objectives


__all__ = ["SolutionSpaceSolver", "fresh_seed"]
