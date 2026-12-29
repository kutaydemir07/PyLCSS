# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Eichstetter, Steffen Müller, Markus Zimmermann
# Product Family Design With Solution Spaces
# https://doi.org/10.1115/1.4031637

"""Solution spaces of a product family and the ranges that all variants share.

Variants can share a component when its value lies in the solution space of each of
them. Boxes that are maximized separately can miss each other although common designs
exist. The common ranges are therefore the largest box that meets the limits of all
variants at once, and the box of each variant grows from there.

Without such a box some variables need another range for each variant. The variants are
then solved separately, and as many variables as possible get common ranges.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np

from pylcss.mdao.steps import covered_share

from .box_problem import BoxProblem
from .box_test import Requirement
from .common_ranges import link_boxes, shared_variables
from .contracts import EvaluatableProblem, FloatArray, Report, ShouldStop
from .evaluation import CountedProblem
from .limits import Limits
from .single_box import SolutionSpaceSolver


@dataclass(frozen=True)
class FamilyResult:
    """One box per variant, and the range of each variable that all variants share."""

    variants: dict[str, FloatArray]
    common: FloatArray  # one row (lower, upper) per variable, NaN where there is none
    verified: bool = True  # the common ranges were tested together
    evaluations: int = 0
    elapsed: float = 0.0  # seconds
    steps: Optional[FloatArray] = None  # per variable, 0 without one

    @property
    def shared(self) -> int:
        """Number of variables with a common range."""
        return int(np.count_nonzero(self.common[:, 1] >= self.common[:, 0]))

    @property
    def commonality(self) -> FloatArray:
        """Width of the common range divided by the width that all variants span.

        1 means that the variants have the same range, 0 that they share none. With a step
        the allowed values are counted instead.
        """
        boxes = np.asarray(list(self.variants.values()))
        spanned = np.column_stack((np.min(boxes[:, :, 0], axis=0), np.max(boxes[:, :, 1], axis=0)))
        steps = np.zeros(len(spanned)) if self.steps is None else self.steps
        return covered_share(self.common, spanned, steps)


class ProductFamilySolver:
    """Compute one box per variant with common ranges."""

    def __init__(
        self,
        problem: EvaluatableProblem,
        lower: FloatArray,
        upper: FloatArray,
        variants: Mapping[str, Limits],
        *,
        held: Optional[FloatArray] = None,
        requirement: Requirement = Requirement(),
        seed: Optional[int] = None,
    ) -> None:
        if not variants:
            raise ValueError("A product family needs at least one variant.")
        *seeds, last = np.random.SeedSequence(seed).generate_state(len(variants) + 2)
        self._rng = np.random.default_rng(last)
        self._counter = CountedProblem(problem)  # one count for all variants

        def solver(limits: Limits, solver_seed: int) -> SolutionSpaceSolver:
            return SolutionSpaceSolver(
                self._counter,
                lower,
                upper,
                limits.lower,
                limits.upper,
                held=held,
                requirement=requirement,
                seed=int(solver_seed),
            )

        # One variant after the other: CAD and solver models are not thread-safe.
        self._solvers = {
            name: solver(limits, solver_seed)
            for (name, limits), solver_seed in zip(variants.items(), seeds[1:])
        }
        strictest = _strictest(list(variants.values()))
        self._common = None if strictest is None else solver(strictest, seeds[0])

    def solve(
        self,
        report: Report = lambda _text: None,
        should_stop: ShouldStop = lambda: False,
    ) -> Optional[FamilyResult]:
        """Return the result, or ``None`` when stopped."""
        started, before = time.perf_counter(), self._counter.evaluations
        common = None
        if self._common is not None:
            report("Searching for designs that meet the requirements of all variants")
            common = _verified_box(self._common, should_stop)
        if should_stop():
            return None
        if common is not None:
            cores, verified = dict.fromkeys(self._solvers, common), True
        else:
            boxes = self._separate_boxes(report, should_stop)
            if should_stop():
                return None
            cores, common, verified = self._link(boxes, report, should_stop)
        variants = self._grow_around(cores, report, should_stop)
        if should_stop():
            return None
        steps = next(iter(self._solvers.values())).space.steps
        return FamilyResult(
            variants, common, verified, self._counter.evaluations - before, time.perf_counter() - started, steps
        )

    def _separate_boxes(self, report: Report, should_stop: ShouldStop) -> dict[str, FloatArray]:
        boxes = {}
        for name, solver in self._solvers.items():
            report(f"Computing the box of variant {name}")
            box = _verified_box(solver, should_stop)
            if should_stop():
                break
            if box is None:
                assert solver.summary is not None
                raise RuntimeError(
                    f"No solution space was found for variant {name}. {solver.summary.message}"
                )
            boxes[name] = box
        return boxes

    def _link(
        self, boxes: Mapping[str, FloatArray], report: Report, should_stop: ShouldStop
    ) -> tuple[dict[str, FloatArray], FloatArray, bool]:
        """Return the boxes with equal ranges where they overlap, and these ranges."""
        solvers = list(self._solvers.values())
        space, requirement = solvers[0].space, solvers[0].requirement
        report("Widening the common ranges of the variants")
        normalized = [space.box(box) for box in boxes.values()]
        linked = link_boxes(
            [BoxProblem(solver.problem, space, solver.limits) for solver in solvers],
            normalized,
            self._rng,
            requirement,
            move_boxes=True,
            should_stop=should_stop,
            report=report,
        )
        shared = space.free.copy()
        shared[space.free] = shared_variables(normalized) if linked is None else linked.common
        shared[~space.free] = True  # the same in every variant
        if linked is not None:
            bounds = [space.bounds(box) for box in linked.boxes]
            boxes = dict(zip(boxes, bounds))
        stacked = np.asarray(list(boxes.values()))
        common = np.column_stack(
            (np.max(stacked[:, :, 0], axis=0), np.min(stacked[:, :, 1], axis=0))
        )
        common[~shared] = np.nan
        return dict(boxes), common, linked is not None or not shared[space.free].any()

    def _grow_around(
        self, cores: Mapping[str, FloatArray], report: Report, should_stop: ShouldStop
    ) -> dict[str, FloatArray]:
        boxes = {}
        for name, core in cores.items():
            solver = self._solvers[name]
            report(f"Growing the box of variant {name}")
            # Around the largest box for the same limits there is nothing to gain.
            done = self._common is not None and solver.limits.are_same_as(self._common.limits)
            boxes[name] = core if done else solver.grow_around(core, should_stop)
        return boxes


def _verified_box(
    solver: SolutionSpaceSolver, should_stop: ShouldStop
) -> Optional[FloatArray]:
    bounds, _samples = solver.solve(should_stop=should_stop)
    assert solver.summary is not None
    return bounds if solver.summary.status == "verified" else None


def _strictest(variants: Sequence[Limits]) -> Optional[Limits]:
    """Return the limits that meet those of all variants, if they do not conflict."""
    lower = np.max([limits.lower for limits in variants], axis=0)
    upper = np.min([limits.upper for limits in variants], axis=0)
    return Limits(lower, upper) if np.all(lower <= upper) else None


__all__ = ["FamilyResult", "ProductFamilySolver"]
