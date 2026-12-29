# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# WCCM-ECCOMAS 2026 - Computing Multi-Modal Solution Spaces for Non-Convex Feasible Regions in Robust Design
# Authors: Kutay Demir, Detlef Gerhard, Ruhr-Universität Bochum

"""Solver for several separate solution boxes."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from ..box_optimization import OptimizedBox, optimize_box, scout_box
from ..box_problem import BoxProblem
from ..box_test import FinalTest, Requirement
from ..common_ranges import link_boxes, shared_variables
from ..contracts import (
    BoolArray,
    EvaluatableProblem,
    FloatArray,
    Report,
    ShouldStop,
    SolveSummary,
)
from ..design_search import find_interior_design
from ..design_space import DesignSpace
from ..feasibility import Feasibility
from ..limits import Limits
from ..outcome import cancelled
from ..single_box import fresh_seed
from ..start_boxes import start_box
from .discovery import find_good_designs, modes, neighborhood
from .overlaps import largest_of_each_group, most_alike, union_volume
from .regions import connected_regions
from .results import CommonRanges, MultipleBoxResult, RegionBox

# How far, relative to the design range, a mode may be entered from the design that
# the search found on its edge. Small enough not to end up in another mode.
_MODE_NEIGHBORHOOD = 0.1

_NOT_LINKED = (
    "The common ranges of the boxes could not be widened together. The boxes are shown as they "
    "were computed one by one."
)

TestedBox = tuple[FloatArray, FinalTest]  # normalized


class MultipleBoxSolver:
    """Compute separate boxes, whose number is not known before.

    The five stages of the paper: (1) deflated searches from Latin-hypercube starts,
    (2) HDBSCAN clustering, with single finds as modes of their own, (3) one box per
    mode, (4) the largest box of each connected overlap group, and (5) the extended
    problem, which separates common from separating variables.

    Boxes that do not overlap can still lie in one connected region of good designs.
    They are kept, but ``region`` shows that they belong together.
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
        requirement: Requirement = Requirement(),
        seed: Optional[int] = None,
    ) -> None:
        self.problem = problem
        self.space = DesignSpace.of_problem(problem, lower, upper, held=held)
        self.limits = Limits(required_lower, required_upper)
        self.requirement = requirement
        self.seed = seed

    def solve(
        self,
        report: Report = lambda _text: None,
        should_stop: ShouldStop = lambda: False,
    ) -> MultipleBoxResult:
        return _MultipleBoxRun(self, report, should_stop).execute()


class _MultipleBoxRun:
    """One run of :class:`MultipleBoxSolver` with its own random numbers."""

    def __init__(
        self, solver: MultipleBoxSolver, report: Report, should_stop: ShouldStop
    ) -> None:
        self.report = report
        self.should_stop = should_stop
        self.seed = fresh_seed() if solver.seed is None else int(solver.seed)
        self.rng = np.random.default_rng(self.seed)
        self.space = solver.space
        self.requirement = solver.requirement
        self.problem = BoxProblem(solver.problem, solver.space, solver.limits)

    def execute(self) -> MultipleBoxResult:
        started = time.perf_counter()
        feasibility, finds = find_good_designs(
            self.problem, self.rng, self.should_stop, self.report
        )
        boxes, regions = self._separate_boxes(feasibility, finds)
        normalized = [box for box, _test in boxes]
        found = [
            self._region_box(index, box, test, region)
            for index, ((box, test), region) in enumerate(zip(boxes, regions))
        ]
        region_count = len(set(regions))
        common = None
        if len(found) > 1 and not self.should_stop():
            common = self._common_ranges(found, normalized)
        return MultipleBoxResult(
            boxes=found,
            common_ranges=common,
            region_count=region_count,
            total_volume=union_volume(normalized),
            elapsed=time.perf_counter() - started,
            summary=self._summarize(found, common, region_count, bool(finds.size)),
        )

    # ---- Stages 1 to 4 -------------------------------------------------------

    def _separate_boxes(
        self, feasibility: Feasibility, finds: FloatArray
    ) -> tuple[list[TestedBox], list[int]]:
        """Return the largest box of every overlap group, and its connected region."""
        boxes = self._boxes_around(feasibility, modes(finds), [])
        of_boxes, of_finds = self._regions(boxes, finds)
        # Clusters can join designs of separate regions, which then lack a box.
        missed = sorted(set(of_finds) - set(of_boxes))
        designs = [finds[:, of_finds.index(region)] for region in missed]
        added = self._boxes_around(feasibility, designs, boxes)
        if added:
            boxes += added
            of_boxes, _ = self._regions(boxes, finds)
        kept = largest_of_each_group([box for box, _test in boxes])
        numbers: dict[int, int] = {}
        regions = [numbers.setdefault(of_boxes[index], len(numbers)) for index in kept]
        return [boxes[index] for index in kept], regions

    def _boxes_around(
        self, feasibility: Feasibility, designs: list[FloatArray], known: list[TestedBox]
    ) -> list[TestedBox]:
        """Return verified boxes that start at the given designs.

        The one that grows fastest comes first. Others that start inside of a finished
        box would only overlap with it and are left out.
        """
        # One generator per design, so that a box does not depend on the others.
        scouted = [
            self._scout(feasibility, design, rng)
            for design, rng in zip(designs, self.rng.spawn(len(designs)))
            if not self.should_stop()
        ]
        scouted.sort(key=lambda item: -_volume(item[0]))
        verified: list[TestedBox] = []
        for number, (box, rng) in enumerate(scouted, start=1):
            if self.should_stop():
                break
            center = np.mean(box, axis=1)
            if any(_contains(done, center) for done, _test in (*known, *verified)):
                continue
            result = self._optimize(box, rng, number, len(scouted))
            if result.is_verified and result.test is not None:
                verified.append((result.box, result.test))
        return verified

    def _scout(
        self, feasibility: Feasibility, design: FloatArray, rng: np.random.Generator
    ) -> tuple[FloatArray, np.random.Generator]:
        """Enter a mode from its edge, where the searches end, and grow a small box."""
        inside = find_interior_design(
            feasibility,
            design,
            neighborhood(design, _MODE_NEIGHBORHOOD),
            self.should_stop,
        )

        def sample(box: FloatArray, count: int) -> tuple[FloatArray, BoolArray]:
            designs, batch = self.problem.sample(box, count, rng)
            return designs, batch["is_good"]

        start = start_box(feasibility, sample, inside.design)
        return scout_box(self.problem, start, rng, self.should_stop), rng

    def _optimize(
        self, start: FloatArray, rng: np.random.Generator, number: int, count: int
    ) -> OptimizedBox:
        return optimize_box(
            self.problem,
            start,
            rng,
            self.requirement,
            should_stop=self.should_stop,
            report=lambda text: self.report(f"Box {number} of {count}: {text}"),
        )

    def _regions(
        self, boxes: list[TestedBox], finds: FloatArray
    ) -> tuple[list[int], list[int]]:
        """Return the numbers of the connected good regions of the boxes and finds."""
        held = self.space.held_scenarios(self.rng)[:, :1]

        def are_good(designs: FloatArray) -> BoolArray:
            repeated = np.repeat(held, designs.shape[1], axis=1)
            outputs = self.problem.outputs(designs, repeated)
            return self.problem.limits.met_by(outputs)

        centers = np.zeros((self.space.dimension, len(boxes)))
        for column, (box, _test) in enumerate(boxes):
            centers[:, column] = np.mean(box, axis=1)
        return connected_regions(centers, finds, are_good)

    # ---- Stage 5 -------------------------------------------------------------

    def _common_ranges(self, boxes: list[RegionBox], normalized: list[FloatArray]) -> CommonRanges:
        """Link the boxes that differ in the fewest variables."""
        chosen = most_alike(normalized)
        selected = [normalized[index] for index in chosen]
        common = shared_variables(selected)
        rows = np.flatnonzero(self.space.free)
        result = CommonRanges(
            boxes=[boxes[index] for index in chosen],
            common=[int(row) for row in rows[common]],
            separating=[int(row) for row in rows[~common]],
        )
        if not common.any():
            return result
        self.report("Widening the common ranges of the boxes")
        linked = link_boxes(
            [self.problem] * len(chosen),
            selected,
            self.rng,
            self.requirement,
            should_stop=self.should_stop,
            report=self.report,
        )
        if linked is None:
            result.note = _NOT_LINKED
            return result
        result.boxes = [
            self._region_box(boxes[index].index, box, linked.test, boxes[index].region)
            for index, box in zip(chosen, linked.boxes)
        ]
        return result

    # ---- Result --------------------------------------------------------------

    def _region_box(
        self, index: int, box: FloatArray, test: FinalTest, region: int
    ) -> RegionBox:
        return RegionBox(
            index=index,
            bounds=self.space.bounds(box),
            good_share=test.lower_bound,
            confidence=self.requirement.confidence,
            checks=test.count,
            volume=_volume(box),
            region=region,
        )

    def _summarize(
        self,
        boxes: list[RegionBox],
        common: Optional[CommonRanges],
        region_count: int,
        any_good: bool,
    ) -> SolveSummary:
        """Describe the result by its least reliable box."""
        evaluations = self.problem.counter.evaluations
        target = f"{100.0 * self.requirement.good_share:g}%"
        if self.should_stop():
            return cancelled(self.seed, evaluations)
        if not boxes:
            message = (
                (
                    f"Good designs were found, but no box around them has at least {target} "
                    "good designs. The requirements may fix some variables almost to one value."
                )
                if any_good
                else (
                    "No design that meets all requirements was found. Relax a requirement or "
                    "widen the design ranges."
                )
            )
            return SolveSummary(
                "unverified" if any_good else "not_found",
                message,
                evaluations=evaluations,
                seed=self.seed,
            )
        weakest = min(boxes, key=lambda box: box.good_share)
        confidence = f"{100.0 * self.requirement.confidence:g}% confidence"
        if len(boxes) == 1:
            message = f"A single box with at least {target} good designs ({confidence})."
        elif region_count == 1:
            message = (
                f"{len(boxes)} boxes in one region, each with at least {target} good designs "
                f"({confidence} per box)."
            )
        else:
            message = (
                f"{len(boxes)} boxes in {region_count} separate regions, each with at least "
                f"{target} good designs ({confidence} per box)."
            )
        if common is not None and common.note:
            message = f"{message} {common.note}"
        return SolveSummary(
            status="verified",
            message=message,
            good_fraction_lower_bound=weakest.good_share,
            confidence=self.requirement.confidence,
            target_good_fraction=self.requirement.good_share,
            sample_count=weakest.checks,
            evaluations=evaluations,
            seed=self.seed,
        )


def _volume(box: FloatArray) -> float:
    return float(np.prod(box[:, 1] - box[:, 0]))


def _contains(box: FloatArray, design: FloatArray) -> bool:
    return bool(np.all((design >= box[:, 0]) & (design <= box[:, 1])))


__all__ = ["MultipleBoxSolver"]
