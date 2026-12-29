# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the Solution space page knows about a finished run.

Results are stored with the project, so their texts stay English until they are shown.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from pylcss.mdao.solution_space import FamilyResult, MultipleBoxResult, SolveSummary
from pylcss.mdao.solution_space.box_test import FinalTest
from pylcss.mdao.solution_space.multiple_boxes import RegionBox
from pylcss.mdao.steps import covered_share
from pylcss.translation import percentage, stored

__all__ = [
    "RunOrigin",
    "SolutionResult",
    "SolverRun",
    "TestedBox",
    "failed_result",
    "family_result",
    "good_share",
    "multiple_box_result",
    "shares_of_design_ranges",
    "single_box_result",
    "tested_result",
]

_NOT_FOUND = stored("No solution space found")
_HEADLINES = {
    "verified": stored("Solution space found"),
    "unverified": stored("Box found, but not verified"),
    "degenerate": stored("Box has practically no width"),
}


@dataclass(frozen=True)
class RunOrigin:
    """What a run started from, as far as its result depends on it."""

    fingerprint: str  # of the problem
    seed: int | None = None
    good_share: float | None = None  # that was required; None if an earlier version stored the run
    held: Mapping[str, Sequence[float]] = field(default_factory=dict)  # ranges that the run kept


@dataclass(frozen=True)
class SolverRun:
    """One finished run of the single-box solver."""

    box: np.ndarray
    samples: Mapping[str, np.ndarray] | None  # end with those of the final test
    summary: SolveSummary
    elapsed: float
    optimum: np.ndarray | None = None  # model inputs of the best design

    @property
    def found_box(self) -> bool:
        """Whether the engine returned a box worth showing."""
        return self.summary.status in _HEADLINES


@dataclass(frozen=True)
class TestedBox:
    """A box that was set by hand, and how many of its designs are good."""

    bounds: np.ndarray
    volume: float  # share of the design space
    test: FinalTest
    elapsed: float


@dataclass
class SolutionResult:
    """A finished run, ready to be shown and to be stored with the project."""

    fingerprint: str  # of the problem when the run started
    tone: str  # good, warning or bad
    headline: str
    detail: str
    boxes: list[tuple[str, np.ndarray]]  # label, (variables, 2); empty = none found
    seed: int | None = None
    evaluations: int = 0
    elapsed: float = 0.0
    # Lower bound of the share of good designs in the box, and what it rests on.
    share: float | None = None
    confidence: float = 0.0
    checks: int = 0
    # Per variable: smallest and largest lower bound, then the same for the upper.
    spread: np.ndarray | None = None
    spread_note: str = ""
    narrow_note: str = ""
    # Per output: smallest and largest value of the tested designs in the box.
    reached: np.ndarray | None = None
    required_share: float | None = None
    held: Mapping[str, Sequence[float]] = field(default_factory=dict)

    @property
    def origin(self) -> RunOrigin:
        return RunOrigin(self.fingerprint, self.seed, self.required_share, self.held)


def single_box_result(
    runs: Sequence[SolverRun],
    origin: RunOrigin,
    variables: Sequence[Mapping[str, Any]],
) -> SolutionResult:
    """Describe the first run that found a box; without one, say so."""
    found = [run for run in runs if run.found_box]
    run = found[0] if found else runs[0]
    summary = run.summary
    result = _result(
        replace(origin, seed=summary.seed),
        tone="good" if summary.status == "verified" else "warning",
        headline=_HEADLINES.get(summary.status, ""),
        detail="" if summary.status == "verified" else summary.message,
        boxes=[("", run.box.copy())],
        evaluations=summary.evaluations,
        elapsed=run.elapsed,
    )
    if not found:
        result.tone, result.headline, result.boxes = "bad", _NOT_FOUND, []
        return result
    if math.isfinite(summary.good_fraction_lower_bound):
        result.share = float(summary.good_fraction_lower_bound)
        result.confidence, result.checks = float(summary.confidence), int(summary.sample_count)
        if run.samples is not None:
            result.reached = _reached(run.samples["qoi_values"][:, -result.checks:])
    if summary.status != "degenerate":
        result.narrow_note = _narrowest(run.box, variables)
    if len(runs) > 1:
        _add_spread(result, found, len(runs), variables)
    return result


def tested_result(
    tested: TestedBox, confidence: float, origin: RunOrigin, variables: Sequence[Mapping[str, Any]]
) -> SolutionResult:
    test = tested.test
    return _result(
        replace(origin, seed=None, held={}),
        tone="good" if test.passed else "warning",
        headline=stored("Tested box"),
        detail="" if test.passed else stored("The box has fewer good designs than required."),
        boxes=[("", tested.bounds.copy())],
        evaluations=test.count,
        elapsed=tested.elapsed,
        share=test.lower_bound,
        confidence=confidence,
        checks=test.count,
        narrow_note=_narrowest(tested.bounds, variables),
        reached=_reached(test.samples["qoi_values"]),
    )


def multiple_box_result(
    found: MultipleBoxResult,
    shown: Sequence[tuple[RegionBox, np.ndarray]],
    origin: RunOrigin,
) -> SolutionResult:
    """Describe the ``shown`` boxes, given with their bounds as computed."""
    summary = found.summary
    result = _result(
        origin,
        tone="good",
        headline=stored("{count} solution spaces found", count=len(found.boxes)),
        detail="",
        boxes=[(stored("Box {number}", number=box.index + 1), bounds.copy()) for box, bounds in shown],
        evaluations=summary.evaluations,
        elapsed=found.elapsed,
    )
    if not found.boxes:
        result.tone, result.headline = "bad", _NOT_FOUND
        result.detail = summary.message
        return result
    if len(found.boxes) == 1:
        result.headline = stored("1 solution space found")
    if len(shown) == 1:
        box = shown[0][0]
        if len(found.boxes) > 1:
            result.headline = stored("Box {number} of {count}", number=box.index + 1, count=len(found.boxes))
        result.share = box.good_share
        result.confidence, result.checks = box.confidence, box.checks
    else:
        result.detail = summary.message
    return result


def family_result(found: FamilyResult, origin: RunOrigin) -> SolutionResult:
    """Describe in how many variables the variants can share a part."""
    count, shared = len(found.common), found.shared
    result = _result(
        origin,
        tone="good" if shared and found.verified else "warning",
        headline="",
        detail="",
        boxes=[],
        evaluations=found.evaluations,
        elapsed=found.elapsed,
    )
    if not found.verified:
        result.headline = stored("Common ranges not confirmed")
        result.detail = stored("The boxes of the variants overlap in {shared} of {count} variables, but not enough "
                               "designs with common values are good.", shared=shared, count=count)
    elif shared == count:
        result.headline = stored("Common range in every variable")
    elif shared:
        result.headline = stored("Common range in {shared} of {count} variables", shared=shared, count=count)
    else:
        result.headline = stored("No common range")
        result.detail = stored("The variants cannot share a value of any variable. Relax a requirement.")
    return result


def _result(origin: RunOrigin, **what: Any) -> SolutionResult:
    return SolutionResult(
        fingerprint=origin.fingerprint, seed=origin.seed, required_share=origin.good_share,
        held=dict(origin.held), **what,
    )


def failed_result(fingerprint: str, message: str) -> SolutionResult:
    """Describe a run that ended with an error."""
    return SolutionResult(fingerprint, "bad", stored("Computation failed"), message, [])


def good_share(lower_bound: float) -> str:
    """Percentage text; rounding up would promise more than was shown."""
    return percentage(f"{math.floor(lower_bound * 1000.0 + 1e-9) / 10.0:.1f}%")


def _reached(outputs: np.ndarray) -> np.ndarray | None:
    """Smallest and largest usable value of every output."""
    usable = outputs[:, np.all(np.isfinite(outputs), axis=0)]
    return np.column_stack((usable.min(axis=1), usable.max(axis=1))) if usable.size else None


def shares_of_design_ranges(bounds: np.ndarray, variables: Sequence[Mapping[str, Any]]) -> np.ndarray:
    design = np.array([[item["min"], item["max"]] for item in variables], float)
    return covered_share(bounds, design, [item.get("step") or 0.0 for item in variables])


def mean_range(bounds: np.ndarray, variables: Sequence[Mapping[str, Any]]) -> float:
    """The size of a box as the geometric mean of its ranges, in shares of the design ranges.

    It orders boxes as their volume does. The volume itself says nothing with many variables:
    ranges of 14% each make up 1e-24 of a design space with 28 variables.
    """
    shares = shares_of_design_ranges(bounds, variables)
    return float(np.exp(np.mean(np.log(shares)))) if shares.size and shares.min() > 0.0 else 0.0


def _narrowest(bounds: np.ndarray, variables: Sequence[Mapping[str, Any]]) -> str:
    """Name the variable that leaves the least freedom."""
    if len(variables) < 2:
        return ""
    share = shares_of_design_ranges(bounds, variables)
    row = int(np.argmin(share))
    return stored("Narrowest range: {name}, {share}% of its design range.",
                  name=variables[row]["name"], share=f"{100.0 * share[row]:.2g}")


def _add_spread(
    result: SolutionResult,
    found: Sequence[SolverRun],
    run_count: int,
    variables: Sequence[Mapping[str, Any]],
) -> None:
    boxes = np.stack([run.box for run in found])
    result.spread = np.column_stack(
        (
            boxes[:, :, 0].min(axis=0),
            boxes[:, :, 0].max(axis=0),
            boxes[:, :, 1].min(axis=0),
            boxes[:, :, 1].max(axis=0),
        )
    )
    note = stored("{found} of {count} seeds found a box.", found=len(found), count=run_count)
    if len(found) > 1:
        design_width = np.array([item["max"] - item["min"] for item in variables])
        moved = result.spread[:, [1, 3]] - result.spread[:, [0, 2]]
        share = np.divide(
            moved,
            design_width[:, None],
            out=np.zeros_like(moved),
            where=design_width[:, None] > 0.0,
        )
        row, side = np.unravel_index(np.argmax(share), share.shape)
        values = {"name": variables[row]["name"], "share": f"{100.0 * share[row, side]:.2g}"}
        note += " " + (
            stored("Largest spread: upper bound of {name}, {share}% of its design range.", **values)
            if side else
            stored("Largest spread: lower bound of {name}, {share}% of its design range.", **values)
        )
    result.spread_note = note
