# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The box or boxes that the page shows, and the run that they come from."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.mdao.solution_space import MultipleBoxResult
from pylcss.mdao.solution_space.multiple_boxes import CommonRanges, RegionBox
from pylcss.mdao.steps import nearest_step
from pylcss.translation import tr

from .colors import color_of
from .results import (
    RunOrigin,
    SolutionResult,
    TestedBox,
    multiple_box_result,
    tested_result,
)

__all__ = ["ShownBoxes"]

_ALONE = "#000000"  # color of a box that is shown alone
_ROUNDING = 1e-9  # of the design range: a box side that a plot gave back


class ShownBoxes:
    """Bounds have one row per design variable, with the lower and the upper side.

    ``bounds`` is the box that can be edited on the plots. Before a run it is the design
    range. ``held`` has the ranges that the next run keeps, by the name of the variable.
    ``view`` says which boxes of a run with several are shown: "all", "recommended" for the
    common ranges, or "box:" with a number.
    """

    def __init__(self, variables: Callable[[], Sequence[Mapping[str, Any]]]) -> None:
        self._variables = variables
        self.held: dict[str, tuple[float, float]] = {}
        self._design: dict[str, tuple[float, float]] = {}  # as last seen
        self.bounds = np.zeros((0, 2))
        self.clear()

    def clear(self) -> None:
        """Forget the last run. Held ranges stay."""
        self.result: SolutionResult | None = None
        self.optimum: np.ndarray | None = None  # model inputs of the best design
        self.found: MultipleBoxResult | None = None
        self.view = "all"
        self._origin = RunOrigin("")  # of a run for several boxes
        self._computed: dict[int, np.ndarray] = {}  # bounds by box number, before any edit
        self.follow_design_range()
        self.bounds = self._start()

    # -- design range and held ranges --------------------------------------------------
    def design_range(self) -> np.ndarray:
        return np.array([[item["min"], item["max"]] for item in self._variables()], float).reshape(-1, 2)

    def _start(self) -> np.ndarray:
        bounds = self.design_range()
        for row in np.flatnonzero(self.is_held()):
            bounds[row] = self.held[self._variables()[row]["name"]]
        return bounds

    def is_held(self) -> np.ndarray:
        return np.array([item["name"] in self.held for item in self._variables()], bool)

    def held_ranges(self) -> np.ndarray:
        """The held ranges as the solvers take them: NaN for a variable that is free."""
        return np.where(self.is_held()[:, None], self._start(), np.nan)

    def hold(self, row: int, sides: tuple[float, float]) -> None:
        self.held[self._variables()[row]["name"]] = sides
        if not self.has_answer:
            self.bounds[row] = sides

    def release(self, row: int) -> None:
        self.held.pop(self._variables()[row]["name"], None)
        if not self.has_answer:
            self.bounds[row] = self.design_range()[row]

    def follow_design_range(self) -> None:
        """Move with new design ranges what belongs to them: held ranges, and the box before a run."""
        design = {item["name"]: (item["min"], item["max"]) for item in self._variables()}
        seen, self._design = self._design, design
        if design == seen:
            return
        # A held range that lies outside or whose variable is gone is released.
        self.held = {
            name: _followed(sides, seen.get(name), design[name]) for name, sides in self.held.items()
            if name in design and sides[0] <= design[name][1] and sides[1] >= design[name][0]
        }
        if not self.has_answer and len(self.bounds) == len(design):
            for row, (name, limits) in enumerate(design.items()):
                self.bounds[row] = _followed(self.bounds[row], seen.get(name), limits)

    # -- the box -----------------------------------------------------------------------
    @property
    def has_answer(self) -> bool:
        """Whether a run or a test stands behind the box."""
        return self.result is not None and bool(self.result.boxes)

    def is_start(self) -> bool:
        """Whether nothing but the design range and what is held is known."""
        return not self.has_answer and self._same(self.bounds, self._start())

    def show_result(self, result: SolutionResult, optimum: np.ndarray | None = None) -> None:
        """Take over a single box, or a run that found none."""
        self.clear()
        self.result, self.optimum = result, optimum
        if result.boxes:
            self.bounds = result.boxes[0][1].copy()

    def restore(self, bounds: np.ndarray, result: SolutionResult | None, optimum: np.ndarray | None) -> None:
        """Show a stored box, which may have been edited since its run."""
        self.result, self.optimum, self.bounds = result, optimum, bounds

    def edit(self, row: int, low: float, high: float) -> None:
        """Take over a range that was set by hand, on the nearest allowed values."""
        item = self._variables()[row]
        self.bounds[row] = _allowed(item, low, high)
        if item["name"] in self.held:
            self.held[item["name"]] = tuple(self.bounds[row].tolist())

    def is_edited(self) -> bool:
        """Whether a side of a box was moved after the run."""
        return self.has_answer and not all(
            self._same(bounds, computed)
            for (_label, _color, bounds), (_name, computed) in zip(self.shown(), self.result.boxes)
        )

    def take_test(self, tested: TestedBox, origin: RunOrigin, confidence: float) -> None:
        """The edited box is a tested one now; a box of several keeps its number."""
        if self.result is None or self.result.fingerprint != origin.fingerprint:
            self.optimum = None
        self.result = tested_result(tested, confidence, origin, self._variables())
        if self.found is None:
            return
        number = int(self.view.partition(":")[2])
        self._computed[number] = tested.bounds.copy()
        boxes = [
            dataclasses.replace(
                box, good_share=tested.test.lower_bound, confidence=confidence, checks=tested.test.count,
                volume=tested.volume,
            ) if box.index == number else box
            for box in self.found.boxes
        ]
        self.found = dataclasses.replace(self.found, boxes=boxes)
        self.bounds = self.displayed()[0].bounds

    def _same(self, first: np.ndarray, second: np.ndarray) -> bool:
        return bool(np.all(np.abs(first - second) <= _tolerance(self.design_range())))

    # -- several boxes -----------------------------------------------------------------
    @property
    def several(self) -> bool:
        """Whether the plots show an overview, in which no box can be edited."""
        return self.found is not None and bool(self.found.boxes) and not self.view.startswith("box")

    @property
    def common_ranges(self) -> CommonRanges | None:
        """The common ranges, if the boxes have any."""
        common = self.found.common_ranges if self.found is not None else None
        return common if common is not None and common.common else None

    def use_several(
        self, found: MultipleBoxResult, origin: RunOrigin, computed: Mapping[int, np.ndarray] | None = None
    ) -> None:
        """Take over a run; its boxes differ from the *computed* ones where they were edited."""
        self.clear()
        self.found, self._origin = found, origin
        self._computed = dict(computed) if computed else {box.index: box.bounds.copy() for box in found.boxes}

    def record(self) -> dict[str, Any]:
        """What ``use_several`` needs besides the run itself."""
        return {"origin": dataclasses.astuple(self._origin), "computed_bounds": self._computed, "view": self.view}

    def select(self, view: str) -> None:
        self.view = view
        boxes = self.displayed()
        if boxes:
            # A box that is shown alone is edited in place, so the overview shows it as edited.
            self.bounds = boxes[0].bounds if view.startswith("box") else boxes[0].bounds.copy()
        common = view == "recommended"
        self.result = multiple_box_result(
            self.found, [(box, box.bounds if common else self._computed[box.index]) for box in boxes], self._origin
        )

    def displayed(self) -> list[RegionBox]:
        """The boxes on the plots, if they come from a run for several."""
        if self.found is None:
            return []
        if self.view == "recommended":
            return self.common_ranges.boxes if self.common_ranges is not None else []
        if self.view.startswith("box"):
            number = int(self.view.partition(":")[2])
            return [box for box in self.found.boxes if box.index == number]
        return self.found.boxes

    def shown(self) -> list[tuple[str, str, np.ndarray]]:
        """Name, color and bounds of every box on the plots."""
        boxes = self.displayed()
        if not boxes:
            return [("", _ALONE, self.bounds)]
        return [
            (tr("Box {number}", number=box.index + 1), color_of(box.index) if len(boxes) > 1 else _ALONE, box.bounds)
            for box in boxes
        ]

    def identity(self) -> tuple:
        """Changes with everything that is stored as the result; empty without one."""
        if self.found is not None:
            return self.found, *(box.bounds.tobytes() for box in self.found.boxes)
        return () if self.result is None else (self.result, self.bounds.tobytes())


def _tolerance(design: np.ndarray) -> np.ndarray:
    return _ROUNDING * (design[:, 1:] - design[:, :1])


def _followed(
    sides: Sequence[float], before: tuple[float, float] | None, limits: tuple[float, float]
) -> tuple[float, float]:
    """Sides on a limit of the design range move with it; the others only have to lie inside."""
    moved = []
    for side, value in enumerate(sides):
        on_limit = before is not None and abs(value - before[side]) <= _ROUNDING * (before[1] - before[0])
        moved.append(limits[side] if on_limit else min(max(value, limits[0]), limits[1]))
    return float(moved[0]), float(moved[1])


def _allowed(item: Mapping[str, Any], low: float, high: float) -> tuple[float, float]:
    """The two sides inside the design range, on the steps of the variable."""
    sides = np.clip([low, high], item["min"], item["max"])
    if item.get("step"):
        sides = nearest_step(sides, item["min"], item["max"], item["step"])
    return float(sides[0]), float(sides[1])
