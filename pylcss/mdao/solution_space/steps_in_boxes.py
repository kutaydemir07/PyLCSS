# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Boxes of variables that only take every step-th value.

The sides of such a variable lie between two allowed values. Moving them there after a
continuous search leaves room, which is used here: first by adding single values, then
by letting the other variables grow again.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .box_problem import BoxProblem
from .contracts import BoolArray, FloatArray, SampleBatch
from .design_space import latin_hypercube

_DESIGNS_PER_VALUE = 200


def add_values(
    box: FloatArray,
    cell_widths: FloatArray,
    bad_share: float,
    allowed_bad_share: float,
    share_of_bad: Callable[[FloatArray, int], float],
) -> FloatArray:
    """Add allowed values to a box while its share of bad designs stays small enough.

    ``bad_share`` is the share in ``box``, and ``share_of_bad`` tests designs in a part of
    the design space. The value that enlarges the box most is tried first.
    """
    box = box.copy()
    closed: set[tuple[int, int]] = set()  # sides (variable, end) that cannot move
    while True:
        widths = box[:, 1] - box[:, 0]
        open_sides = [
            (cell_widths[row] / widths[row], row, end)
            for row in np.flatnonzero(cell_widths)
            for end in (0, 1)
            if (row, end) not in closed and _has_room(box[row, end], cell_widths[row], end)
        ]
        if not open_sides:
            return box
        gain, row, end = max(open_sides)
        added = box.copy()
        beyond = box[row, end] + (cell_widths[row] if end else -cell_widths[row])
        added[row] = sorted((box[row, end], beyond))
        share = share_of_bad(added, _DESIGNS_PER_VALUE)
        enlarged = (bad_share + gain * share) / (1.0 + gain)
        if enlarged <= allowed_bad_share:
            box[row, end] = beyond
            bad_share = enlarged
        else:
            closed.add((row, end))


def _has_room(position: float, cell_width: float, end: int) -> bool:
    room = 1.0 - position if end else position
    return room > 0.5 * cell_width


class PartOfProblem(BoxProblem):
    """The variables of a problem that may still change, while others keep their range.

    Designs only hold the open variables. The others take random values from ``box``.
    """

    def __init__(self, problem: BoxProblem, box: FloatArray, kept: BoolArray) -> None:
        self._problem = problem
        self._box = box
        self._kept = kept
        self.counter = problem.counter
        self.space = problem.space
        self.limits = problem.limits

    @property
    def dimension(self) -> int:
        return int(np.count_nonzero(~self._kept))

    @property
    def cell_widths(self) -> FloatArray:
        return self._problem.cell_widths[~self._kept]

    def evaluate(self, designs: FloatArray, rng: np.random.Generator) -> SampleBatch:
        whole = np.empty((len(self._box), designs.shape[1]))
        whole[~self._kept] = designs
        whole[self._kept] = latin_hypercube(self._box[self._kept], designs.shape[1], rng)
        return self._problem.evaluate(whole, rng)

    def on_steps(self, box: FloatArray) -> FloatArray:
        return self._problem.on_steps(self.whole(box))[~self._kept]

    def whole(self, box: FloatArray) -> FloatArray:
        """Return the box of all variables for a box of the open ones."""
        whole = self._box.copy()
        whole[~self._kept] = box
        return whole


__all__ = ["PartOfProblem", "add_values"]
