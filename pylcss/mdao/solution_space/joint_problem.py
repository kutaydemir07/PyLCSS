# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Several designs at once that have some variables in common."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .box_problem import BoxProblem
from .contracts import BoolArray, FloatArray, SampleBatch
from .limits import Limits


class JointProblem(BoxProblem):
    """One value per common variable, and one per member for every other variable.

    Members are the same model with the same design space, each with its own limits. The
    outputs of all members are the outputs of the joint design, so it is good when the
    design of every member is good. If a joint box holds 99% good designs, the box of
    each member holds at least as many.
    """

    def __init__(self, members: Sequence[BoxProblem], common: BoolArray) -> None:
        self._members = list(members)
        self.counter = members[0].counter
        self.space = members[0].space
        self.limits = Limits(
            np.concatenate([member.limits.lower for member in members]),
            np.concatenate([member.limits.upper for member in members]),
        )
        shared = int(np.count_nonzero(common))
        own = common.size - shared
        rows = np.empty((len(members), common.size), dtype=int)
        rows[:, common] = np.arange(shared)
        for member in range(len(members)):
            first = shared + member * own
            rows[member, ~common] = np.arange(first, first + own)
        self._rows = rows  # joint coordinate per member and variable
        self._dimension = shared + len(members) * own

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def cell_widths(self) -> FloatArray:
        widths = np.zeros(self._dimension)
        widths[self._rows] = self.space.cell_widths
        return widths

    def outputs(self, designs: FloatArray, held: FloatArray) -> FloatArray:
        return np.vstack(
            [
                member.outputs(designs[rows], held)
                for member, rows in zip(self._members, self._rows)
            ]
        )

    def evaluate(self, designs: FloatArray, rng: np.random.Generator) -> SampleBatch:
        """Evaluate every member with the same random values of the held ranges."""
        held = self.space.random_held(designs.shape[1], rng)
        return self.limits.judge(designs, self.outputs(designs, held))

    def on_steps(self, box: FloatArray) -> FloatArray:
        return self.joint_box([self.space.on_steps(part) for part in self.split(box)])

    def split(self, box: FloatArray) -> list[FloatArray]:
        """Return the box, or the design, of every member."""
        return [box[rows] for rows in self._rows]

    def joint_box(self, boxes: Sequence[FloatArray]) -> FloatArray:
        """Join the boxes of the members; common variables get the range they share."""
        joint = np.tile([-np.inf, np.inf], (self._dimension, 1))
        for box, rows in zip(boxes, self._rows):
            joint[rows, 0] = np.maximum(joint[rows, 0], box[:, 0])
            joint[rows, 1] = np.minimum(joint[rows, 1], box[:, 1])
        return joint


__all__ = ["JointProblem"]
