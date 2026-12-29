# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# WCCM-ECCOMAS 2026 - Computing Multi-Modal Solution Spaces for Non-Convex Feasible Regions in Robust Design
# Authors: Kutay Demir, Detlef Gerhard, Ruhr-Universität Bochum

"""Ranges that several boxes have in common, widened together.

This is the extended problem of the paper: one coordinate per common variable, and one
per box for every other variable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .box_optimization import MINIMUM_WIDTH, optimize_box
from .box_problem import BoxProblem
from .box_test import FinalTest, Requirement
from .contracts import BoolArray, FloatArray, Report, ShouldStop
from .design_search import find_interior_design
from .feasibility import Feasibility
from .joint_problem import JointProblem
from .start_boxes import start_box

_REFERENCE_DESIGNS = 500  # that set the units of the limits


@dataclass(frozen=True)
class LinkedBoxes:
    """One box per member; all have the same range in the ``common`` variables."""

    boxes: list[FloatArray]
    common: BoolArray
    test: FinalTest  # of all boxes at once, so it holds for each of them


def shared_variables(boxes: Sequence[FloatArray]) -> BoolArray:
    """Return the variables in which all boxes have a range in common."""
    return _overlaps(boxes) >= MINIMUM_WIDTH


def link_boxes(
    members: Sequence[BoxProblem],
    boxes: Sequence[FloatArray],
    rng: np.random.Generator,
    requirement: Requirement,
    *,
    move_boxes: bool = False,
    should_stop: ShouldStop,
    report: Report,
) -> Optional[LinkedBoxes]:
    """Give the boxes equal ranges in the variables they share, as large as possible.

    With ``move_boxes``, boxes that miss each other in a variable may move until they
    share it. Returns ``None`` without a common variable or a verified result.
    """
    common = shared_variables(boxes)
    joint = JointProblem(members, common)
    start = joint.joint_box(boxes)
    if move_boxes:
        moved = _share_more(members, boxes, common, rng, should_stop)
        if moved is not None:
            common, joint, start = moved
    if not common.any():
        return None
    result = optimize_box(
        joint, start, rng, requirement, should_stop=should_stop, report=report
    )
    if not result.is_verified or result.test is None:
        return None
    return LinkedBoxes(joint.split(result.box), common, result.test)


def _share_more(
    members: Sequence[BoxProblem],
    boxes: Sequence[FloatArray],
    common: BoolArray,
    rng: np.random.Generator,
    should_stop: ShouldStop,
) -> Optional[tuple[BoolArray, JointProblem, FloatArray]]:
    """Try to make each other variable common, those with the smallest gap first.

    Returns the common variables, their joint problem and a starting box in it, or
    ``None`` if no variable could be added.
    """
    centers = [np.mean(box, axis=1) for box in boxes]
    added = None
    for variable in np.argsort(-_overlaps(boxes), kind="stable"):
        if common[variable] or should_stop():
            continue
        trial = common.copy()
        trial[variable] = True
        joint = JointProblem(members, trial)
        whole = np.tile([0.0, 1.0], (joint.dimension, 1))
        _, reference = joint.sample(whole, _REFERENCE_DESIGNS, rng)
        feasibility = Feasibility(joint, rng, reference["qoi_values"])
        start = np.mean(joint.joint_box([np.column_stack((c, c)) for c in centers]), axis=1)
        found = find_interior_design(feasibility, start, whole, should_stop)
        if found.is_good:
            common = trial
            centers = joint.split(found.design)
            added = common, joint, feasibility, found.design
    if added is None:
        return None
    common, joint, feasibility, design = added

    def sample(box: FloatArray, count: int) -> tuple[FloatArray, BoolArray]:
        designs, batch = joint.sample(box, count, rng)
        return designs, batch["is_good"]

    return common, joint, start_box(feasibility, sample, design)


def _overlaps(boxes: Sequence[FloatArray]) -> FloatArray:
    """Return the width that all boxes share per variable, negative for a gap."""
    stacked = np.asarray(boxes)
    return np.min(stacked[:, :, 1], axis=0) - np.max(stacked[:, :, 0], axis=0)


__all__ = ["LinkedBoxes", "link_boxes", "shared_variables"]
