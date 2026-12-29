# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Starting boxes for the box growth of Phase I."""

from __future__ import annotations

import numpy as np

from .contracts import BoolArray, FloatArray
from .feasibility import Feasibility
from .growth import Sampler
from .trimming import boxes_around_anchors

_START_SAMPLES = 100


def separated_designs(
    designs: FloatArray, scores: FloatArray, count: int, distance: float = 0.15
) -> list[FloatArray]:
    """Return up to ``count`` high-scoring columns that are not close together."""
    chosen: list[FloatArray] = []
    for index in np.argsort(-scores, kind="stable"):
        design = designs[:, index]
        gaps = [np.sqrt(np.mean((design - other) ** 2)) for other in chosen]
        if all(gap >= distance for gap in gaps):
            chosen.append(design)
            if len(chosen) == count:
                break
    return chosen


def boxes_between_samples(
    designs: FloatArray,
    is_good: BoolArray,
    count: int,
    rng: np.random.Generator,
) -> list[FloatArray]:
    """Return large, separated boxes that hold good but no known bad designs.

    ``designs`` are samples of the whole design space. The result costs no model
    evaluations and shows where the larger good regions are. Boxes with much shorter
    sides than the largest one are left out.
    """
    good = designs[:, is_good]
    bad = designs[:, ~is_good]
    region = np.tile([0.0, 1.0], (len(designs), 1))
    if bad.shape[1] == 0:
        return [region]
    anchors = good[:, _choose(rng, good.shape[1], 100)]
    lower, upper, log_volumes = boxes_around_anchors(
        region, anchors, anchors, good, bad[:, _choose(rng, bad.shape[1], 1000)]
    )
    smallest = np.max(log_volumes) + designs.shape[0] * np.log(0.6)
    chosen: list[FloatArray] = []
    for index in np.argsort(-log_volumes, kind="stable"):
        if len(chosen) == count or not log_volumes[index] >= smallest:
            break
        box = np.column_stack((lower[:, index], upper[:, index]))
        if not any(_share_center(box, other) for other in chosen):
            chosen.append(box)
    return chosen


def _choose(rng: np.random.Generator, available: int, count: int) -> np.ndarray:
    if available <= count:
        return np.arange(available)
    return rng.choice(available, size=count, replace=False)


def _share_center(first: FloatArray, second: FloatArray) -> bool:
    return _contains(first, np.mean(second, axis=1)) or _contains(
        second, np.mean(first, axis=1)
    )


def _contains(box: FloatArray, design: FloatArray) -> bool:
    return bool(np.all((design >= box[:, 0]) & (design <= box[:, 1])))


def start_box(
    feasibility: Feasibility, sample: Sampler, anchor: FloatArray
) -> FloatArray:
    """Return a box around ``anchor`` in which at least half the designs are good.

    How far each variable can move on its own gives the proportions, which matter
    when limits are tight for some variables only. A variable that cannot move gets
    zero width.
    """
    below, above = _axis_reach(feasibility, anchor)
    if np.any(below + above <= 0.0):
        return np.column_stack((anchor - below, anchor + above))
    scale = 1.0
    for _halving in range(30):
        box = np.column_stack((anchor - scale * below, anchor + scale * above))
        _, good = sample(box, _START_SAMPLES)
        if np.mean(good) >= 0.5:
            return box
        scale *= 0.5
    return np.column_stack((anchor, anchor))


def _axis_reach(
    feasibility: Feasibility, anchor: FloatArray
) -> tuple[FloatArray, FloatArray]:
    dimension = anchor.size
    steps = 4.0 ** -np.arange(13)
    room = np.concatenate((-anchor, 1.0 - anchor))  # to the design bounds
    directions = np.hstack((np.eye(dimension), np.eye(dimension))) * room
    offsets = (directions[:, :, None] * steps).reshape(dimension, -1)
    margins = feasibility.worst_margin(
        np.column_stack((anchor, anchor[:, None] + offsets))
    )
    # An anchor that meets an equality only up to rounding must not block the
    # variables that have no influence on it.
    allowed = margins[1:].reshape(2 * dimension, steps.size) >= min(0.0, margins[0])
    reachable = np.logical_and.accumulate(allowed[:, ::-1], axis=1)[:, ::-1]
    reach = np.max(np.where(reachable, steps, 0.0), axis=1) * np.abs(room)
    return reach[:dimension], reach[dimension:]


__all__ = [
    "boxes_between_samples",
    "separated_designs",
    "start_box",
]
