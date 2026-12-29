# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""Cut bad designs off a box, step A of the publication."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .contracts import BoolArray, FloatArray

_BEHIND_THE_CUT = 1e-7  # of the width, so that the bad design lies outside


def trim_box(
    box: FloatArray,
    designs: FloatArray,
    good: BoolArray,
    core: Optional[FloatArray] = None,
) -> FloatArray:
    """Return the largest box around a good design that holds no bad one.

    ``good`` tells which columns of ``designs`` are good. The result contains the box
    ``core`` if one is given; bad designs inside of it cannot be cut off and are
    ignored. The box stays as it is without good designs or without bad ones.
    """
    kept, removed = designs[:, good], designs[:, ~good]
    anchors_lower = anchors_upper = kept
    if core is not None:
        inside = np.all((removed >= core[:, :1]) & (removed <= core[:, 1:]), axis=0)
        removed = removed[:, ~inside]
        anchors_lower = np.minimum(np.column_stack((kept, core[:, 0])), core[:, :1])
        anchors_upper = np.maximum(np.column_stack((kept, core[:, 1])), core[:, 1:])
    if not kept.shape[1] or not removed.shape[1]:
        return box
    lower, upper, log_volumes = boxes_around_anchors(
        box, anchors_lower, anchors_upper, kept, removed
    )
    best = int(np.argmax(log_volumes))
    if not np.isfinite(log_volumes[best]):
        return box
    return np.column_stack((lower[:, best], upper[:, best]))


def boxes_around_anchors(
    box: FloatArray,
    anchors_lower: FloatArray,
    anchors_upper: FloatArray,
    good: FloatArray,
    bad: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cut ``box`` around each anchor until no bad design is left in it.

    Every bad design is cut off in the variable that loses the fewest good ones.
    Anchors are boxes given by their corners ``(variable, anchor)``; a good design is
    an anchor with equal corners. Returns lower and upper box corners and the
    log-volume of each box, ``-inf`` where an anchor cannot be separated.
    """
    variables, bad_count = bad.shape
    # Good designs beyond the bad one that a cut there loses, for each side to keep.
    lost_above = np.empty((variables, bad_count))
    lost_below = np.empty((variables, bad_count))
    for row in range(variables):
        ordered = np.sort(good[row])
        lost_above[row] = good.shape[1] - np.searchsorted(ordered, bad[row], "right")
        lost_below[row] = np.searchsorted(ordered, bad[row], "left")

    margin = (_BEHIND_THE_CUT * (box[:, 1] - box[:, 0]))[:, None, None]
    cuts = bad[:, None, :]  # (variable, 1, bad design)
    keep_below = cuts - anchors_upper[:, :, None] > margin
    keep_above = anchors_lower[:, :, None] - cuts > margin
    costs = np.where(
        keep_below,
        lost_above[:, None, :],
        np.where(keep_above, lost_below[:, None, :], np.inf),
    )
    separable = np.all(np.any(keep_below | keep_above, axis=0), axis=1)
    chosen = np.arange(variables)[:, None, None] == np.argmin(costs, axis=0)[None]
    upper_cuts = np.where(chosen & keep_below, cuts - margin, np.inf)
    lower_cuts = np.where(chosen & keep_above, cuts + margin, -np.inf)
    lower = np.maximum(box[:, :1], np.max(lower_cuts, axis=2))
    upper = np.minimum(box[:, 1:], np.min(upper_cuts, axis=2))

    valid = separable & np.all(upper > lower, axis=0)
    log_volumes = np.full(valid.size, -np.inf)
    log_volumes[valid] = np.sum(np.log(upper[:, valid] - lower[:, valid]), axis=0)
    return lower, upper, log_volumes


__all__ = ["boxes_around_anchors", "trim_box"]
