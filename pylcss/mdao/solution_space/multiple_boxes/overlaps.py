# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# WCCM-ECCOMAS 2026 - Computing Multi-Modal Solution Spaces for Non-Convex Feasible Regions in Robust Design
# Authors: Kutay Demir, Detlef Gerhard, Ruhr-Universität Bochum

"""Compare boxes: overlaps, shared variables and the volume of a union.

Boxes are arrays of shape ``(variable, 2)`` in normalized coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from itertools import combinations

import networkx as nx
import numpy as np

from ..common_ranges import shared_variables
from ..contracts import FloatArray


def largest_of_each_group(boxes: Sequence[FloatArray]) -> list[int]:
    """Return the largest box of each connected group of overlaps, largest first."""
    volumes = [float(np.prod(box[:, 1] - box[:, 0])) for box in boxes]
    order = sorted(range(len(boxes)), key=lambda index: -volumes[index])
    group = {index: index for index in order}
    for position, first in enumerate(order):
        for second in order[position + 1 :]:
            if group[first] != group[second] and _overlap(boxes[first], boxes[second]):
                # The larger box stands for the joined group.
                kept, dropped = sorted((group[first], group[second]), key=order.index)
                group = {i: kept if g == dropped else g for i, g in group.items()}
    return [index for index in order if group[index] == index]


def _overlap(first: FloatArray, second: FloatArray) -> bool:
    lower = np.maximum(first[:, 0], second[:, 0])
    upper = np.minimum(first[:, 1], second[:, 1])
    return bool(np.all(upper > lower))


def most_alike(boxes: Sequence[FloatArray]) -> list[int]:
    """Return the boxes that share a range in as many variables as possible.

    With the fewest separating variables decided, the largest set of boxes wins, then
    the largest volume. Ranges that overlap in pairs have a part common to all of them,
    so comparing pairs is enough.
    """
    shared = {
        pair: tuple(shared_variables([boxes[index] for index in pair]))
        for pair in combinations(range(len(boxes)), 2)
    }
    most = max(sum(variables) for variables in shared.values())
    best: tuple[int, float] = (0, 0.0)
    chosen: list[int] = []
    for variables in {key for key in shared.values() if sum(key) == most}:
        graph = nx.Graph()
        graph.add_edges_from(
            pair
            for pair, other in shared.items()
            if all(has or not needed for has, needed in zip(other, variables))
        )
        for group in nx.find_cliques(graph):
            score = len(group), union_volume([boxes[index] for index in group])
            if score > best:
                best, chosen = score, sorted(group)
    return chosen


def union_volume(boxes: Sequence[FloatArray]) -> float:
    """Return the volume that normalized boxes cover together, without double counting."""
    if not boxes:
        return 0.0
    stacked = np.asarray(boxes, dtype=float)

    @lru_cache(maxsize=None)
    def sweep(indices: tuple[int, ...], axes: tuple[int, ...]) -> float:
        if not axes:
            return 1.0
        selected = stacked[list(indices)]
        if len(indices) == 1:
            sides = selected[0, list(axes)]
            return float(np.prod(sides[:, 1] - sides[:, 0]))
        axis = min(axes, key=lambda row: np.unique(selected[:, row]).size)
        remaining = tuple(row for row in axes if row != axis)
        borders = np.unique(selected[:, axis])
        volume = 0.0
        for lower, upper in zip(borders[:-1], borders[1:]):
            covered = tuple(
                i
                for i in indices
                if stacked[i, axis, 0] <= lower and stacked[i, axis, 1] >= upper
            )
            if covered:
                volume += (upper - lower) * sweep(covered, remaining)
        return float(volume)

    return sweep(tuple(range(len(stacked))), tuple(range(stacked.shape[1])))


__all__ = ["largest_of_each_group", "most_alike", "union_volume"]
