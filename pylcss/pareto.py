# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""NSGA-II selection shared by CAE and MDAO (Deb et al., 2002)."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def non_dominated_ranks(objectives: FloatArray, violation: FloatArray) -> NDArray[np.int64]:
    """Front of each design, 0 is the best, by constrained dominance (Deb, 2002).

    A feasible design dominates an infeasible one. Of two infeasible designs the one with
    the lower violation dominates.
    """
    no_worse = np.ones((len(objectives), len(objectives)), dtype=bool)
    better = np.zeros_like(no_worse)
    for values in objectives.T:
        no_worse &= values[:, None] <= values[None, :]
        better |= values[:, None] < values[None, :]
    less_violation = violation[:, None] < violation[None, :]
    both_feasible = (violation[:, None] == 0.0) & (violation[None, :] == 0.0)
    dominates = np.where(both_feasible, no_worse & better, less_violation)
    dominators = dominates.sum(axis=0)
    ranks = np.full(len(objectives), -1)
    rank = 0
    while (left := ranks < 0).any():
        front = np.flatnonzero(left & (dominators == 0))
        ranks[front] = rank
        dominators = dominators - dominates[front].sum(axis=0)
        rank += 1
    return ranks


def crowding_distances(objectives: FloatArray, ranks: NDArray[np.int64]) -> FloatArray:
    """Distance of each design to its neighbors on the same front; infinite at the ends."""
    distances = np.zeros(len(objectives))
    for values in objectives.T:
        order = np.lexsort((values, ranks))
        front, sorted_values = ranks[order], values[order]
        starts = np.r_[True, front[1:] != front[:-1]]
        ends = np.r_[starts[1:], True]
        distances[order[starts | ends]] = np.inf
        number = np.cumsum(starts) - 1  # of the front, for every sorted design
        inside = np.flatnonzero(~(starts | ends))
        with np.errstate(invalid="ignore"):
            spans = (sorted_values[ends] - sorted_values[starts])[number[inside]]
            gaps = sorted_values[inside + 1] - sorted_values[inside - 1]
        usable = np.isfinite(spans) & (spans > 0.0)
        distances[order[inside[usable]]] += gaps[usable] / spans[usable]
    return distances
