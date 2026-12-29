# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Tell which good designs belong to one connected region."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..contracts import BoolArray, FloatArray

_NEIGHBORS = 8
_LINES_PER_BATCH = 20
_POINT_SPACING = 0.01  # relative to the design range
_MIN_POINTS, _MAX_POINTS = 16, 64


def connected_regions(
    centers: FloatArray,
    good_designs: FloatArray,
    are_good: Callable[[FloatArray], BoolArray],
) -> tuple[list[int], list[int]]:
    """Return the region numbers of the box centers and of the good designs.

    Two of them share a region when a chain of straight lines, on which all tested
    designs are good, leads from one to the other. All designs are columns in coordinates
    that run from 0 to 1. A gap much narrower than the tested spacing can be missed, and
    a region with narrow bends can be taken for two.
    """
    designs = np.hstack((centers, good_designs))
    parent = list(range(designs.shape[1]))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    lines = _candidate_lines(designs, centers.shape[1])
    while lines:
        batch = []
        while lines and len(batch) < _LINES_PER_BATCH:
            first, second = lines.pop()
            if root(first) != root(second):
                batch.append((first, second))
        if not batch:
            break
        points = [_points_between(designs[:, i], designs[:, j]) for i, j in batch]
        good = are_good(np.hstack(points))
        ends = np.cumsum([part.shape[1] for part in points])[:-1]
        for (first, second), on_line in zip(batch, np.split(good, ends)):
            if np.all(on_line):
                parent[root(first)] = root(second)

    numbers: dict[int, int] = {}
    regions = [numbers.setdefault(root(node), len(numbers)) for node in range(len(parent))]
    return regions[: centers.shape[1]], regions[centers.shape[1] :]


def _candidate_lines(designs: FloatArray, box_count: int) -> list[tuple[int, int]]:
    """Return all pairs of boxes and pairs of near neighbors, the longest first."""
    distances = np.linalg.norm(designs[:, :, None] - designs[:, None, :], axis=0)
    np.fill_diagonal(distances, np.inf)
    pairs = {(i, j) for j in range(box_count) for i in range(j)}
    for node, row in enumerate(distances):
        for other in np.argsort(row, kind="stable")[:_NEIGHBORS]:
            if np.isfinite(row[other]):
                pairs.add((min(node, int(other)), max(node, int(other))))
    return sorted(pairs, key=lambda pair: (-distances[pair], pair))


def _points_between(start: FloatArray, end: FloatArray) -> FloatArray:
    steps = np.max(np.abs(end - start)) / _POINT_SPACING
    count = int(np.clip(np.ceil(steps), _MIN_POINTS, _MAX_POINTS))
    shares = np.arange(1, count + 1) / (count + 1)
    return start[:, None] + (end - start)[:, None] * shares


__all__ = ["connected_regions"]
