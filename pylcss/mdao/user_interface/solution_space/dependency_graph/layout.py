# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Place the nodes of a dependency graph in columns, inputs on the left and outputs on the right."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import isotonic_regression

from pylcss.mdao.system_modeling.flow import without_feedback

__all__ = ["Layout", "place_nodes"]

_ROW_GAP, _COLUMN_GAP = 6.0, 90.0
_SWEEPS = 10


@dataclass(frozen=True)
class Layout:
    centers: dict[Hashable, tuple[float, float]]
    # Points that a line passes between its two nodes, where it crosses other columns
    bends: dict[tuple[Hashable, Hashable], list[tuple[float, float]]]
    feedback: frozenset[tuple[Hashable, Hashable]]


def place_nodes(
    sizes: Mapping[Hashable, tuple[float, float]],
    edges: Sequence[tuple[Hashable, Hashable]],
    last: Sequence[Hashable] = (),
) -> Layout:
    """Give every node a place next to what it is connected with.

    *sizes* holds width and height by node, *last* the nodes that go into the last column.
    The order inside a column follows the mean place of the neighbors, which leaves few
    crossings (Sugiyama, Tagawa, Toda, IEEE Trans. SMC 11(2), 1981).
    """
    forward = without_feedback(sizes, edges)
    column = _columns(sizes, forward, last)
    count = max(column.values(), default=0) + 1
    heights = {node: size[1] for node, size in sizes.items()}

    # A line across several columns gets a place in each of them, so that nodes make room for it.
    after: dict[Hashable, list[Hashable]] = {node: [] for node in sizes}
    before: dict[Hashable, list[Hashable]] = {node: [] for node in sizes}
    columns: list[list[Hashable]] = [[node for node in sizes if column[node] == index] for index in range(count)]
    passing: dict[tuple[Hashable, Hashable], list[Hashable]] = {}
    for source, target in forward:
        steps: list[Hashable] = [("bend", source, target, index) for index in range(column[source] + 1, column[target])]
        for index, bend in enumerate(steps, column[source] + 1):
            columns[index].append(bend)
            heights[bend] = 0.0
            after[bend], before[bend] = [], []
        passing[source, target] = steps
        chain = [source, *steps, target]
        for one, other in zip(chain, chain[1:]):
            after[one].append(other)
            before[other].append(one)

    middle: dict[Hashable, float] = {}
    for nodes in columns:
        _stack(nodes, heights, dict.fromkeys(nodes, 0.0), middle)
    for sweep in range(_SWEEPS):
        near = before if sweep % 2 == 0 else after
        for nodes in columns if sweep % 2 == 0 else reversed(columns):
            wanted = {node: _mean([middle[other] for other in near[node]], middle[node]) for node in nodes}
            nodes.sort(key=wanted.__getitem__)
            _stack(nodes, heights, wanted, middle)

    centers, left = {}, 0.0
    x_of = []
    for nodes in columns:
        width = max((sizes[node][0] for node in nodes if node in sizes), default=0.0)
        x_of.append(left + width / 2)
        centers.update({node: (left + width / 2, middle[node]) for node in nodes if node in sizes})
        left += width + _COLUMN_GAP
    return Layout(
        centers,
        {edge: [(x_of[bend[3]], middle[bend]) for bend in bends] for edge, bends in passing.items()},
        frozenset(set(edges) - set(forward)),
    )


def _columns(nodes, edges, last) -> dict[Hashable, int]:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    column: dict[Hashable, int] = {}
    for node in nx.topological_sort(graph):
        column[node] = max((column[source] + 1 for source in graph.predecessors(node)), default=0)
    furthest = max(column.values(), default=0)
    for node in last:
        if graph.out_degree(node) == 0 and graph.in_degree(node):
            column[node] = furthest
    return column


def _stack(ordered, heights, wanted, middle) -> None:
    """Stack a column in this order without overlaps, as near to the wanted heights as possible."""
    if not ordered:
        return
    size = np.array([heights[node] for node in ordered])
    distance = np.concatenate([[0.0], np.cumsum((size[:-1] + size[1:]) / 2 + _ROW_GAP)])
    places = isotonic_regression(np.array([wanted[node] for node in ordered]) - distance).x + distance
    middle.update(zip(ordered, places.tolist()))


def _mean(values: list[float], default: float) -> float:
    return sum(values) / len(values) if values else default
