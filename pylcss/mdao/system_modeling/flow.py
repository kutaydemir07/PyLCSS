# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Order calculations, and find the loops in which each one needs the others."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import networkx as nx

__all__ = ["Link", "Step", "calculation_steps", "without_feedback"]


class Link(NamedTuple):
    """``target`` needs the ``value`` that ``source`` calculates."""

    source: Hashable
    value: Hashable
    target: Hashable


@dataclass(frozen=True)
class Step:
    """One calculation, or the calculations of a loop in the order of one pass.

    A loop starts from a guess for the values in ``cuts``. ``nodes`` calculates them
    anew.
    """

    nodes: tuple[Hashable, ...]
    cuts: tuple[Hashable, ...] = ()


def calculation_steps(
    nodes: Iterable[Hashable],
    links: Sequence[Link],
    *,
    wanted_cuts: Collection[Hashable] = (),
    good_cuts: Collection[Hashable] = (),
) -> list[Step]:
    """Put every calculation behind the ones it needs.

    A loop is cut at the values of ``wanted_cuts`` that it contains and then at as few
    others as possible, preferably at ``good_cuts``.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((link.source, link.target) for link in links)
    if nx.is_directed_acyclic_graph(graph):
        return [Step((node,)) for node in nx.topological_sort(graph)]

    place = {node: index for index, node in enumerate(graph)}
    parts = nx.condensation(graph)
    steps = []
    for part in nx.lexicographical_topological_sort(
        parts, key=lambda part: min(place[node] for node in parts.nodes[part]["members"])
    ):
        members = sorted(parts.nodes[part]["members"], key=place.__getitem__)
        inside = [link for link in links if link.source in members and link.target in members]
        steps.append(_loop_step(members, inside, wanted_cuts, good_cuts) if inside else Step(tuple(members)))
    return steps


def _loop_step(
    members: Sequence[Hashable],
    links: Sequence[Link],
    wanted_cuts: Collection[Hashable],
    good_cuts: Collection[Hashable],
) -> Step:
    values = list(dict.fromkeys(link.value for link in links))
    cuts = [value for value in values if value in wanted_cuts]
    while looped := _in_loops(members, links, cuts):
        choices = [link.value for link in links if {link.source, link.target} <= looped]
        cuts.append(
            min(
                (value for value in dict.fromkeys(choices) if value not in cuts),
                key=lambda value: (len(_in_loops(members, links, [*cuts, value])), value not in good_cuts),
            )
        )
    graph = _uncut(members, links, cuts)
    return Step(tuple(nx.topological_sort(graph)), tuple(cuts))


def _in_loops(
    members: Sequence[Hashable], links: Sequence[Link], cuts: Collection[Hashable]
) -> set[Hashable]:
    """The calculations that still need each other after the cuts."""
    graph = _uncut(members, links, cuts)
    return {
        node
        for part in nx.strongly_connected_components(graph)
        for node in part
        if len(part) > 1 or graph.has_edge(node, node)
    }


def _uncut(
    members: Sequence[Hashable], links: Sequence[Link], cuts: Collection[Hashable]
) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(members)
    graph.add_edges_from((link.source, link.target) for link in links if link.value not in cuts)
    return graph


def without_feedback(
    nodes: Iterable[Hashable], edges: Iterable[tuple[Hashable, Hashable]]
) -> list[tuple[Hashable, Hashable]]:
    """Leave out the edges that lead back, so that a drawing has a direction.

    A loop then starts, if possible, at a node that something outside of it feeds.
    """
    nodes, edges = list(nodes), list(dict.fromkeys(edges))
    links = [Link(source, (source, target), target) for source, target in edges]
    graph = nx.DiGraph(edges)
    part = {node: index for index, nodes_of in enumerate(nx.strongly_connected_components(graph)) for node in nodes_of}
    entries = {target for source, target in edges if part[source] != part[target]}
    place = {
        node: index
        for index, node in enumerate(
            node
            for step in calculation_steps(nodes, links, good_cuts={edge for edge in edges if edge[1] in entries})
            for node in step.nodes
        )
    }
    return [(source, target) for source, target in edges if place[source] < place[target]]
