# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The order in which the blocks of a system run, and its loops."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import networkx as nx

from .block_properties import BLOCK_NODE, INTERMEDIATE_NODE, GraphCompilationError, is_node, typed_start
from .flow import Link, Step, calculation_steps

__all__ = ["calculation_order", "connection_graph", "loop_label", "steps_for"]


def connection_graph(nodes: list[Any]) -> nx.DiGraph:
    """The connections of a graph; references to missing nodes are an error."""

    graph = nx.DiGraph()
    node_by_id = {node.id: node for node in nodes}
    if len(node_by_id) != len(nodes):
        raise GraphCompilationError("Two blocks have the same id.")
    graph.add_nodes_from(node_by_id)
    for node in nodes:
        for port in node.output_ports():
            for connected in port.connected_ports():
                if connected.node().id not in node_by_id:
                    raise GraphCompilationError(
                        "A connection leads to a block that does not exist."
                    )
                graph.add_edge(node.id, connected.node().id)
    return graph


def calculation_order(nodes: list[Any]) -> list[Step]:
    """Return the blocks and intermediates in the order in which they run.

    Coupled blocks form one step. It is cut at the intermediates with a
    typed start value, otherwise wherever the fewest values have to be guessed.
    """

    connection_graph(nodes)  # rejects invalid references
    node_by_id = {node.id: node for node in nodes}
    intermediates = [node for node in nodes if is_node(node, INTERMEDIATE_NODE)]
    outputs = {node.id: (node.id, port.name()) for node in intermediates for port in node.output_ports()}
    steps = calculation_steps(
        node_by_id,
        [
            Link(node.id, (node.id, port.name()), connected.node().id)
            for node in nodes
            for port in node.output_ports()
            for connected in port.connected_ports()
        ],
        wanted_cuts={
            outputs[node.id] for node in intermediates if node.id in outputs and typed_start(node) is not None
        },
        good_cuts=set(outputs.values()),
    )
    return [
        Step(tuple(node_by_id[key] for key in step.nodes), step.cuts)
        for step in steps
        if is_node(node_by_id[step.nodes[0]], BLOCK_NODE)
        or is_node(node_by_id[step.nodes[0]], INTERMEDIATE_NODE)
    ]


def steps_for(steps: Iterable[Step], needed: set[str]) -> list[Step]:
    """Keep the steps with these nodes; a loop is needed as a whole."""

    return [step for step in steps if step.nodes[0].id in needed]


def loop_label(nodes: Sequence[Any]) -> str:
    """Name a loop by its functions, for messages."""

    names = [node.name() for node in nodes if is_node(node, BLOCK_NODE)] or [
        node.name() for node in nodes
    ]
    if len(names) > 4:
        names = [*names[:3], f"{len(names) - 3} more"]
    return "through " + " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
