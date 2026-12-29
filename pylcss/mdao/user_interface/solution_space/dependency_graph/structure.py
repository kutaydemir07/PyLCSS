# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Which variable of the model depends on which, read from the blocks of its systems."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from pylcss.mdao.system_modeling.block_properties import block_label
from pylcss.mdao.user_interface.name_column import says_more

__all__ = ["DependencyGraph", "Node", "read_systems"]

INPUT, BETWEEN, OUTPUT, FUNCTION = "input", "between", "output", "function"
_VARIABLES = ("com.pfd.input", "com.pfd.output", "com.pfd.intermediate")


@dataclass(frozen=True)
class Node:
    label: str
    is_function: bool = False
    title: str = ""  # of the block of a variable, if that says more than the name


@dataclass
class DependencyGraph:
    """Variables and functions; an edge leads from what is needed to what needs it."""

    nodes: dict[Hashable, Node] = field(default_factory=dict)
    edges: list[tuple[Hashable, Hashable]] = field(default_factory=list)
    outputs: frozenset[str] = frozenset()  # variables with this name are results of the model

    def __post_init__(self) -> None:
        self._network = nx.DiGraph()
        self._network.add_nodes_from(self.nodes)
        self._network.add_edges_from(self.edges)

    def role(self, key: Hashable) -> str:
        if self.nodes[key].is_function:
            return FUNCTION
        if self._network.in_degree(key) == 0:
            return INPUT
        if self.nodes[key].label in self.outputs or self._network.out_degree(key) == 0:
            return OUTPUT
        return BETWEEN

    def of_role(self, role: str) -> list[Hashable]:
        return [key for key in self.nodes if self.role(key) == role]

    def needed_by(self, key: Hashable) -> set[Hashable]:
        """Everything that the node depends on, directly or through others."""
        return nx.ancestors(self._network, key)

    def affected_by(self, key: Hashable) -> set[Hashable]:
        """Everything that depends on the node, directly or through others."""
        return nx.descendants(self._network, key)

    def unused_inputs(self) -> list[Hashable]:
        """Inputs that no output depends on."""
        outputs = set(self.of_role(OUTPUT))
        return [key for key in self.of_role(INPUT) if not outputs & self.affected_by(key)]

    def variables(self) -> list[str]:
        return sorted({node.label for node in self.nodes.values() if not node.is_function}, key=str.casefold)

    def around(self, variable: str) -> DependencyGraph:
        """The part of the graph that is connected with a variable."""
        kept = set()
        for key, node in self.nodes.items():
            if node.label == variable and not node.is_function:
                kept |= {key} | self.needed_by(key) | self.affected_by(key)
        return DependencyGraph(
            {key: node for key, node in self.nodes.items() if key in kept},
            [edge for edge in self.edges if kept.issuperset(edge)],
            self.outputs,
        )

    def as_network(self) -> nx.DiGraph:
        """A copy with plain names, for a file that other programs read."""
        names, taken = {}, set()
        for key, node in self.nodes.items():
            name, number = node.label, 1
            while name in taken:
                number += 1
                name = f"{node.label} ({number})"
            names[key] = name
            taken.add(name)
        network = nx.DiGraph()
        for key, name in names.items():
            network.add_node(name, kind=self.role(key))
        network.add_edges_from((names[source], names[target]) for source, target in self.edges)
        return network


def read_systems(systems: Iterable[Mapping[str, Any]], outputs: Collection[str] = ()) -> DependencyGraph:
    """Read the blocks of the systems.

    Inputs and outputs with the same name are one variable, as in the merged model. A value
    that one function hands to another without a variable block is named like its port.
    """
    nodes: dict[Hashable, Node] = {}
    edges: dict[tuple[Hashable, Hashable], None] = {}
    for place, system in enumerate(systems):
        blocks = system["graph"].all_nodes()
        keys = {block.id: _key(place, block) for block in blocks}
        for block in blocks:
            is_function = not block.type_.startswith(_VARIABLES)
            label = block.name() if is_function else str(block.get_property("var_name") or block.name())
            title = "" if is_function else block_label(block, label)
            node = Node(label, is_function, title if says_more(title, label) else "")
            if not nodes.setdefault(keys[block.id], node).title:
                nodes[keys[block.id]] = node
        for block in blocks:
            for port in block.output_ports():
                for target_port in port.connected_ports():
                    source, target = keys[block.id], keys[target_port.node().id]
                    if nodes[source].is_function and nodes[target].is_function:
                        value = (source, port.name())
                        nodes.setdefault(value, Node(port.name()))
                        edges[source, value] = None
                        source = value
                    if source != target:
                        edges[source, target] = None
    return DependencyGraph(nodes, list(edges), frozenset(outputs))


def _key(place: int, block: Any) -> Hashable:
    if block.type_.startswith(("com.pfd.input", "com.pfd.output")):
        return str(block.get_property("var_name") or block.name())
    return place, block.id
