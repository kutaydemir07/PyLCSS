# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a system consists of, read from its graph and free of the way it is shown."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import re
import textwrap
from typing import Any

from .block_properties import (
    BLOCK_NODE,
    INPUT_NODE,
    INTERMEDIATE_NODE,
    OUTPUT_NODE,
    as_bool,
    block_code,
    is_node,
    property_value,
)

__all__ = [
    "Endpoint",
    "Function",
    "Item",
    "Key",
    "SystemDescription",
    "Variable",
    "describe",
    "described_nodes",
    "endpoint",
    "limit_text",
    "match_items",
    "normal_code",
]

INPUT, INTERMEDIATE, OUTPUT, FUNCTION = "input", "intermediate", "output", "function"  # kinds of items
NO_UNIT, NO_LOWER, NO_UPPER = "-", "-inf", "inf"
ROLES = ("minimize", "maximize")

Key = tuple[str, str]  # kind and name of an item
Endpoint = tuple[Key, str]  # an item and its port; variables have one port, ""


@dataclass(frozen=True)
class Variable:
    """A design variable, an intermediate variable or a quantity of interest.

    ``label`` is a title other than its name, ``step`` the distance of the values that a
    design variable may take, ``start`` the first guess for an intermediate in a loop.
    """

    kind: str
    name: str
    unit: str = NO_UNIT
    lower: str = NO_LOWER
    upper: str = NO_UPPER
    role: str = ""
    label: str = ""
    step: str = ""
    start: str = ""

    @property
    def key(self) -> Key:
        return self.kind, self.name


@dataclass(frozen=True)
class Function:
    """A function with the names of its ports and its Python code."""

    name: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    code: str = ""
    surrogate: bool = False

    @property
    def kind(self) -> str:
        return FUNCTION

    @property
    def key(self) -> Key:
        return FUNCTION, self.name


Item = Variable | Function


@dataclass(frozen=True)
class SystemDescription:
    """Items in reading order, and the source of every port that has one."""

    items: tuple[Item, ...] = ()
    wires: Mapping[Endpoint, Endpoint] = field(default_factory=dict)


def describe(graph: Any) -> SystemDescription:
    """Describe the blocks and wires of a graph."""
    return _description(described_nodes(graph))


def described_nodes(graph: Any) -> list[tuple[Item, Any]]:
    """Return each block with its description: inputs, then functions, then outputs."""
    nodes = [node for node in graph.all_nodes() if _kind(node) is not None]
    variables = [node for node in nodes if _kind(node) != FUNCTION]
    functions = [node for node in _in_order_of_use(nodes) if _kind(node) != INPUT and _kind(node) != OUTPUT]
    ordered = [
        *(node for node in variables if _kind(node) == INPUT),
        *functions,
        *(node for node in variables if _kind(node) == OUTPUT),
    ]
    variable_names = {node.name() for node in variables}
    function_names = [node.name() for node in nodes if _kind(node) == FUNCTION]
    taken: set[str] = set()
    described: list[tuple[Item, Any]] = []
    for node in ordered:
        if _kind(node) == FUNCTION:
            name = _function_name(node.name(), variable_names, function_names, taken)
            taken.add(name)
            described.append((_describe_function(node, name), node))
        else:
            described.append((_describe_variable(node), node))
    return described


def _description(described: Sequence[tuple[Item, Any]]) -> SystemDescription:
    items = {node.id: item for item, node in described}
    wires: dict[Endpoint, Endpoint] = {}
    for item, node in described:
        for port in node.input_ports():
            for source in list(port.connected_ports())[:1]:
                provider = items.get(source.node().id)
                if provider is not None:
                    wires[endpoint(item, port.name())] = endpoint(provider, source.name())
    return SystemDescription(tuple(item for item, _node in described), wires)


def endpoint(item: Item, port: str) -> Endpoint:
    return item.key, port if isinstance(item, Function) else ""


def _kind(node: Any) -> str | None:
    kinds = ((INPUT_NODE, INPUT), (OUTPUT_NODE, OUTPUT), (INTERMEDIATE_NODE, INTERMEDIATE), (BLOCK_NODE, FUNCTION))
    return next((kind for prefix, kind in kinds if is_node(node, prefix)), None)


def _in_order_of_use(nodes: Sequence[Any]) -> list[Any]:
    """Sources before the blocks that use them, otherwise as given; loops end the order."""
    waiting = {node.id: node for node in nodes}
    sources = {
        node.id: {source.node().id for port in node.input_ports() for source in port.connected_ports()}
        for node in nodes
    }
    ordered: list[Any] = []
    while waiting:
        ready = next((node for key, node in waiting.items() if not sources[key] & waiting.keys()), None)
        ready = ready or next(iter(waiting.values()))
        ordered.append(waiting.pop(ready.id))
    return ordered


def _describe_variable(node: Any) -> Variable:
    kind = _kind(node)
    name = str(property_value(node, "var_name", node.name()))
    # The canvas numbers equal titles, so "mass 1" is the variable mass as well.
    label = "" if re.fullmatch(rf"{re.escape(name)}( \d+)?", node.name()) else node.name()
    unit = str(property_value(node, "unit", NO_UNIT)).strip() or NO_UNIT
    if kind == INTERMEDIATE:
        return Variable(kind, name, unit, label=label, start=str(property_value(node, "start", "")).strip())
    low, high = ("min", "max") if kind == INPUT else ("req_min", "req_max")
    role = ""
    if kind == OUTPUT:
        flags = (as_bool(property_value(node, flag, False)) for flag in ROLES)
        role = next((name for name, on in zip(ROLES, flags) if on), "")
    lower = limit_text(property_value(node, low, ""), NO_LOWER)
    upper = limit_text(property_value(node, high, ""), NO_UPPER)
    varies = kind == INPUT and lower != upper
    step = str(property_value(node, "step", "")).strip() if varies else ""
    return Variable(kind, name, unit, lower, upper, role, label, step)


def limit_text(value: Any, unlimited: str) -> str:
    text = str(value).strip()
    try:
        return unlimited if not text or float(text) == float(unlimited) else text
    except ValueError:
        return text


def _describe_function(node: Any, name: str) -> Function:
    return Function(
        name,
        tuple(port.name() for port in node.input_ports()),
        tuple(port.name() for port in node.output_ports()),
        normal_code(block_code(node)),
        as_bool(property_value(node, "use_surrogate", False)),
    )


def _function_name(name: str, variables: set[str], functions: Sequence[str], taken: set[str]) -> str:
    """The title of a function without the number that keeps it apart from a variable."""
    numbered = re.fullmatch(r"(.+) \d+", name)
    if numbered and numbered[1] in variables and numbered[1] not in functions:
        name = numbered[1]
    unique, number = name, 2
    while unique in taken:
        unique, number = f"{name} {number}", number + 1
    return unique


def normal_code(code: str) -> str:
    """The code without what Python does not see: line ends, common indent, last blanks."""
    return textwrap.dedent(code.replace("\r\n", "\n").replace("\r", "\n")).rstrip()


def match_items(old: Sequence[Item], new: Sequence[Item]) -> dict[int, int]:
    """Say which old item each new one continues, by their places in the lists.

    Equal names belong together. Of the rest, an item that differs only in its name
    was renamed, and so was the only one of its kind that is left on both sides.
    """
    matched: dict[int, int] = {}
    free = list(range(len(old)))

    def pair(same) -> None:
        for place, item in enumerate(new):
            if place not in matched:
                found = next((other for other in free if same(old[other], item)), None)
                if found is not None:
                    matched[place] = found
                    free.remove(found)

    pair(lambda first, second: first.key == second.key)
    pair(lambda first, second: first.kind == second.kind and replace(first, name=second.name) == second)
    for kind in (INPUT, INTERMEDIATE, FUNCTION, OUTPUT):
        left = [place for place in free if old[place].kind == kind]
        added = [place for place, item in enumerate(new) if item.kind == kind and place not in matched]
        if len(left) == len(added) == 1:
            matched[added[0]] = left[0]
            free.remove(left[0])
    return matched
