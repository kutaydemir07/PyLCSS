# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Helpers that generate the Python code of a model."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import textwrap
from typing import Any

from pylcss.mdao.trust import file_digest

from .block_order import loop_label
from .block_properties import (
    BLOCK_NODE,
    INTERMEDIATE_NODE,
    GraphCompilationError,
    block_code,
    is_node,
    only_port,
    property_value,
    require_identifier,
    single_source,
    surrogate_path,
    typed_start,
)
from .flow import Step
from .function_code import unassigned_outputs
from .loop_solver import DEFAULT_START
from .model import resolve_surrogate_path
from .units import UnitError, conversion_expression

__all__ = [
    "BodyWriter",
    "block_function_source",
    "cache_key",
    "connected_value",
    "emit_surrogate_loaders",
    "loop_import",
    "module_header",
    "unbound_outputs",
]


def module_header(generator: str) -> list[str]:
    """Return the imports that every generated module starts with."""

    return [
        "import math",
        "import os",
        "import numpy as np",
        "from pylcss.cae.studies import runtime as cad",
        "from pylcss.mdao.system_modeling.function_block import FunctionBlock as _FunctionBlock",
        "",
        f"# Written by {generator}.",
        "BASE_DIR = os.path.dirname(os.path.abspath(__file__))",
        "",
    ]


def block_function_source(
    block: Any,
    function_name: str,
    surrogate_name: str | None,
) -> list[str]:
    input_names = [
        require_identifier(port.name(), f"an input of {block.name()!r}")
        for port in block.input_ports()
    ]
    output_names = [
        require_identifier(port.name(), f"an output of {block.name()!r}")
        for port in block.output_ports()
    ]
    for direction, names in (("input", input_names), ("output", output_names)):
        duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
        if duplicates:
            raise GraphCompilationError(
                f"{block.name()!r} has more than one {direction} with the name {', '.join(duplicates)}."
            )

    lines = [f"def {function_name}({', '.join(input_names)}):"]
    if surrogate_name is not None and not (input_names and output_names):
        raise GraphCompilationError(
            f"The surrogate of {block.name()!r} needs inputs and outputs."
        )
    if surrogate_name is not None and not _has_code(block):
        # Trained on measured data, so there is no function behind it.
        lines.append(f"    return {surrogate_name}.predict({', '.join(input_names)})")
    else:
        user_code = block_code(block)
        lines.extend(textwrap.indent(user_code or "pass", "    ").splitlines())
        if output_names:
            lines.append(f"    return {', '.join(output_names)}")
        else:
            lines.append("    return None")
        lines.append(f"{function_name} = _FunctionBlock({function_name}, {block.name()!r})")
        if surrogate_name is not None:
            lines.append(
                f"{function_name} = {surrogate_name}.stand_in_for({function_name})"
            )
    try:
        compile("\n".join(lines), f"<block {block.name()}>", "exec")
    except SyntaxError as exc:
        # The first source line is the ``def`` added above the user's code.
        raise GraphCompilationError(
            f"{block.name()!r}, line {(exc.lineno or 1) - 1} of the code: {exc.msg}."
        ) from exc
    lines.append("")
    return lines


@dataclass
class BodyWriter:
    """Writes the calls of the blocks and remembers the name of every value."""

    block_names: Mapping[str, str]
    unique_name: Callable[[str], str]
    cache_name: str | None = None
    values: dict[tuple[str, str], str] = field(default_factory=dict)

    def lines(self, steps: Iterable[Step], inputs: Sequence[str] = ()) -> list[str]:
        """Write the steps; ``inputs`` are the variables that may hold many designs."""

        lines: list[str] = []
        for step in steps:
            if step.cuts:
                lines += self._loop_lines(step, inputs)
            else:
                lines += self._node_lines(step.nodes[0], self.cache_name)
        return lines

    def _node_lines(self, node: Any, cache_name: str | None = None) -> list[str]:
        if is_node(node, INTERMEDIATE_NODE):
            source = single_source(only_port(node.input_ports(), node, "input"), node)
            expression = connected_value(self.values, source, node)
            variable = self.unique_name(
                require_identifier(
                    property_value(node, "var_name"), f"the intermediate variable {node.name()!r}"
                )
            )
            output = only_port(node.output_ports(), node, "output")
            self.values[(node.id, output.name())] = variable
            return [f"    {variable} = {expression}"]

        function = self.block_names[node.id]
        call = f"{function}({', '.join(self.arguments(node))})"
        results: list[str] = []
        for port in node.output_ports():
            require_identifier(port.name(), f"an output of {node.name()!r}")
            result = self.unique_name(f"{function}_{port.name()}")
            results.append(result)
            self.values[(node.id, port.name())] = result
        lines = []
        if cache_name is not None:
            lines.append(f"    if {function!r} not in {cache_name}:")
            lines.append(f"        {cache_name}[{function!r}] = {call}")
            call = f"{cache_name}[{function!r}]"
        lines.append(f"    {', '.join(results)} = {call}" if results else f"    {call}")
        return lines

    def _loop_lines(self, step: Step, inputs: Sequence[str]) -> list[str]:
        """Write one iteration of the loop as a function and let the solver call it."""

        starts, guesses = [], []
        for node_id, port in step.cuts:
            node = next(node for node in step.nodes if node.id == node_id)
            start = typed_start(node) if is_node(node, INTERMEDIATE_NODE) else None
            starts.append(DEFAULT_START if start is None else start)
            require_identifier(port, f"an output of {node.name()!r}")
            guesses.append(self.unique_name(f"{port}_guess"))
            self.values[(node_id, port)] = guesses[-1]
        body = [line for node in step.nodes for line in self._node_lines(node)]
        new = [self.values[cut] for cut in step.cuts]
        members = {node.id for node in step.nodes}
        results = [name for (node_id, _port), name in self.values.items() if node_id in members]

        one_pass = self.unique_name("_loop_pass")
        lines = [
            f"    def {one_pass}({', '.join(guesses)}):",
            *(f"    {line}" for line in body),
            f"        return {_tuple_text(new)}, {_tuple_text(results)}",
        ]
        call = (
            f"_solve_loop({one_pass}, {_tuple_text(map(repr, starts))}, "
            f"{loop_label(step.nodes)!r}, {_tuple_text(inputs)})"
        )
        if self.cache_name is not None:
            key = cache_key(step, self.block_names)
            lines = [
                f"    if {key!r} not in {self.cache_name}:",
                *(f"    {line}" for line in lines),
                f"        {self.cache_name}[{key!r}] = {call}",
            ]
            call = f"{self.cache_name}[{key!r}]"
        return [*lines, f"    {_tuple_text(results)} = {call}"]

    def arguments(self, block: Any) -> list[str]:
        """The values that reach the inputs of a block."""

        return [
            connected_value(self.values, single_source(port, block), block)
            for port in block.input_ports()
        ]


def cache_key(step: Step, block_names: Mapping[str, str]) -> str | None:
    """The key under which the evaluators of single outputs share the results of a step."""

    first = step.nodes[0]
    name = block_names.get(first.id)
    if step.cuts:
        return f"loop {name or repr(property_value(first, 'var_name'))}"
    return name


def loop_import(steps: Iterable[Step]) -> list[str]:
    """Return the import that a module with loops needs."""

    if not any(step.cuts for step in steps):
        return []
    return ["from pylcss.mdao.system_modeling.loop_solver import solve_loop as _solve_loop", ""]


def _tuple_text(names: Iterable[str]) -> str:
    names = list(names)
    return f"({', '.join(names)}{',' if len(names) == 1 else ''})"


def connected_value(
    values: dict[tuple[str, str], str],
    source_port: Any,
    target_node: Any,
) -> str:
    source_node = source_port.node()
    key = (source_node.id, source_port.name())
    try:
        expression = values[key]
    except KeyError as exc:
        raise GraphCompilationError(
            f"There is no value from {source_node.name()!r}.{source_port.name()}."
        ) from exc

    source_unit = property_value(source_node, "unit", "-")
    target_unit = property_value(target_node, "unit", "-")
    try:
        return conversion_expression(expression, source_unit, target_unit)
    except UnitError as exc:
        raise GraphCompilationError(str(exc)) from exc


def _has_code(block: Any) -> bool:
    """Whether the block computes its outputs by itself."""
    try:
        return not unbound_outputs(block)
    except GraphCompilationError:
        return False


def unbound_outputs(block: Any) -> list[str]:
    """Find outputs that the code never assigns; code that assigns them dynamically is accepted."""

    block_function_source(block, "_check_block", None)  # reports names and code that are not valid
    return unassigned_outputs(
        block_code(block),
        [port.name() for port in block.input_ports()],
        [port.name() for port in block.output_ports()],
    )


def emit_surrogate_loaders(
    lines: list[str], blocks: list[Any], *, exclude: set[str] | None = None
) -> dict[str, str]:
    """Write the calls that load the surrogates of the blocks.

    The file digest makes a retrained file a new model and lets the loader refuse
    a file that was exchanged after the build.
    """

    selected = [
        (block, surrogate_path(block))
        for block in blocks
        if is_node(block, BLOCK_NODE) and block.id not in (exclude or set())
    ]
    selected = [(block, path) for block, path in selected if path is not None]
    if not selected:
        return {}
    lines.extend(
        [
            "from pylcss.mdao.system_modeling.model import load_surrogate",
            "from pylcss.mdao.system_modeling.surrogate_block import SurrogateBlock",
            "",
        ]
    )
    names = {}
    for number, (block, path) in enumerate(selected, start=1):
        name = f"_surrogate_{number}"
        digest = file_digest(resolve_surrogate_path(path))
        ports = (
            [port.name() for port in block.input_ports()],
            [port.name() for port in block.output_ports()],
        )
        lines.extend(
            [
                f"{name} = SurrogateBlock(",
                f"    load_surrogate({path!r}, BASE_DIR, {digest!r}, {ports!r}),",
                f"    {path!r},",
                f"    {len(ports[1])},",
                ")",
            ]
        )
        names[block.id] = name
    lines.append("")
    return names
