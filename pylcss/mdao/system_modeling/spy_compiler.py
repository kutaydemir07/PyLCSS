# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Generate the code that samples one block for a surrogate."""

from __future__ import annotations

from typing import Any

import networkx as nx

from .block_order import calculation_order, connection_graph, steps_for
from .block_properties import BLOCK_NODE, GraphCompilationError, is_node, require_identifier
from .codegen import BodyWriter, block_function_source, emit_surrogate_loaders, loop_import, module_header
from .flow import Step


def build_spy_model(
    nodes: list[Any],
    input_nodes: list[Any],
    target_node_id: str,
    function_name: str = "spy_model",
) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    """Return source that captures one target block's inputs and outputs."""

    require_identifier(function_name, "spy function")
    node_by_id = {node.id: node for node in nodes}
    target = node_by_id.get(target_node_id)
    if target is None:
        raise GraphCompilationError(f"The function block {target_node_id!r} was not found.")
    if not is_node(target, BLOCK_NODE):
        raise GraphCompilationError("Only function blocks can have a surrogate.")

    input_ports = list(target.input_ports())
    output_ports = list(target.output_ports())
    if not input_ports or not output_ports:
        raise GraphCompilationError("The function block needs inputs and outputs.")
    spy_inputs = [{"name": port.name()} for port in input_ports]
    spy_outputs = [{"name": port.name()} for port in output_ports]

    needed = nx.ancestors(connection_graph(nodes), target_node_id) | {target_node_id}
    steps = steps_for(calculation_order(nodes), needed)
    ordered_blocks = [node for step in steps for node in step.nodes]
    lines = module_header("pylcss.mdao.system_modeling.spy_compiler")
    lines += loop_import(steps)
    surrogate_names = emit_surrogate_loaders(
        lines, ordered_blocks, exclude={target_node_id}
    )
    function_names: dict[str, str] = {}
    for block in ordered_blocks:
        if not is_node(block, BLOCK_NODE):
            continue
        block_name = f"_spy_block_{len(function_names) + 1}"
        function_names[block.id] = block_name
        lines.extend(
            block_function_source(
                block,
                block_name,
                surrogate_names.get(block.id),
            )
        )

    lines.extend(
        _spy_function_source(
            function_name,
            steps,
            input_nodes,
            target,
            function_names,
        )
    )
    source = "\n".join(lines).rstrip() + "\n"
    try:
        compile(source, f"<generated {function_name}>", "exec")
    except SyntaxError as exc:
        raise GraphCompilationError(
            f"The generated code is not valid at line {exc.lineno}: {exc.msg}."
        ) from exc
    return source, spy_inputs, spy_outputs


def _spy_function_source(
    function_name: str,
    steps: list[Step],
    input_nodes: list[Any],
    target: Any,
    function_names: dict[str, str],
) -> list[str]:
    lines = [
        f"def {function_name}(*args):",
        f"    if len(args) != {len(input_nodes)}:",
        "        raise ValueError(",
        f"            'Expected {len(input_nodes)} system inputs, got ' + str(len(args))",
        "        )",
    ]
    inputs = [f"_system_input_{index}" for index in range(len(input_nodes))]
    taken = {function_name, *inputs, *function_names.values()}

    def unique_name(name: str) -> str:
        unique, number = name, 2
        while unique in taken:
            unique, number = f"{name}_{number}", number + 1
        taken.add(unique)
        return unique

    writer = BodyWriter(function_names, unique_name)
    for index, node in enumerate(input_nodes):
        outputs = list(node.output_ports())
        if not outputs:
            raise GraphCompilationError(
                f"Design variable {node.name()!r} has no port."
            )
        lines.append(f"    {inputs[index]} = args[{index}]")
        writer.values[(node.id, outputs[0].name())] = inputs[index]

    # The target needs everything else, so it runs last, alone or as part of a loop.
    lines += writer.lines(steps, inputs)
    captured_inputs = ", ".join(
        f"'input_{index}': {value}" for index, value in enumerate(writer.arguments(target))
    )
    captured_outputs = ", ".join(
        f"'output_{index}': {writer.values[(target.id, port.name())]}"
        for index, port in enumerate(target.output_ports())
    )
    lines.append(f"    return {{{captured_inputs}}}, {{{captured_outputs}}}")
    return lines


__all__ = ["build_spy_model"]
