# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Compile NodeGraphQt system graphs into executable Python source."""

from __future__ import annotations

from dataclasses import dataclass
import keyword
import re
from typing import Any

import networkx as nx

from .block_order import calculation_order, connection_graph, steps_for
from .block_properties import (
    BLOCK_NODE,
    INPUT_NODE,
    INTERMEDIATE_NODE,
    OUTPUT_NODE,
    RESERVED_NAMES,
    GraphCompilationError,
    as_bool,
    block_label,
    is_node,
    only_port,
    plot_color,
    property_value,
    require_identifier,
    single_source,
    typed_limits,
    typed_step,
)
from .codegen import (
    BodyWriter,
    block_function_source,
    cache_key,
    connected_value,
    emit_surrogate_loaders,
    loop_import,
    module_header,
)
from .flow import Step
from .types import InputSpec, OutputSpec


@dataclass(frozen=True)
class _Result:
    """A value that the generated function returns, and where it comes from."""

    name: str
    node: Any  # an output or an intermediate, or the function that calculates it
    port: Any = None  # of the function

    def needs(self, flow: nx.DiGraph) -> set[str]:
        """The blocks that have to run for it."""
        return nx.ancestors(flow, self.node.id) | ({self.node.id} if self.port is not None else set())

    def expression(self, values: dict[tuple[str, str], str]) -> str:
        if self.port is not None:
            return values[(self.node.id, self.port.name())]
        port = only_port(self.node.input_ports(), self.node, "input")
        return connected_value(values, single_source(port, self.node), self.node)


class GraphBuilder:
    """Convert a NodeGraphQt graph into a public model function."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.used_names: set[str] = set()

    def _sanitize_name(self, name: str) -> str:
        """Create a valid Python name from the name that the user gave."""

        clean = re.sub(r"\W+", "_", str(name).strip(), flags=re.UNICODE).strip("_")
        if not clean:
            clean = "block"
        if clean[0].isdigit():
            clean = f"_{clean}"
        if (
            keyword.iskeyword(clean)
            or clean in RESERVED_NAMES
            or re.fullmatch(r"system_function(?:_\d+)?", clean)
        ):
            clean = f"block_{clean}"
        return clean

    def _get_unique_name(self, base_name: str) -> str:
        clean = self._sanitize_name(base_name)
        candidate = clean
        suffix = 2
        while candidate in self.used_names:
            candidate = f"{clean}_{suffix}"
            suffix += 1
        self.used_names.add(candidate)
        return candidate

    def build_system_model(
        self,
        function_name: str = "system_function",
        *,
        inner_values: str | None = None,
    ) -> tuple[str, list[InputSpec], list[OutputSpec]]:
        """Build source plus input/output metadata for the graph.

        With ``inner_values``, the function also returns the intermediates and the results
        that only pass from function to function; the text is put before their names.
        """

        require_identifier(function_name, "function name")
        nodes = list(self.graph.all_nodes())
        input_nodes = [node for node in nodes if is_node(node, INPUT_NODE)]
        output_nodes = [node for node in nodes if is_node(node, OUTPUT_NODE)]
        if not output_nodes:
            raise GraphCompilationError("The model has no quantity of interest.")

        self.used_names = {function_name}

        inputs, input_names = self._collect_inputs(input_nodes)
        outputs, results = self._collect_outputs(output_nodes)
        if inner_values is not None:
            for spec, result in _inner_results(nodes, inner_values):
                outputs.append(spec)
                results.append(result)
        steps = calculation_order(nodes)
        blocks = [node for step in steps for node in step.nodes]

        lines = module_header("pylcss.mdao.system_modeling.compiler")
        lines += loop_import(steps)
        surrogate_names = emit_surrogate_loaders(lines, blocks)
        block_names: dict[str, str] = {}
        for block in blocks:
            if not is_node(block, BLOCK_NODE):
                continue
            block_name = self._get_unique_name(block.name())
            block_names[block.id] = block_name
            lines.extend(
                block_function_source(
                    block,
                    block_name,
                    surrogate_names.get(block.id),
                )
            )

        arguments = ", ".join(item["name"] for item in inputs)
        lines.append(f"def {function_name}({arguments}):")
        lines.extend(
            self._core_body(
                steps,
                input_nodes,
                results,
                input_names,
                block_names,
            )
        )
        # Separate evaluators execute only an output's upstream blocks. A cache
        # shared by merged calls prevents repeating a block for several outputs.
        flow = connection_graph(nodes)
        dependencies: dict[str, list[str]] = {}
        output_functions: dict[str, str] = {}
        for index, result in enumerate(results):
            ancestors = result.needs(flow)
            relevant_inputs = [node for node in input_nodes if node.id in ancestors]
            name = result.name
            dependencies[name] = [input_names[node.id] for node in relevant_inputs]
            evaluator = self._get_unique_name(f"_pylcss_output_{index}")
            values_name = self._get_unique_name("_pylcss_values")
            cache_name = self._get_unique_name("_pylcss_cache")
            output_functions[name] = evaluator
            lines.extend(["", f"def {evaluator}({values_name}, {cache_name}):"])
            for node in relevant_inputs:
                variable = input_names[node.id]
                lines.append(f"    {variable} = {values_name}[{variable!r}]")
            lines.extend(
                self._core_body(
                    steps_for(steps, ancestors),
                    relevant_inputs,
                    [result],
                    input_names,
                    block_names,
                    cache_name,
                )
            )
        step_inputs = {
            key: [input_names[node.id] for node in input_nodes if node.id in ancestors]
            for step in steps
            if (key := cache_key(step, block_names)) is not None
            for ancestors in [nx.ancestors(flow, step.nodes[0].id)]
        }
        entries = ", ".join(
            f"{name!r}: {function}" for name, function in output_functions.items()
        )
        lines.extend(
            [
                "",
                f"_OUTPUT_INPUTS = {dependencies!r}",
                f"_OUTPUT_FUNCTIONS = {{{entries}}}",
                f"_STEP_INPUTS = {step_inputs!r}",
            ]
        )

        source = "\n".join(lines).rstrip() + "\n"
        try:
            compile(source, f"<generated {function_name}>", "exec")
        except SyntaxError as exc:
            raise GraphCompilationError(
                f"The generated code is not valid at line {exc.lineno}: {exc.msg}."
            ) from exc
        return source, inputs, outputs

    def _collect_inputs(
        self,
        nodes: list[Any],
    ) -> tuple[list[InputSpec], dict[str, str]]:
        specs: list[InputSpec] = []
        names_by_id: dict[str, str] = {}
        for node in nodes:
            name = require_identifier(property_value(node, "var_name"), f"the design variable {node.name()!r}")
            self._reserve_interface_name(name)
            names_by_id[node.id] = name
            lower, upper = typed_limits(node)
            spec: InputSpec = {
                "name": name,
                "display_name": name,
                "label": block_label(node, name),
                "unit": property_value(node, "unit", "-"),
                "min": lower,
                "max": upper,
            }
            step = typed_step(node)
            if step is not None:
                spec["step"] = step
            specs.append(spec)
        return specs, names_by_id

    def _collect_outputs(
        self,
        nodes: list[Any],
    ) -> tuple[list[OutputSpec], list[_Result]]:
        specs: list[OutputSpec] = []
        results: list[_Result] = []
        for node in nodes:
            name = require_identifier(property_value(node, "var_name"), f"the quantity of interest {node.name()!r}")
            self._reserve_interface_name(name)
            results.append(_Result(name, node))
            lower, upper = typed_limits(node)
            specs.append(
                {
                    "name": name,
                    "display_name": name,
                    "label": block_label(node, name),
                    "unit": property_value(node, "unit", "-"),
                    "req_min": lower,
                    "req_max": upper,
                    "minimize": as_bool(property_value(node, "minimize", False)),
                    "maximize": as_bool(property_value(node, "maximize", False)),
                    "show_in_legend": as_bool(property_value(node, "show_in_legend", True)),
                    "color": plot_color(node),
                }
            )
        return specs, results

    def _reserve_interface_name(self, name: str) -> None:
        if name in self.used_names:
            raise GraphCompilationError(
                f"This variable name is used twice or reserved: {name!r}."
            )
        self.used_names.add(name)

    def _core_body(
        self,
        steps: list[Step],
        input_nodes: list[Any],
        results: list[_Result],
        input_names: dict[str, str],
        block_names: dict[str, str],
        cache_name: str | None = None,
    ) -> list[str]:
        writer = BodyWriter(block_names, self._get_unique_name, cache_name)
        for node in input_nodes:
            ports = list(node.output_ports())
            if not ports:
                raise GraphCompilationError(
                    f"Design variable {node.name()!r} has no port."
                )
            writer.values[(node.id, ports[0].name())] = input_names[node.id]
        lines = writer.lines(steps, [input_names[node.id] for node in input_nodes])

        entries = [f"{result.name!r}: {result.expression(writer.values)}" for result in results]
        lines.append(f"    return {{{', '.join(entries)}}}")
        return lines


def _inner_results(nodes: list[Any], prefix: str) -> list[tuple[OutputSpec, _Result]]:
    """The values that stay inside the model, in the order in which they are calculated."""

    found = []
    for node in (node for step in calculation_order(nodes) for node in step.nodes):
        if is_node(node, INTERMEDIATE_NODE):
            name = str(property_value(node, "var_name"))
            label, results = block_label(node, name), [_Result(f"{prefix}{name}", node)]
        else:
            label = ""
            results = [
                _Result(f"{prefix}{node.name()}.{port.name()}", node, port)
                for port in node.output_ports()
                if all(is_node(other.node(), BLOCK_NODE) for other in port.connected_ports())
            ]
        found += [
            ({"name": result.name, "label": label, "unit": str(property_value(node, "unit", "-")), "inner": True},
             result)
            for result in results
        ]
    return found


__all__ = ["GraphBuilder", "GraphCompilationError"]
