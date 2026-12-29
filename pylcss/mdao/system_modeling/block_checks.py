# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check the blocks of one system: names, limits, code, wires and loops."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.util import find_spec
import sys
from typing import Any

from .block_order import calculation_order, loop_label
from .block_properties import (
    BLOCK_NODE,
    INPUT_NODE,
    INTERMEDIATE_NODE,
    OUTPUT_NODE,
    GraphCompilationError,
    block_code,
    is_node,
    property_value,
    require_identifier,
    single_source,
    surrogate_path,
    typed_limits,
    typed_start,
    typed_step,
)
from .codegen import block_function_source, unbound_outputs
from .findings import Findings
from .model import resolve_surrogate_path
from .unit_checks import check_units_at_wires, unit_of
from .units import UnitError, check_unit

_KINDS = {
    INPUT_NODE: "design variable", OUTPUT_NODE: "quantity of interest", INTERMEDIATE_NODE: "intermediate variable",
}


def check_blocks(nodes: Sequence[Any], findings: Findings) -> None:
    """Report what is wrong inside one system."""

    named: dict[str, list[Any]] = defaultdict(list)
    for node in nodes:
        kind = next((name for prefix, name in _KINDS.items() if is_node(node, prefix)), None)
        if kind:
            _check_variable(node, kind, findings)
            named[property_value(node, "var_name")].append(node)
        elif is_node(node, BLOCK_NODE):
            _check_function(node, findings)
        if not is_node(node, INPUT_NODE):
            _check_wires(node, findings)
        elif not any(port.connected_ports() for port in node.output_ports()):
            findings.warning(f"Design variable {node.name()!r} is not used.", node)
    for name, users in named.items():
        if name and len(users) > 1:
            findings.error(f"{len(users)} blocks have the name {name!r}. Rename all but one.", users[-1])
    check_units_at_wires(nodes, findings)
    _check_loops(nodes, findings)


def _check_variable(node: Any, kind: str, findings: Findings) -> None:
    with _reported(node, findings):
        require_identifier(property_value(node, "var_name"), f"the {kind} {node.name()!r}")
    with _reported(node, findings):
        check_unit(unit_of(node))
    with _reported(node, findings):
        if is_node(node, INTERMEDIATE_NODE):
            typed_start(node)
        else:
            typed_limits(node)
            typed_step(node)


@contextmanager
def _reported(node: Any, findings: Findings) -> Iterator[None]:
    try:
        yield
    except GraphCompilationError as exc:
        findings.error(exc, node)
    except UnitError as exc:
        findings.error(f"{node.name()!r}: {exc}", node)


def _check_wires(node: Any, findings: Findings) -> None:
    for port in node.input_ports():
        with _reported(node, findings):
            single_source(port, node)


def _check_function(node: Any, findings: Findings) -> None:
    try:
        path = surrogate_path(node)
        source = "\n".join(block_function_source(node, "_check_block", "_surrogate" if path else None))
        if path:
            resolve_surrogate_path(path)
            return
        if not block_code(node).strip():
            findings.error(f"{node.name()!r} has no code yet.", node)
            return
        missing = unbound_outputs(node)
    except (GraphCompilationError, OSError) as exc:
        findings.error(exc, node)
        return
    if missing:
        findings.warning(f"{node.name()!r} may not calculate {', '.join(missing)}.", node)
    for package in _missing_packages(source):
        findings.warning(f"{node.name()!r} needs the Python package {package}, which is not installed.", node)


def _missing_packages(source: str) -> list[str]:
    """Name the packages that a function uses but this Python does not have."""

    required: set[str] = set()
    for item in ast.walk(ast.parse(source)):
        if isinstance(item, ast.Import):
            required.update(alias.name.partition(".")[0] for alias in item.names)
        elif isinstance(item, ast.ImportFrom) and item.module and not item.level:
            required.add(item.module.partition(".")[0])
        elif isinstance(item, ast.Name) and item.id == "cad":
            # Every CAE study builds its geometry with CadQuery.
            required.add("cadquery")
    return sorted(
        name for name in required if name not in sys.modules and find_spec(name) is None
    )


def _check_loops(nodes: Sequence[Any], findings: Findings) -> None:
    """Say which blocks are coupled; at least one of them has to be a function."""

    try:
        steps = calculation_order(list(nodes))
    except GraphCompilationError:
        return  # a start value that is no number, already reported
    for step in steps:
        if not step.cuts:
            continue
        if any(is_node(node, BLOCK_NODE) for node in step.nodes):
            findings.note(f"The loop {loop_label(step.nodes)} is solved by iteration.", step.nodes[0])
        else:
            findings.error(f"The loop {loop_label(step.nodes)} has no function that calculates a value.",
                           step.nodes[0])


__all__ = ["check_blocks"]
