# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check the systems of a model for mistakes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
from typing import Any

import networkx as nx

from .block_checks import check_blocks
from .block_order import connection_graph
from .block_properties import (
    INPUT_NODE,
    OUTPUT_NODE,
    GraphCompilationError,
    is_node,
    property_value,
    typed_limits,
)
from .compilation import ModelCompilationError, compile_systems
from .connections import connect_systems
from .findings import Findings, ValidationReport
from .flow import Link, calculation_steps
from .text_parser import text_errors
from .types import SystemRecord
from .unit_checks import compare_units, unit_of

Variables = dict[str, dict[str, Any]]  # name -> system -> block


def validate_systems(systems: Sequence[SystemRecord]) -> ValidationReport:
    """Check the wires, code, names and units, and the values that pass between systems."""

    findings = Findings()
    if not systems:
        findings.error("The model has no systems.")
        return findings.report()

    names = [str(system.get("name", "")).strip() for system in systems]
    for name, count in Counter(names).items():
        if count > 1:
            findings.error(f"{count} systems have the name {name!r}. Rename all but one.")

    inputs: Variables = defaultdict(dict)
    outputs: Variables = defaultdict(dict)
    flows: dict[str, nx.DiGraph] = {}
    for system, name in zip(systems, names):
        findings.system = name if len(systems) > 1 else ""
        nodes = _readable_blocks(system, findings)
        if nodes is None:
            continue
        flows[name] = connection_graph(nodes)
        check_blocks(nodes, findings)
        if (nodes or len(systems) > 1) and not any(is_node(node, OUTPUT_NODE) for node in nodes):
            findings.error("There is no quantity of interest yet.")
        for node in nodes:
            for kind, variables in ((INPUT_NODE, inputs), (OUTPUT_NODE, outputs)):
                if is_node(node, kind):
                    variables[str(property_value(node, "var_name"))].setdefault(name, node)

    findings.system = ""
    _check_ranges(inputs, outputs, findings)
    if len(systems) > 1:
        _check_shared_variables(inputs, outputs, findings)
        _note_loops_of_systems(flows, inputs, outputs, findings)
        if findings.report().is_valid:
            _note_shared_ranges(systems, findings)
    return findings.report()


def _readable_blocks(system: SystemRecord, findings: Findings) -> list[Any] | None:
    """The blocks of a system, or None if they are not what the text or the wires say."""

    problems = text_errors(system.get("text"))
    if problems:  # the graph is what the text said before them
        for problem in problems:
            findings.error(f"Line {problem.line} of the text: {problem.message}")
        return None
    nodes = list(system["graph"].all_nodes())
    try:
        connection_graph(nodes)
    except GraphCompilationError as exc:
        findings.error(exc)
        return None
    return nodes


def _check_ranges(inputs: Variables, outputs: Variables, findings: Findings) -> None:
    """Require a finite range for every design variable that no system calculates."""

    for name in sorted(inputs.keys() - outputs.keys()):
        try:
            limits = [tuple(map(float, typed_limits(node))) for node in inputs[name].values()]
        except GraphCompilationError:
            continue  # reported with the block
        if math.isinf(max(lower for lower, _ in limits)) or math.isinf(min(upper for _, upper in limits)):
            node = next(iter(inputs[name].values()))
            findings.error(f"Design variable {name!r} needs a lower and an upper bound.", node)


def _check_shared_variables(inputs: Variables, outputs: Variables, findings: Findings) -> None:
    """Compare the units of the variables that connect systems by their name."""

    for name, providers in sorted(outputs.items()):
        if len(providers) > 1:
            findings.error(f"More than one system calculates {name!r}: {', '.join(providers)}.")
    for name, users in sorted(inputs.items()):
        source, first = next(iter(outputs.get(name, users).items()))
        for target, node in users.items():
            if target != source:
                compare_units(unit_of(first), unit_of(node), f"{name!r} in {source} and {target}", findings)


def _note_shared_ranges(systems: Sequence[SystemRecord], findings: Findings) -> None:
    """Say which part of the ranges the analyses use if the systems do not agree."""

    try:
        connections = connect_systems(compile_systems(systems))
    except (ModelCompilationError, ValueError) as exc:
        findings.error(exc)
        return
    for shared in connections.ranges:
        unit = "" if shared.unit in ("", "-") else f" {shared.unit}"
        ranges = ", ".join(f"{low:g} to {high:g} in {system}" for system, low, high in shared.declared)
        findings.note(f"{shared.name!r} may be {ranges}. The analyses use the common part, "
                      f"{shared.lower:g} to {shared.upper:g}{unit}.")


def _note_loops_of_systems(
    flows: dict[str, nx.DiGraph], inputs: Variables, outputs: Variables, findings: Findings
) -> None:
    """Say which systems are coupled through their outputs."""

    links = nx.DiGraph()
    for name, users in inputs.items():
        for target, node in users.items():
            for source in outputs.get(name, {}):
                if source != target:
                    links.add_edge((source, name), (target, name))
            reached = nx.descendants(flows[target], node.id)
            for output, providers in outputs.items():
                if target in providers and providers[target].id in reached:
                    links.add_edge((target, name), (target, output))

    for step in calculation_steps(
        links.nodes, [Link(source, (source, target), target) for source, target in links.edges]
    ):
        if step.cuts:
            coupled = " and ".join(system for system in flows if any(system == place for place, _ in step.nodes))
            shared = ", ".join(dict.fromkeys(name for _, name in step.nodes))
            findings.note(f"{coupled} form a loop through {shared}, which is solved by iteration.")


__all__ = ["validate_systems"]
