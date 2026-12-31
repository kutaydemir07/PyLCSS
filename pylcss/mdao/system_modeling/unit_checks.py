# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check the units of the values that pass between blocks, systems and CAE studies."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import math
from typing import Any

from .block_properties import BLOCK_NODE, GraphCompilationError, is_node, property_value, surrogate_path
from .codegen import block_function_source
from .findings import Findings
from .units import (
    STUDY_RESULT_UNITS,
    UnitError,
    check_unit,
    conversion_assumption,
    conversion_parameters,
    is_ratio,
    is_specified_unit,
    mismatch,
    study_result_unit,
    study_setting_unit,
    units_compatible,
)


def check_units_at_wires(nodes: Sequence[Any], findings: Findings) -> None:
    """Compare the units at both ends of every wire."""

    for target in nodes:
        if is_node(target, BLOCK_NODE):
            _check_output_units(target, findings)
            _check_study_units(target, findings)
            continue
        for port in target.input_ports():
            for source in (connected.node() for connected in port.connected_ports()):
                if not is_node(source, BLOCK_NODE):
                    compare_units(unit_of(source), unit_of(target),
                                  f"{source.name()!r} to {target.name()!r}", findings, target)


def unit_of(node: Any) -> str:
    return str(property_value(node, "unit", "-"))


def compare_units(
    source: str, target: str, wire: str, findings: Findings, node: Any = None
) -> None:
    """Report units that do not fit, and say where a value is converted."""

    given = [unit for unit in (source, target) if is_specified_unit(unit)]
    try:
        for unit in given:
            check_unit(unit)
    except UnitError:
        return  # reported with the block
    try:
        if len(given) == 1 and not is_ratio(given[0]):
            findings.warning(f"{wire}: only one of them has a unit, {given[0]}. Give both a unit.", node)
            return
        if not units_compatible(source, target):
            findings.error(f"{wire}: {mismatch(source, target)}", node)
            return
        converts = conversion_parameters(source, target) != (1.0, 0.0)
    except UnitError as exc:
        findings.error(f"{wire}: {exc}", node)
        return
    if converts:
        findings.note(f"{wire}: the value is converted from {source} to {target}.", node)
    assumption = conversion_assumption(source, target)
    if assumption is not None:
        findings.warning(f"{wire}: {assumption}.", node)


def _check_output_units(block: Any, findings: Findings) -> None:
    """A result is one number, so it cannot be in two units at once."""

    for port in block.output_ports():
        users = [
            (str(property_value(connected.node(), "var_name")), unit)
            for connected in port.connected_ports()
            if is_specified_unit(unit := unit_of(connected.node()))
        ]
        for name, unit in users[1:]:
            first_name, first_unit = users[0]
            if not _same_unit(first_unit, unit):
                findings.error(
                    f"{block.name()!r} returns {port.name()} as one number, but {first_name} is in "
                    f"{first_unit} and {name} in {unit}. Give both the same unit, or connect one of "
                    "them behind an intermediate variable.", block)
                break


def _check_study_units(block: Any, findings: Findings) -> None:
    """Warn when a value crosses to or from a CAE study in another unit.

    Only values that the code passes on as they are count: any arithmetic may be
    the conversion.
    """
    try:
        if surrogate_path(block):
            return
        source = block_function_source(block, "_check_block", None)
        tree = ast.parse("\n".join(source))
    except GraphCompilationError:
        return  # reported with the block itself
    sent, returned = _study_values(tree)
    for name, unit in _connected_units(block.input_ports()):
        expected = sent.get(name)
        if expected == "mm" and not units_compatible(expected, unit):
            continue  # a geometry parameter can also be an angle or a count
        if expected and not _same_unit(unit, expected):
            findings.warning(
                f"{block.name()!r} passes {name} in {unit} to a CAE study, which reads the "
                f"number as {expected}. Convert it in the code or use {expected}.", block)
    for name, unit in _connected_units(block.output_ports()):
        result = returned.get(name)
        expected = study_result_unit(result) if result else None
        if expected and not _same_unit(expected, unit):
            findings.warning(
                f"{block.name()!r} returns {result} of a CAE study, which is in {expected}, as "
                f"{name} in {unit}. Convert it in the code or use {expected}.", block)


def _study_values(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Find the names that go to and come from a study without any arithmetic.

    Returns the unit the study reads each passed name in, and the result
    each assigned name holds.
    """
    sent: dict[str, str] = {}
    returned: dict[str, str] = {}
    has_study = False
    for item in ast.walk(tree):
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and isinstance(item.func.value, ast.Name)
            and item.func.value.id == "cad"
        ):
            has_study = True
            for keyword in item.keywords:
                if keyword.arg != "_settings":
                    _note_name(sent, keyword.value, "mm")
                elif isinstance(keyword.value, ast.Dict):
                    for key, value in zip(keyword.value.keys, keyword.value.values):
                        setting = str(getattr(key, "value", ""))
                        _note_name(sent, value, study_setting_unit(item.func.attr, setting))
        elif isinstance(item, ast.Assign):
            value = _bare(item.value)
            if isinstance(value, ast.Attribute) and value.attr in STUDY_RESULT_UNITS:
                result = value.attr
            elif isinstance(value, ast.Subscript) and isinstance(value.value, ast.Attribute) and value.value.attr == "values":
                result = f"values[{ast.unparse(value.slice)}]"
            else:
                continue
            for target in item.targets:
                _note_name(returned, target, result)
    return (sent, returned) if has_study else ({}, {})


def _note_name(names: dict[str, str], value: ast.expr, note: str | None) -> None:
    value = _bare(value)
    if note and isinstance(value, ast.Name):
        names[value.id] = note


def _bare(value: ast.expr) -> ast.expr:
    """Look through ``float(...)``."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "float"
        and len(value.args) == 1
    ):
        return value.args[0]
    return value


def _same_unit(first: str, second: str) -> bool:
    try:
        factor, offset = conversion_parameters(first, second)
    except UnitError:
        return False
    return math.isclose(factor, 1.0, rel_tol=1e-9) and offset == 0.0


def _connected_units(ports: Sequence[Any]) -> list[tuple[str, str]]:
    """Return ``(port, unit)`` for every connected variable with a valid unit."""
    found = []
    for port in ports:
        for connected in port.connected_ports():
            unit = unit_of(connected.node())
            try:
                known = is_specified_unit(unit) and units_compatible(unit, unit)
            except UnitError:
                known = False
            if known:
                found.append((port.name(), unit))
    return list(dict.fromkeys(found))


__all__ = ["check_units_at_wires", "compare_units", "unit_of"]
