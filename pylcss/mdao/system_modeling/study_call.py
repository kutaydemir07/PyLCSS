# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The lines of a function that run a CAE study: write them, and read them again."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field

from .units import STUDY_RESULT_UNITS, STUDY_SETTING_UNITS, UnitError, conversion_parameters

__all__ = ["StudyCall", "find_study_call", "write_study_call"]

_RESULT = "_study"


@dataclass(frozen=True)
class StudyCall:
    """What a function passes to a study and which results it takes.

    ``parameters`` and ``settings`` give the variable for each geometry parameter and
    each setting, ``results`` the field of the result for each output.
    """

    analysis: str  # the function of ``cad``: fea, impact, topopt or lattice
    path: str
    case: str = ""
    parameters: Mapping[str, str] = field(default_factory=dict)
    settings: Mapping[str, str] = field(default_factory=dict)
    results: Mapping[str, str] = field(default_factory=dict)


def write_study_call(call: StudyCall, units: Mapping[str, str] | None = None) -> str:
    """Write the code; ``units`` of the variables let it convert to those of the study."""
    units = units or {}
    lines = [f"{_RESULT} = cad.{call.analysis}(", f"    {call.path!r},"]
    if call.settings:
        lines.append("    _settings={")
        lines += [f"        {key!r}: {_converted(name, units.get(name), _setting_unit(key))},"
                  for key, name in call.settings.items()]
        lines.append("    },")
    if call.case:
        lines.append(f"    _case={call.case!r},")
    lines += [f"    {parameter}={_converted(name, _length(units.get(name)), 'mm')},"
              for parameter, name in call.parameters.items()]
    lines.append(")")
    lines += [f"{output} = {_converted(f'{_RESULT}.{result}', STUDY_RESULT_UNITS.get(result), units.get(output))}"
              for output, result in call.results.items()]
    return "\n".join(lines) + "\n"


def _setting_unit(key: str) -> str | None:
    return STUDY_SETTING_UNITS.get(key.rpartition("::")[2])


def _length(unit: str | None) -> str | None:
    """Studies are in mm; a geometry parameter can also be an angle or a count."""
    try:
        conversion_parameters(unit or "-", "mm")
    except UnitError:
        return None
    return unit


def _converted(expression: str, source: str | None, target: str | None) -> str:
    """Convert between two units; validation reports those that do not fit together."""
    try:
        scale, offset = conversion_parameters(source or "-", target or "-")
    except UnitError:
        return expression
    if scale != 1:
        # 0.001 as a factor is easier to check as a division by 1000.
        inverse = 1 / scale
        if scale < 1 and abs(inverse - round(inverse)) <= 1e-9 * inverse:
            expression += f" / {round(inverse)}"
        else:
            expression += f" * {int(scale) if scale.is_integer() and scale < 1e15 else scale!r}"
    return f"{expression} + {offset!r}" if offset else expression


def find_study_call(code: str) -> tuple[StudyCall, int, int] | None:
    """Find such lines in the code of a function: the call, its first line and the line after it."""
    try:
        statements = ast.parse(code).body
    except (SyntaxError, ValueError):
        return None
    for place, statement in enumerate(statements):
        call = _read_call(statement)
        if call is None:
            continue
        results: dict[str, str] = {}
        last = statement
        for following in statements[place + 1 :]:
            found = _read_result(following)
            if found is None:
                break
            results[found[0]], last = found[1], following
        return (StudyCall(call.analysis, call.path, call.case, call.parameters, call.settings, results),
                statement.lineno - 1, last.end_lineno)
    return None


def _read_call(statement: ast.stmt) -> StudyCall | None:
    match statement:
        case ast.Assign(
            targets=[ast.Name(id=name)],
            value=ast.Call(func=ast.Attribute(value=ast.Name(id="cad"), attr=analysis),
                           args=[ast.Constant(value=str(path))], keywords=keywords),
        ) if name == _RESULT:
            parameters, settings, case = {}, {}, ""
            for keyword in keywords:
                match keyword:
                    case ast.keyword(arg="_settings", value=ast.Dict(keys=keys, values=values)):
                        settings = {key.value: _only_name(value) for key, value in zip(keys, values)
                                    if isinstance(key, ast.Constant)}
                    case ast.keyword(arg="_case", value=ast.Constant(value=str(text))):
                        case = text
                    case ast.keyword(arg=str(parameter), value=value):
                        parameters[parameter] = _only_name(value)
            return StudyCall(analysis, path, case, parameters, settings)
    return None


def _read_result(statement: ast.stmt) -> tuple[str, str] | None:
    """The output and the result field of ``mass = _study.mass * 1000``."""
    if not (isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name)):
        return None
    value = statement.value
    while isinstance(value, ast.BinOp):
        value = value.left
    text = ast.unparse(value)
    return (statement.targets[0].id, text.removeprefix(f"{_RESULT}.")) if text.startswith(f"{_RESULT}.") else None


def _only_name(value: ast.expr) -> str:
    return next((node.id for node in ast.walk(value) if isinstance(node, ast.Name)), "")
