# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Read a system from its text, in which equal names stand for the wires.

::

    design variable width [mm]: 10 to 50
    design variable bolts: 4 to 12 step 2
    design variable force [N]: 2000

    function Bending(width, force, bolts) -> stress, mass:
        stress = 6 * force / bolts * 300 / width**3
        mass = 2.4e-3 * width**2

    quantity of interest stress [MPa]: <= 250
    quantity of interest mass [kg]: minimize

A design variable with one number is fixed, and one with a step takes only some values.
An input of a function takes the value that has its name: that of a design variable or an
intermediate variable, otherwise the output of the function that returns it.  Where the
names differ, the source is written out: ``function F(x = width)``, ``quantity of
interest y = F.x``.

:func:`parse_text` returns the same :class:`SystemDescription` as ``describe`` does for
a graph, so the two can be compared.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
import textwrap
import warnings

from .block_properties import GraphCompilationError, require_identifier
from .system_description import (
    FUNCTION,
    INPUT,
    INTERMEDIATE,
    NO_LOWER,
    NO_UNIT,
    NO_UPPER,
    OUTPUT,
    ROLES,
    Endpoint,
    Function,
    Item,
    SystemDescription,
    Variable,
    endpoint,
    limit_text,
    normal_code,
)
from .text_names import DECLARATION, INDENT, KEYWORDS, QUOTED, Names, kind_of, name_text, unquoted

__all__ = ["ParsedText", "Problem", "Span", "parse_text", "text_errors", "without_comment"]

_VARIABLE_LINE = re.compile(
    r"(?P<name>[^\s\[\]=:\"]+)"
    r"\s*(?:\[(?P<unit>[^\]]*)\])?"
    rf"\s*(?:=\s*(?P<source>{QUOTED}\s*\.\s*\w+|[^:\"\[\]=]+?))?"
    r"\s*(?::(?P<limits>[^\"]*?))?"
    rf"\s*(?P<label>{QUOTED})?\s*"
)
_FUNCTION_LINE = re.compile(
    r"(?P<surrogate>surrogate\s+)?function\s+"
    rf"(?P<name>{QUOTED}|[^(\"]+?)\s*"
    r"\((?P<inputs>.*)\)\s*"
    r"(?:->\s*(?P<outputs>[^:]*?))?\s*:\s*(?P<rest>.*)",
    re.IGNORECASE,
)
_EXAMPLES = {
    INPUT: "design variable width [mm]: 10 to 50",
    INTERMEDIATE: "intermediate variable load [kN]",
    OUTPUT: "quantity of interest stress [MPa]: <= 250",
    FUNCTION: "function Bending(width, force) -> stress:",
}


@dataclass(frozen=True)
class Problem:
    """What is wrong in a line; lines count from 1."""

    line: int
    message: str


@dataclass(frozen=True)
class Span:
    """The lines of an item, counted from 0; ``body`` is the first line of its code."""

    start: int
    body: int
    end: int  # the line after its last one


@dataclass(frozen=True)
class ParsedText:
    """``errors`` keep the text from becoming blocks; ``hints`` do not."""

    system: SystemDescription
    spans: tuple[Span, ...]  # one for each item
    errors: tuple[Problem, ...] = ()
    hints: tuple[Problem, ...] = ()


class _LineError(ValueError):
    pass


def text_errors(text: str | None) -> tuple[Problem, ...]:
    """What keeps a text from becoming blocks."""
    return parse_text(text).errors if text else ()


def parse_text(text: str) -> ParsedText:
    """Read a system from its text."""
    lines = text.replace("\r\n", "\n").split("\n")
    items: list[Item] = []
    spans: list[Span] = []
    references: list[dict[str, str]] = []  # by port, for each item
    errors: list[Problem] = []
    index = 0
    while index < len(lines):
        if not without_comment(lines[index]).strip():
            index += 1
            continue
        start = index
        if lines[index][0].isspace():
            while index < len(lines) and (not lines[index].strip() or lines[index][0].isspace()):
                index += 1
            errors.append(Problem(start + 1, "This line is indented, but there is no function above it."))
            continue
        statement, index = _statement(lines, index)
        body = index
        kind, declared = kind_of(statement)
        try:
            if kind == FUNCTION:
                index = _end_of_body(lines, index)
                item, sources = _read_function(statement, lines[body:index])
            elif kind:
                item, sources = _read_variable(kind, declared)
            else:
                index = _end_of_body(lines, index)
                raise _LineError(
                    "Start the line with design variable, function, intermediate variable or quantity of interest. "
                    "Indent the code of a function by four spaces."
                )
            _require_new_name(item, items, spans)
        except (_LineError, GraphCompilationError) as exc:
            errors.append(Problem(start + 1, str(exc)))
            continue
        items.append(item)
        spans.append(Span(start, body, index))
        references.append(sources)

    wires: dict[Endpoint, Endpoint] = {}
    hints: list[Problem] = []
    names = Names(items)
    for item, span, sources in zip(items, spans, references):
        for port, reference in sources.items():
            found = names.candidates(reference, item)
            if len(found) == 1:
                wires[endpoint(item, port)] = found[0]
            else:
                hints.append(Problem(span.start + 1, _source_hint(port, reference, found)))
        if isinstance(item, Function):
            hints += _code_hints(item, lines, span)
    system = SystemDescription(tuple(items), wires)
    return ParsedText(system, tuple(spans), tuple(errors), () if errors else tuple(hints))


def without_comment(line: str) -> str:
    """The line up to a # that is not inside quotes."""
    found = re.match(rf'(?:[^"#]|{QUOTED}|")*', line)
    return found[0] if found else ""


def _statement(lines: Sequence[str], index: int) -> tuple[str, int]:
    """Join the lines of a signature that goes on below."""
    statement = without_comment(lines[index]).strip()
    index += 1
    while _goes_on(statement) and index < len(lines) and not DECLARATION.match(lines[index]):
        statement += " " + without_comment(lines[index]).strip()
        index += 1
    return statement, index


def _goes_on(statement: str) -> bool:
    """Whether a signature has an open bracket or ends in the middle of a list."""
    if not re.match(r"(?:function|surrogate)\b", statement, re.IGNORECASE):
        return False
    plain = re.sub(QUOTED, "", statement)
    return plain.count("(") > plain.count(")") or plain.endswith((",", "->"))


def _end_of_body(lines: Sequence[str], index: int) -> int:
    """The line after the code of a function.

    A comment at the start of a line belongs to the code if indented lines follow.
    """
    end = index
    while index < len(lines):
        line = lines[index]
        if line.strip() and line[0].isspace():
            end = index + 1
        elif line.strip() and not line.startswith("#"):
            break
        index += 1
    return end


def _read_variable(kind: str, declared: str) -> tuple[Variable, dict[str, str]]:
    found = _VARIABLE_LINE.fullmatch(declared)
    if found is None:
        raise _LineError(f"This line cannot be read. Write it like this: {_EXAMPLES[kind]}")
    name = require_identifier(found["name"], f"the {KEYWORDS[kind]}")
    unit = (found["unit"] or "").strip() or NO_UNIT
    limits = (found["limits"] or "").strip()
    source = (found["source"] or "").strip()
    label = unquoted(found["label"] or "")
    label = "" if label == name else label
    if kind == INPUT:
        if source:
            raise _LineError(f"{name} is a design variable, so it cannot take its value from {source}.")
        lower, upper, step = _read_range(limits, name)
        return Variable(kind, name, unit, lower, upper, label=label, step=step), {}
    if kind == INTERMEDIATE:
        start = re.fullmatch(r"(?:start\s+(.+))?", limits, re.IGNORECASE)
        if start is None:
            raise _LineError(
                f"{name} is an intermediate variable and has no limits. "
                "To limit it, declare it as a quantity of interest. "
                f"For a start value in a loop, write {name}: start 10."
            )
        guess = _number(start[1], "") if start[1] else ""
        return Variable(kind, name, unit, label=label, start=guess), {name: source or name}
    lower, upper, role = _read_limits(limits)
    return Variable(kind, name, unit, lower, upper, role, label), {name: source or name}


def _read_range(limits: str, name: str) -> tuple[str, str, str]:
    """Read ``0 to 10``, ``0 to 10 step 2``, or one number for a fixed value."""
    found = re.fullmatch(r"(?P<lower>.+?)\s+to\s+(?P<upper>.+?)(?:\s+step\s+(?P<step>.+))?", limits, re.IGNORECASE)
    if found:
        step = _number(found["step"], "") if found["step"] else ""
        return _number(found["lower"], NO_LOWER), _number(found["upper"], NO_UPPER), step
    if not limits or re.search(r"\bto\b", limits, re.IGNORECASE):
        raise _LineError(f"Give the range of {name}, for example: design variable {name}: 0 to 10")
    value = _number(limits, "")
    return value, value, ""


def _read_limits(limits: str) -> tuple[str, str, str]:
    lower, upper, role = NO_LOWER, NO_UPPER, ""
    for part in (part.strip() for part in limits.split(",") if part.strip()):
        ends = re.split(r"\s+to\s+", part)
        bound = re.fullmatch(r"(>=|<=|≥|≤|>|<)\s*(.+)", part)
        if part.lower() in ROLES:
            role = part.lower()
        elif len(ends) == 2:
            lower, upper = _number(ends[0], NO_LOWER), _number(ends[1], NO_UPPER)
        elif bound and bound[1] in (">=", "≥", ">"):
            lower = _number(bound[2], NO_LOWER)
        elif bound:
            upper = _number(bound[2], NO_UPPER)
        else:
            raise _LineError(f'"{part}" is not a limit. Write 0 to 5, >= 0, <= 5, minimize or maximize.')
    return lower, upper, role


def _number(text: str, unlimited: str) -> str:
    text = text.strip()
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if math.isnan(value):
        raise _LineError(f'"{text}" is not a number. Use a decimal point, as in 1.5.')
    return limit_text(text, unlimited)


def _read_function(statement: str, body: Sequence[str]) -> tuple[Function, dict[str, str]]:
    found = _FUNCTION_LINE.fullmatch(statement)
    if found is None:
        raise _LineError(f"This line cannot be read. Write it like this: {_EXAMPLES[FUNCTION]}")
    if found["rest"]:
        raise _LineError("Write the code of a function below this line, indented by four spaces.")
    name = " ".join(unquoted(found["name"]).split())
    if not name:
        raise _LineError("Give the function a name.")
    sources: dict[str, str] = {}
    for part in _split_list(found["inputs"]):
        port, _equals, source = (piece.strip() for piece in part.partition("="))
        require_identifier(port, f"an input of {name}")
        if port in sources:
            raise _LineError(f"{name} lists the input {port} twice.")
        sources[port] = source or port
    outputs: list[str] = []
    for port in _split_list((found["outputs"] or "").strip().removeprefix("(").removesuffix(")")):
        require_identifier(port, f"an output of {name}")
        if port in outputs:
            raise _LineError(f"{name} lists the output {port} twice.")
        outputs.append(port)
    code = _read_code(body)
    return Function(name, tuple(sources), tuple(outputs), code, bool(found["surrogate"])), sources


def _split_list(text: str) -> list[str]:
    parts = [part.strip() for part in re.findall(rf"(?:{QUOTED}|[^,\"])+", text)]
    return [part for part in parts if part]


def _read_code(body: Sequence[str]) -> str:
    """The code of a function without the indent that marks it as such."""
    indent = next((re.match(r"\s*", line)[0] for line in body if line.strip() and line[0].isspace()), "")
    return normal_code("\n".join(indent + line if line.startswith("#") else line for line in body))


def _require_new_name(item: Item, items: Sequence[Item], spans: Sequence[Span]) -> None:
    for other, span in zip(items, spans):
        if other.name == item.name and (other.kind == FUNCTION) == (item.kind == FUNCTION):
            raise _LineError(f"The name {item.name} is already used in line {span.start + 1}.")


def _source_hint(port: str, reference: str, found: Sequence[Endpoint]) -> str:
    if found:
        choices = [f"{name_text(owner)}.{name}" for (_kind_, owner), name in found]
        return f"{reference} is returned by several functions. Write {port} = {' or '.join(choices)}."
    return f"{reference} is not defined. Declare it as a design variable, or return it from a function."


def _code_hints(item: Function, lines: Sequence[str], span: Span) -> list[Problem]:
    """A syntax error in the code, at its line in the text."""
    if not item.code:
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse("def _():\n" + textwrap.indent(item.code, INDENT))
    except SyntaxError as exc:
        line = min(span.body + max((exc.lineno or 2) - 1, 1), span.end)
        return [Problem(line, f"Python cannot read this line: {exc.msg}.")]
    return []
