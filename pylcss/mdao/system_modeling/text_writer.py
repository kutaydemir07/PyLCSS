# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Write a system as text, and bring a typed text in line with a changed system."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import textwrap

from .system_description import (
    FUNCTION,
    INPUT,
    INTERMEDIATE,
    NO_LOWER,
    NO_UNIT,
    NO_UPPER,
    OUTPUT,
    Function,
    Item,
    SystemDescription,
    Variable,
    match_items,
)
from .text_names import INDENT, KEYWORDS, Names, name_text, quoted
from .text_parser import ParsedText, parse_text, text_errors, without_comment

__all__ = ["render_text", "revise_text"]

_LINE_WIDTH = 96
_GROUP = {INPUT: 0, INTERMEDIATE: 1, FUNCTION: 1, OUTPUT: 2}  # order in the text


def render_text(system: SystemDescription) -> str:
    """Write a system as text."""
    names = Names(system.items)
    blocks: list[str] = []
    previous: Item | None = None
    for item in system.items:
        if previous is not None and not _side_by_side(previous, item):
            blocks.append("")
        blocks += _item_lines(system, names, item)
        previous = item
    return "\n".join(blocks) + "\n" if blocks else ""


def _side_by_side(first: Item, second: Item) -> bool:
    return first.kind == second.kind != FUNCTION


def _item_lines(system: SystemDescription, names: Names, item: Item) -> list[str]:
    return _header(system, names, item).split("\n") + _body_lines(item)


def _body_lines(item: Item) -> list[str]:
    code = item.code if isinstance(item, Function) else ""
    return textwrap.indent(code, INDENT).split("\n") if code else []


def _header(system: SystemDescription, names: Names, item: Item) -> str:
    if isinstance(item, Function):
        return _function_header(system, names, item)
    text = f"{KEYWORDS[item.kind]} {item.name}"
    if item.unit != NO_UNIT:
        text += f" [{item.unit}]"
    if item.kind != INPUT:
        reference = names.reference(item.name, system.wires.get((item.key, "")), item)
        text += reference.removeprefix(item.name)
    limits = _limits_text(item)
    if limits:
        text += f": {limits}"
    if item.label:
        text += f"  {quoted(item.label)}"
    return text


def _limits_text(item: Variable) -> str:
    if item.kind == INTERMEDIATE:
        return f"start {item.start}" if item.start else ""
    if item.kind == INPUT and item.lower == item.upper:
        limits = item.lower
    elif item.kind == INPUT or NO_LOWER != item.lower and NO_UPPER != item.upper:
        limits = f"{item.lower} to {item.upper}" + (f" step {item.step}" if item.step else "")
    elif item.lower != NO_LOWER:
        limits = f">= {item.lower}"
    else:
        limits = f"<= {item.upper}" if item.upper != NO_UPPER else ""
    return ", ".join(part for part in (item.role, limits) if part)


def _function_header(system: SystemDescription, names: Names, item: Function) -> str:
    start = f"{'surrogate ' if item.surrogate else ''}function {name_text(item.name)}("
    inputs = [names.reference(port, system.wires.get((item.key, port)), item) for port in item.inputs]
    end = f") -> {', '.join(item.outputs)}:" if item.outputs else "):"
    line = start + ", ".join(inputs) + end
    if len(line) <= _LINE_WIDTH or not inputs:
        return line
    others = textwrap.wrap(
        ", ".join(inputs) + end,
        _LINE_WIDTH,
        initial_indent=2 * INDENT,
        subsequent_indent=2 * INDENT,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join([start, *others])


def revise_text(text: str, system: SystemDescription) -> str:
    """Bring a text in line with a system; what already agrees stays as it was typed.

    A text with errors is ahead of its system and stays as it is.
    """
    if not text.strip():
        return render_text(system)
    parsed = parse_text(text)
    if parsed.errors:
        return text
    revised = _revised(text, parsed, system)
    if revised != text:
        check = parse_text(revised)
        if check.errors or _revised(revised, check, system) != revised:
            written = render_text(system)
            return revised if text_errors(written) else written  # blocks may share a name, lines may not
    return revised


def _revised(text: str, parsed: ParsedText, system: SystemDescription) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    old, new = parsed.system.items, system.items
    old_names, new_names = Names(old), Names(new)
    matched = match_items(old, new)
    continued = {before: after for after, before in matched.items()}

    pieces: list[tuple[int, int, list[str]]] = []  # lines from, to, and what replaces them
    for place, (item, span) in enumerate(zip(old, parsed.spans)):
        if place not in continued:
            end = span.end
            if (span.start == 0 or not lines[span.start - 1].strip()) and end < len(lines) - 1 and not lines[end].strip():
                end += 1  # one of the two blank lines around it
            pieces.append((span.start, end, []))
            continue
        now = new[continued[place]]
        header = _header(system, new_names, now)
        if header != _header(parsed.system, old_names, item):
            comment = lines[span.start][len(without_comment(lines[span.start])):] if span.body == span.start + 1 else ""
            first, *others = header.split("\n")
            pieces.append((span.start, span.body, [f"{first}  {comment}" if comment else first, *others]))
        if isinstance(now, Function) and now.code != item.code:
            pieces.append((span.body, span.end, _body_lines(now)))

    added = [item for place, item in enumerate(new) if place not in matched]
    for item in added:
        place, block = _placed(item, _item_lines(system, new_names, item), lines, parsed, continued)
        pieces.append((place, place, block))

    revised: list[str] = []
    position = 0
    for start, end, block in sorted(pieces, key=lambda piece: piece[:2]):
        revised += lines[position:start] + block
        position = max(position, end)
    revised += lines[position:]
    return "\n".join(revised)


def _placed(
    item: Item, block: list[str], lines: Sequence[str], parsed: ParsedText, kept: Mapping[int, int]
) -> tuple[int, list[str]]:
    """Where a new item goes: below the last one of its kind, or between the kinds."""
    places = [(parsed.system.items[place], parsed.spans[place]) for place in sorted(kept)]
    before = [entry for entry in places if _GROUP[entry[0].kind] <= _GROUP[item.kind]]
    if before:
        neighbour, span = before[-1]
        return span.end, block if _side_by_side(neighbour, item) else ["", *block]
    if places:
        return places[0][1].start, [*block, ""]
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    return end, ["", *block] if end else block
