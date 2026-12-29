# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The keywords and names in the text of a system, and the sources that names stand for."""

from __future__ import annotations

from collections.abc import Iterable
import re

from .system_description import FUNCTION, INPUT, INTERMEDIATE, OUTPUT, Endpoint, Function, Item, Variable

__all__ = [
    "DECLARATION", "INDENT", "KEYWORDS", "QUOTED", "Names", "kind_of", "name_text", "quoted", "split_reference",
    "unquoted", "with_todays_keywords",
]

INDENT = "    "  # of the code of a function
QUOTED = r'"(?:[^"\\]|\\.)*"'
KEYWORDS = {
    INPUT: "design variable",
    INTERMEDIATE: "intermediate variable",
    OUTPUT: "quantity of interest",
    FUNCTION: "function",
}
#: The start of a line that declares something. Older texts say input, intermediate and output.
DECLARATION = re.compile(
    rf"(?:(?P<{INPUT}>design\s+variable|input)"
    rf"|(?P<{INTERMEDIATE}>intermediate(?:\s+variable(?=\s+[^\s\[\]=:\"]))?)"  # one may be called "variable"
    rf"|(?P<{OUTPUT}>quantity\s+of\s+interest|output)"
    rf"|(?P<{FUNCTION}>(?:surrogate\s+)?function|surrogate))(?!\w)",
    re.IGNORECASE,
)


def kind_of(line: str) -> tuple[str, str]:
    """What a line declares, and the text behind its keyword. A line without a keyword has the kind ""."""
    found = DECLARATION.match(line)
    return (found.lastgroup, line[found.end():].strip()) if found else ("", line)


def with_todays_keywords(text: str) -> str:
    """A text from an older file with the keywords that are written now."""
    def line_of_today(line: str) -> str:
        found = DECLARATION.match(line)
        if found is None or found.lastgroup == FUNCTION:
            return line
        return KEYWORDS[found.lastgroup] + line[found.end():]

    return "\n".join(map(line_of_today, text.split("\n")))


class Names:
    """Finds the source that a name stands for."""

    def __init__(self, items: Iterable[Item]) -> None:
        self._variables: dict[str, Variable] = {}
        self._functions: dict[str, Function] = {}
        self._returned_by: dict[str, list[Function]] = {}
        for item in items:
            if isinstance(item, Function):
                self._functions[item.name] = item
                for name in item.outputs:
                    self._returned_by.setdefault(name, []).append(item)
            elif item.kind != OUTPUT:
                self._variables[item.name] = item

    def candidates(self, reference: str, user: Item) -> list[Endpoint]:
        """The one source of a reference, several if it is ambiguous, or none."""
        owner, name = split_reference(reference)
        if owner:
            function = self._functions.get(owner)
            return [(function.key, name)] if function and name in function.outputs else []
        variable = self._variables.get(name)
        if variable is not None and variable.key != user.key:
            return [(variable.key, "")]
        return [(item.key, name) for item in self._returned_by.get(name, ()) if item.key != user.key]

    def reference(self, port: str, source: Endpoint | None, user: Item) -> str:
        """How the text names a port and its source: ``x``, ``x = y`` or ``x = F.y``."""
        if source is None or self.candidates(port, user) == [source]:
            return port
        (kind, owner), name = source
        if kind != FUNCTION:
            name = owner
        elif self.candidates(name, user) != [source]:
            name = f"{name_text(owner)}.{name}"
        return f"{port} = {name}"


_REFERENCE = re.compile(rf'(?:(?P<owner>{QUOTED}|[^".]+?)\s*\.\s*)?(?P<name>\w+)')


def split_reference(reference: str) -> tuple[str, str]:
    found = _REFERENCE.fullmatch(reference.strip())
    if found is None:
        return "", reference.strip()
    return unquoted(found["owner"] or ""), found["name"]


def name_text(name: str) -> str:
    """The name of a function, in quotes if it holds more than words."""
    return name if re.fullmatch(r"\w+(?:[ -]\w+)*", name) else quoted(name)


def quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def unquoted(text: str) -> str:
    text = text.strip()
    return re.sub(r"\\(.)", r"\1", text[1:-1]) if text.startswith('"') else text
