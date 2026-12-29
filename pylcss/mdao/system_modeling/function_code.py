# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Check the code of a function, and rename a variable in it."""

from __future__ import annotations

import ast
import symtable
import textwrap
from collections.abc import Iterator, Sequence

__all__ = ["rename_in_code", "syntax_problem", "unassigned_outputs"]


def syntax_problem(code: str) -> tuple[int, str] | None:
    """The line that Python cannot read, and why."""
    try:
        compile(_as_function(code, ()), "<function>", "exec")
    except SyntaxError as exc:
        return max(1, (exc.lineno or 2) - 1), exc.msg
    except ValueError as exc:
        return 1, str(exc)
    return None


def unassigned_outputs(code: str, inputs: Sequence[str], outputs: Sequence[str]) -> list[str]:
    """Outputs that readable code never assigns; dynamic assignment cannot be seen."""
    function = symtable.symtable(_as_function(code, inputs), "<function>", "exec").get_children()[0]
    bound = {
        symbol.get_name()
        for symbol in function.get_symbols()
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_parameter()
    }
    return sorted(set(outputs) - bound)


def _as_function(code: str, inputs: Sequence[str]) -> str:
    # Comments alone are no body, so a ``pass`` follows.
    return f"def _function({', '.join(inputs)}):\n{textwrap.indent(code, '    ')}\n    pass\n"


def rename_in_code(code: str, old: str, new: str) -> str | None:
    """Return the code with another name for one variable, or None if that is not safe.

    Strings, comments, attributes and keyword names such as ``width=`` stay as they are.
    It is not safe if the code uses the new name already, gives the old one a second
    meaning (a parameter, an import or a function), or cannot be read.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    if new in _all_names(tree) or old in _names_with_an_own_meaning(tree):
        return None
    lines = [line.encode() for line in code.splitlines(keepends=True)]
    places = sorted(
        {(node.lineno - 1, node.col_offset) for node in ast.walk(tree)
         if isinstance(node, ast.Name) and node.id == old},
        reverse=True,
    )
    for row, start in places:
        line, end = lines[row], start + len(old.encode())
        if line[start:end] != old.encode():  # Python 3.11 gives no places inside f-strings
            return None
        lines[row] = line[:start] + new.encode() + line[end:]
    return b"".join(lines).decode()


def _all_names(tree: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | _names_with_an_own_meaning(tree)


def _names_with_an_own_meaning(tree: ast.AST) -> set[str]:
    return {name for node in ast.walk(tree) for name in _defined(node) if name}


def _defined(node: ast.AST) -> Iterator[str | None]:
    if isinstance(node, ast.arg):
        yield node.arg
    elif isinstance(node, ast.alias):
        yield (node.asname or node.name).split(".")[0]
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                           ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        yield node.name
    elif isinstance(node, ast.MatchMapping):
        yield node.rest
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        yield from node.names
