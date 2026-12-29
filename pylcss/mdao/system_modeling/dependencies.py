# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Find out which inputs the outputs and the blocks of a compiled model depend on."""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterable


def output_dependencies(
    model_code: str, input_names: Iterable[str], output_names: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Use what the compiler recorded about the graph. For other code, every output is taken to
    depend on every input, because the code cannot be analyzed reliably.
    """

    inputs = tuple(input_names)
    outputs = tuple(output_names)
    fallback = {name: inputs for name in outputs}
    try:
        tree = ast.parse(model_code)
        metadata = None
        evaluators = set()
        for statement in tree.body:
            if not isinstance(statement, ast.Assign):
                continue
            names = {
                target.id
                for target in statement.targets
                if isinstance(target, ast.Name)
            }
            if "_OUTPUT_INPUTS" in names:
                metadata = ast.literal_eval(statement.value)
            if "_OUTPUT_FUNCTIONS" in names and isinstance(statement.value, ast.Dict):
                evaluators = {ast.literal_eval(key) for key in statement.value.keys}
        if not isinstance(metadata, dict) or set(metadata) != set(outputs):
            return fallback
        if evaluators != set(outputs):
            return fallback
        for required in metadata.values():
            if not isinstance(required, (list, tuple)) or not all(
                isinstance(name, str) and name in inputs for name in required
            ):
                return fallback
        return {name: tuple(metadata[name]) for name in outputs}
    except (SyntaxError, TypeError, ValueError):
        return fallback


def independent_steps(model_code: str, changing: Collection[str]) -> list[str]:
    """Name the blocks that depend on none of the ``changing`` inputs, by their cache keys.

    Code from older versions does not record this, and then the list is empty.
    """

    for statement in ast.parse(model_code).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_STEP_INPUTS" for target in statement.targets
        ):
            inputs = ast.literal_eval(statement.value)
            return [key for key, names in inputs.items() if not set(names) & set(changing)]
    return []


__all__ = ["independent_steps", "output_dependencies"]
