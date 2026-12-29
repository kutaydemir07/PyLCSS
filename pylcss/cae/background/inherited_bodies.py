# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Send the CAD bodies that a job was given back as references instead of copies.

The program keeps its own body; writing and reading it again is slow and can fail.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cadquery as cq

_REFERENCE = "__pylcss_input_body__"
# Path step to the n-th object held by a Workplane, as from val().
_WORKPLANE_OBJECT = "__pylcss_workplane_object__"

Path = tuple[Any, ...]


def body_paths(inputs: Any, path: Path = (), found: dict[int, Path] | None = None) -> dict[int, Path]:
    """Where the CAD bodies are in the inputs of a job, by the identity of the body."""
    found = {} if found is None else found
    if isinstance(inputs, (cq.Shape, cq.Workplane)):
        found.setdefault(id(inputs), path)
        for number, one in enumerate(inputs.objects if isinstance(inputs, cq.Workplane) else ()):
            if isinstance(one, cq.Shape):
                found.setdefault(id(one), (*path, _WORKPLANE_OBJECT, number))
    elif isinstance(inputs, (dict, list, tuple)):
        for key, one in inputs.items() if isinstance(inputs, dict) else enumerate(inputs):
            body_paths(one, (*path, key), found)
    return found


def with_references(output: Any, paths: dict[int, Path], *, new_bodies: bool = False) -> Any:
    """The output with a reference in place of every input body. *new_bodies* allows others, made by the job."""

    def replace(value: Any) -> Any:
        if not isinstance(value, (cq.Shape, cq.Workplane)):
            return value
        if id(value) in paths:
            return {_REFERENCE: paths[id(value)]}
        if new_bodies:
            return value
        raise RuntimeError("Lattice generation returned an unexpected object")

    return _rebuilt(output, replace)


def with_bodies(output: Any, inputs: Any) -> Any:
    """The output with the input bodies in place of the references."""

    def replace(value: Any) -> Any:
        if not isinstance(value, dict) or set(value) != {_REFERENCE}:
            return value
        body, steps = inputs, iter(value[_REFERENCE])
        for step in steps:
            body = body.objects[next(steps)] if step == _WORKPLANE_OBJECT else body[step]
        return body

    return _rebuilt(output, replace)


def _rebuilt(value: Any, replace: Callable[[Any], Any]) -> Any:
    """A copy of nested containers with every value replaced; arrays and bodies are not copied."""
    replaced = replace(value)
    if replaced is not value:
        return replaced
    if isinstance(value, dict):
        return {key: _rebuilt(one, replace) for key, one in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_rebuilt(one, replace) for one in value)
    return value
