# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Types of the system model."""

from collections.abc import Callable
from typing import Any, NotRequired, TypedDict


class _NamedVariable(TypedDict):
    name: str


class InputSpec(_NamedVariable, total=False):
    """One input of the model; it is continuous unless it has a step."""

    display_name: str
    label: str  # title of the block, if it says more than the name
    unit: str
    min: int | float | str
    max: int | float | str
    step: float


class OutputSpec(_NamedVariable, total=False):
    """One output of the model."""

    display_name: str
    label: str  # title of the block, if it says more than the name
    unit: str
    req_min: int | float | str
    req_max: int | float | str
    minimize: bool
    maximize: bool
    show_in_legend: bool
    color: str | None
    inner: bool  # only returned to look at a single design


class CompiledModel(TypedDict):
    """The code of a model and the description of its inputs and outputs."""

    name: str
    code: str
    inputs: list[InputSpec]
    outputs: list[OutputSpec]


class SystemRecord(TypedDict):
    """One system: a name and its NodeGraphQt graph.

    ``text`` is what was written in the text view, see
    :mod:`pylcss.mdao.system_modeling.text_parser`. It agrees with the graph, or it has
    errors and the graph is what the text said before them.
    """

    name: str
    graph: Any
    text: NotRequired[str]


ModelCallable = Callable[..., dict[str, Any]]


__all__ = [
    "CompiledModel",
    "InputSpec",
    "ModelCallable",
    "OutputSpec",
    "SystemRecord",
]
