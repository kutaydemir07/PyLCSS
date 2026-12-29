# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Function blocks of a generated model that a surrogate stands in for.

A generated model normally asks the surrogate. Inside :func:`real_functions` it
runs the code of the block instead and records what went in and came out, which
shows how far a surrogate is off and gives it new samples to learn from.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RealCall:
    """One run of the code behind a surrogate; ``key`` is the surrogate's file."""

    key: str
    surrogate: Any
    inputs: np.ndarray
    outputs: np.ndarray


_real_calls: ContextVar[list[RealCall] | None] = ContextVar("real_calls", default=None)
_replacements: ContextVar[Mapping[str, Any]] = ContextVar("replacements", default={})


@contextmanager
def real_functions() -> Iterator[list[RealCall]]:
    """Run the code of all blocks in this thread; yields the calls as they happen."""
    calls: list[RealCall] = []
    token = _real_calls.set(calls)
    try:
        yield calls
    finally:
        _real_calls.reset(token)


@contextmanager
def replaced_surrogates(models: Mapping[str, Any]) -> Iterator[None]:
    """Use other surrogates in this thread; the keys are surrogate files."""
    token = _replacements.set(dict(models))
    try:
        yield
    finally:
        _replacements.reset(token)


class SurrogateBlock:
    def __init__(self, model: Any, key: str, output_count: int) -> None:
        self._model = model
        self._key = key
        self._output_count = output_count

    def stand_in_for(self, function: Callable[..., Any]) -> Callable[..., Any]:
        """Return a block that asks the surrogate unless original functions are wanted."""

        def block(*values: Any) -> Any:
            calls = _real_calls.get()
            if calls is None:
                return self.predict(*values)
            results = function(*values)
            outputs = results if self._output_count > 1 else (results,)
            calls.append(
                RealCall(
                    self._key,
                    self._current(),
                    np.array([float(value) for value in values]),
                    np.array([float(value) for value in outputs]),
                )
            )
            return results

        return block

    def predict(self, *values: Any) -> Any:
        """Predict one design from scalars, or many from arrays."""
        many = any(np.ndim(value) > 0 for value in values)
        matrix = np.column_stack(values) if many else np.reshape(values, (1, -1))
        # Some estimators squeeze both sample and output axes.
        prediction = np.asarray(self._current().predict(matrix)).reshape(
            len(matrix), self._output_count
        )
        columns = prediction.T if len(matrix) > 1 else prediction[0]
        return columns[0] if self._output_count == 1 else tuple(columns)

    def _current(self) -> Any:
        return _replacements.get().get(self._key, self._model)


def can_run_real_functions(source: str | None) -> bool:
    """Whether generated source has the code of a block that a surrogate replaces."""
    if not source:
        return False
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr == "stand_in_for":
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_MODEL_SOURCES"
            for target in node.targets
        ):
            return any(map(can_run_real_functions, ast.literal_eval(node.value)))
    return False


__all__ = [
    "RealCall",
    "SurrogateBlock",
    "can_run_real_functions",
    "real_functions",
    "replaced_surrogates",
]
