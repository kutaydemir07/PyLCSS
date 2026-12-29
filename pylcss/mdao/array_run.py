# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a model has to know while it calculates many designs at once.

Whole arrays are hundreds of times faster than one call per design, but user code is
free to do things that are only right for a single design: ``np.max([a, b])`` reduces
over the designs too. :class:`RowCheck` therefore compares a few rows with single calls.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import threading
from typing import Any

import numpy as np

__all__ = [
    "ArrayRun",
    "EvaluationCancelled",
    "NeedsSingleDesigns",
    "RowCheck",
    "array_run",
    "current_run",
    "failure_text",
    "rows_agree",
]

_FIRST_ROWS = 5
_TOTAL_ROWS = 40
_RELATIVE_TOLERANCE = 1e-7


class EvaluationCancelled(RuntimeError):
    """Raised when the caller stops a batch between two model evaluations."""


class NeedsSingleDesigns(RuntimeError):
    """Raised by a model that has to be called once for each design."""


@dataclass
class ArrayRun:
    """One call of a model with arrays of ``designs`` entries."""

    designs: int
    should_stop: Callable[[], bool] | None = None
    failures: dict[int, str] = field(default_factory=dict)  # design and reason

    def note_failures(self, reasons: Mapping[int, str]) -> None:
        """Say that single designs have no result; an exception would end all of them."""
        for design, reason in reasons.items():
            self.failures.setdefault(design, reason)

    def raise_if_stopped(self) -> None:
        if self.should_stop is not None and self.should_stop():
            raise EvaluationCancelled("The model evaluation was stopped.")


_current: ContextVar[ArrayRun | None] = ContextVar("array_run", default=None)


def current_run() -> ArrayRun | None:
    """The array call that is going on in this thread, if any."""
    return _current.get()


@contextmanager
def array_run(designs: int, should_stop: Callable[[], bool] | None = None) -> Iterator[ArrayRun]:
    """Announce an array call; one inside another stops with it."""
    outer = _current.get()
    if should_stop is None and outer is not None:
        should_stop = outer.should_stop
    run = ArrayRun(designs, should_stop)
    token = _current.set(run)
    try:
        yield run
    finally:
        _current.reset(token)


def failure_text(error: Exception) -> str:
    """Say what went wrong in a design; function blocks note where (PEP 678)."""
    place = "".join(f" in {note}" for note in getattr(error, "__notes__", [])[:1])
    return f"{type(error).__name__}{place}: {error}"


class RowCheck:
    """Chooses the rows of array results to compare with single calls: some at first, then few."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checked: dict[Any, int] = {}

    def rows(self, designs: int, outputs: tuple[Any, ...] = ("",)) -> list[int]:
        with self._lock:
            # An output can be asked for long after the others were checked.
            start = min((self._checked.get(name, 0) for name in outputs), default=0)
            if start >= _TOTAL_ROWS:
                return []
            wanted = 1 if start else _FIRST_ROWS
            for name in outputs:
                self._checked[name] = self._checked.get(name, 0) + wanted
        if wanted == 1:
            # Golden-ratio steps spread the later single rows over the calls.
            return [int((start * 0.6180339887498949) % 1.0 * designs)]
        return sorted({int(row) for row in np.linspace(0, designs - 1, wanted).round()})


def rows_agree(actual: np.ndarray, expected: np.ndarray, all_values: np.ndarray) -> bool:
    """Compare one row, allowing rounding relative to the magnitude of each output."""
    if np.array_equal(actual, expected, equal_nan=True):
        return True
    finite = np.where(np.isfinite(all_values), np.abs(all_values), 0.0)
    scale = np.maximum(finite.max(axis=1), np.where(np.isfinite(expected), np.abs(expected), 0.0))
    # Non-finite values must match exactly; finite ones up to rounding.
    same_kind = np.isfinite(actual) == np.isfinite(expected)
    if not np.all(same_kind):
        # Python raises where NumPy returns NaN/inf (for example 1 / 0).
        return bool(np.all(same_kind | (np.isnan(expected) & ~np.isfinite(actual))))
    both = np.isfinite(actual) & np.isfinite(expected)
    return bool(np.all(np.abs(actual[both] - expected[both]) <= _RELATIVE_TOLERANCE * scale[both]))
