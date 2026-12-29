# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Function blocks of a generated model.

A block gets its own copy of every array, because its code may change its inputs in
place. If a model is run with arrays and the code of one block, for example an ``if``,
only takes single designs, only this block runs once for each design.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
from time import perf_counter
from typing import Any

import numpy as np

from pylcss.mdao.array_run import (
    ArrayRun,
    EvaluationCancelled,
    NeedsSingleDesigns,
    RowCheck,
    current_run,
    failure_text,
    rows_agree,
)

__all__ = ["FunctionBlock"]

logger = logging.getLogger(__name__)

# Seconds. A model with slower blocks is run design by design, which shows its progress.
_SLOW = 0.01


class FunctionBlock:
    """The function that the code of a block makes up; ``title`` names it in messages."""

    def __init__(self, function: Callable[..., Any], title: str) -> None:
        self._function = function
        self._title = title
        self._one_by_one = False  # the code gives other results for arrays
        self._is_slow = False
        self._slow_calls: list[_Call] = []  # finished ones to use instead of running them again
        self._check = RowCheck()

    def __call__(self, *values: Any) -> Any:
        run = current_run()
        if run is not None and any(_is_column(value, run.designs) for value in values):
            return self._for_many(values, run)
        if self._slow_calls:
            for call in self._slow_calls:
                if call.was_with(values):
                    self._slow_calls.remove(call)
                    return call.outcome()
        return self._call(values)

    def _call(self, values: Sequence[Any]) -> Any:
        try:
            return self._function(*[
                value.copy() if isinstance(value, np.ndarray) else value for value in values
            ])
        except Exception as exc:
            _note_place(exc, self._title)
            raise

    def _for_many(self, values: Sequence[Any], run: ArrayRun) -> Any:
        if self._is_slow:
            raise NeedsSingleDesigns(f"{self._title} is slow.")
        if not self._one_by_one:
            try:
                result = self._call(values)
            except EvaluationCancelled:
                raise
            except Exception:  # an ``if``, or an error that belongs to single designs
                return self._row_by_row(values, run)
            if self._is_right(result, values, run):
                return result
            self._one_by_one = True
            logger.info(
                "%s gives other results for arrays than for single designs, for example because "
                "it uses np.max([a, b]) instead of np.maximum(a, b). It is run design by design.",
                self._title,
            )
        return self._row_by_row(values, run)

    def _is_right(self, result: Any, values: Sequence[Any], run: ArrayRun) -> bool:
        rows = [row for row in self._check.rows(run.designs) if row not in run.failures]
        if not rows:
            return True
        table = _table(result, run.designs)
        if table is None:
            return False
        for row in rows:
            run.raise_if_stopped()
            try:
                expected = _table(self._call(_row_of(values, row, run.designs)), 1)
            except EvaluationCancelled:
                raise
            except Exception:
                expected = np.full((len(table), 1), np.nan)
            if expected is None or len(expected) != len(table):
                return False
            if not rows_agree(table[:, row], expected[:, 0], table):
                return False
        return True

    def _row_by_row(self, values: Sequence[Any], run: ArrayRun) -> Any:
        results: dict[int, Any] = {}
        failures: dict[int, str] = {}
        slow_calls: list[_Call] = []
        for row in range(run.designs):
            if row in run.failures:
                continue
            run.raise_if_stopped()
            call = _Call(_row_of(values, row, run.designs))
            start = perf_counter()
            try:
                results[row] = call.result = self._call(call.values)
            except EvaluationCancelled:
                raise
            except Exception as exc:
                call.error, failures[row] = exc, failure_text(exc)
            # The first call may only be slow because it imports something.
            slow_calls = [*slow_calls, call] if perf_counter() - start > _SLOW else []
            if len(slow_calls) == 2:
                self._is_slow, self._slow_calls = True, slow_calls
                raise NeedsSingleDesigns(f"{self._title} is slow.")
        if not results:
            raise NeedsSingleDesigns(f"{self._title} fails for every design.")
        run.note_failures(failures)
        # Failed designs get the result of another one, because NaN would turn whole numbers
        # such as a number of teeth into decimal ones. Their outputs are dropped at the end.
        filler = next(iter(results.values()))
        rows = [results.get(row, filler) for row in range(run.designs)]
        if not isinstance(filler, tuple):
            return self._column(rows)
        return tuple(self._column(column) for column in zip(*rows, strict=True))

    def _column(self, results: Sequence[Any]) -> np.ndarray:
        kinds = {isinstance(result, str) for result in results}
        try:
            column = np.array(results)
        except ValueError:
            column = np.empty(0)
        if len(kinds) > 1 or column.shape != (len(results),) or column.dtype.kind not in "biufcU":
            raise NeedsSingleDesigns(f"{self._title} returns more than a number for one design.")
        return column


@dataclass
class _Call:
    """One call for a single design and how it ended."""

    values: Sequence[Any]
    result: Any = None
    error: Exception | None = None

    def was_with(self, values: Sequence[Any]) -> bool:
        return len(values) == len(self.values) and all(
            np.array_equal(old, new) for old, new in zip(self.values, values, strict=True)
        )

    def outcome(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.result


def _is_column(value: Any, designs: int) -> bool:
    return isinstance(value, np.ndarray) and value.shape == (designs,)


def _row_of(values: Sequence[Any], row: int, designs: int) -> list[Any]:
    return [value[row] if _is_column(value, designs) else value for value in values]


def _table(result: Any, designs: int) -> np.ndarray | None:
    """Results as numbers, one row for each output; ``None`` if they are something else."""
    results = result if isinstance(result, tuple) else (result,)
    table = np.empty((len(results), designs))
    try:
        for row, value in enumerate(results):
            if np.shape(value) not in ((), (designs,)):
                return None
            table[row] = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return table


def _note_place(exc: Exception, title: str) -> None:
    """Add the function and the line of its code in which the error happened."""
    if getattr(exc, "__notes__", None):
        return  # it comes from a function that this one called
    trace = exc.__traceback__
    while trace is not None and trace.tb_frame.f_code is _CALL_CODE:
        trace = trace.tb_next
    if trace is None:
        exc.add_note(title)
        return
    # The first line is the ``def`` above the code that the user wrote.
    exc.add_note(f"{title}, line {trace.tb_lineno - trace.tb_frame.f_code.co_firstlineno}")


_CALL_CODE = FunctionBlock._call.__code__
