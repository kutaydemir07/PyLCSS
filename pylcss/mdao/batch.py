# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Evaluate many designs with one named-output model.

:class:`BatchEvaluator` passes whole arrays to the model where that gives the same
results as one call per design, see :mod:`pylcss.mdao.array_run`. It hands out
read-only arrays, because ``a *= 1000`` would change what the next block reads. Any
disagreement switches the model to one design at a time for good.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import threading
from typing import Any
import weakref

import numpy as np

from .array_run import EvaluationCancelled, RowCheck, array_run, failure_text, rows_agree

logger = logging.getLogger(__name__)

ModelFunction = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class BatchResult:
    """Outputs as ``(output, sample)`` plus one error text per failed sample."""

    values: np.ndarray
    errors: dict[int, str]
    vectorized: bool


class BatchEvaluator:
    """Evaluate one model for many designs, using arrays only when that is safe."""

    def __init__(self, model: ModelFunction) -> None:
        self._model = model
        self._row_by_row = False
        self._check = RowCheck()

    def evaluate(
        self,
        inputs: Mapping[str, Any],
        output_names: Sequence[str],
        sample_count: int,
        *,
        should_stop: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> BatchResult:
        """Evaluate ``sample_count`` designs given as one array per input name.

        Scalars are broadcast. Failed samples hold NaN and are explained in
        ``errors``. ``should_stop`` is polled between single-design calls and
        raises :class:`EvaluationCancelled`; the model may raise it as well.
        """
        names = list(output_names)
        columns = {
            name: _read_only_column(value, sample_count)
            for name, value in inputs.items()
        }
        if sample_count > 1 and not self._row_by_row:
            result = self._evaluate_arrays(columns, names, sample_count, should_stop)
            if result is not None:
                if progress is not None:
                    progress(sample_count, sample_count)
                return result

        values = np.full((len(names), sample_count), np.nan)
        errors: dict[int, str] = {}
        for index in range(sample_count):
            _raise_if_stopped(should_stop)
            try:
                values[:, index] = self._evaluate_row(columns, names, index)
            except EvaluationCancelled:
                raise
            except Exception as exc:
                errors[index] = failure_text(exc)
            if progress is not None:
                progress(index + 1, sample_count)
        return BatchResult(values, errors, False)

    def _evaluate_arrays(
        self,
        columns: Mapping[str, np.ndarray],
        names: list[str],
        sample_count: int,
        should_stop: Callable[[], bool] | None,
    ) -> BatchResult | None:
        try:
            with array_run(sample_count, should_stop) as run:
                values = _output_matrix(self._model(**columns), names, sample_count)
        except EvaluationCancelled:
            raise
        except Exception:
            # The model needs one design at a time. That also shows which errors belong
            # to which design.
            logger.debug("The model cannot be run with arrays.", exc_info=True)
            return None
        # Such a design has no outputs at all, as when a single design raises.
        values[:, list(run.failures)] = np.nan

        rows = self._check.rows(sample_count, tuple(names))
        if rows and run.failures:  # it has to fail alone, too
            rows.append(min(run.failures))
        for index in rows:
            _raise_if_stopped(should_stop)
            try:
                expected = self._evaluate_row(columns, names, index)
            except EvaluationCancelled:
                raise
            except Exception:
                expected = np.full(len(names), np.nan)
            if not rows_agree(values[:, index], expected, values):
                self._row_by_row = True
                logger.warning(
                    "The model gives different results for arrays and for single designs, for "
                    "example because it uses np.max([a, b]) instead of np.maximum(a, b). It is "
                    "evaluated one design at a time, which is slower."
                )
                return None
        return BatchResult(values, run.failures, True)

    def _evaluate_row(
        self, columns: Mapping[str, np.ndarray], names: list[str], index: int
    ) -> np.ndarray:
        row = {name: values[index] for name, values in columns.items()}
        return _output_matrix(self._model(**row), names, 1)[:, 0]


def _raise_if_stopped(should_stop: Callable[[], bool] | None) -> None:
    if should_stop is not None and should_stop():
        raise EvaluationCancelled("The model evaluation was stopped.")


_evaluators: weakref.WeakKeyDictionary[Any, BatchEvaluator] = (
    weakref.WeakKeyDictionary()
)
_evaluators_lock = threading.Lock()


def batch_evaluator_for(model: ModelFunction) -> BatchEvaluator:
    """Return the evaluator that remembers whether ``model`` accepts arrays."""
    with _evaluators_lock:
        try:
            evaluator = _evaluators.get(model)
            if evaluator is None:
                # The table must not keep the model alive through its evaluator.
                evaluator = BatchEvaluator(_weak_call(model))
                _evaluators[model] = evaluator
        except TypeError:
            return BatchEvaluator(model)
    return evaluator


def _weak_call(model: ModelFunction) -> ModelFunction:
    reference = weakref.ref(model)

    def call(**inputs: Any) -> Mapping[str, Any]:
        target = reference()
        if target is None:
            raise RuntimeError("The system model is no longer available.")
        return target(**inputs)

    return call


def _read_only_column(value: Any, sample_count: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 0:
        column = np.full(sample_count, array.item())
    elif array.shape == (sample_count,):
        column = array.copy()
    else:
        raise ValueError(
            f"A design variable has shape {array.shape}; expected ({sample_count},)."
        )
    column.flags.writeable = False
    return column


def _output_matrix(
    result: Any, output_names: Sequence[str], sample_count: int
) -> np.ndarray:
    if not isinstance(result, Mapping):
        raise TypeError("Model result is not a mapping.")
    matrix = np.full((len(output_names), sample_count), np.nan)
    for index, name in enumerate(output_names):
        if name not in result:
            continue
        values = np.asarray(result[name])
        if values.ndim == 0:
            matrix[index, :] = values.item()
        elif values.size == sample_count:
            matrix[index, :] = values.reshape(sample_count)
        else:
            raise ValueError(
                f"Quantity of interest {name!r} has {values.size} values; expected {sample_count}."
            )
    return matrix


__all__ = [
    "BatchEvaluator",
    "BatchResult",
    "EvaluationCancelled",
    "ModelFunction",
    "batch_evaluator_for",
]
