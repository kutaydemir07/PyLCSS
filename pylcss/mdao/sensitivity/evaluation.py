# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run the model for the designs of an analysis."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from pylcss.mdao.batch import EvaluationCancelled, ModelFunction, batch_evaluator_for

from .design import FloatArray, SaltelliDesign

__all__ = ["ModelRuns", "run_model"]

_FIRST_CHUNK = 16
_HOPELESS = 48  # evaluations without any value, after which the rest is not worth the time
_CHUNK_SECONDS = 0.5  # a chunk that takes longer delays Stop noticeably


@dataclass
class ModelRuns:
    """The outputs of a design as ``(output, base sample, column)``; failed runs hold NaN."""

    design: SaltelliDesign
    outputs: tuple[str, ...]
    values: FloatArray
    finished: np.ndarray = field(repr=False)
    error: str = ""

    @classmethod
    def prepare(cls, design: SaltelliDesign, outputs: Sequence[str], earlier: ModelRuns | None = None) -> ModelRuns:
        """No runs yet, except those of *earlier*, whose design has the same inputs and seed."""
        runs = cls(design, tuple(outputs), np.full((len(outputs), *design.shape), np.nan), np.zeros(design.shape, bool))
        if earlier is not None:
            rows = min(design.base_samples, earlier.design.base_samples)
            runs.values[:, :rows] = earlier.values[:, :rows]
            runs.finished[:rows] = earlier.finished[:rows]
            runs.error = earlier.error
        return runs

    @property
    def complete(self) -> int:
        """How many base samples from the start have all their runs."""
        missing = ~self.finished.all(axis=1)
        return int(np.argmax(missing)) if missing.any() else len(missing)


def run_model(
    model: ModelFunction,
    runs: ModelRuns,
    constants: Mapping[str, Any],
    *,
    should_stop: Callable[[], bool] = lambda: False,
    progress: Callable[[int], None] = lambda _done: None,
) -> bool:
    """Do the missing runs and return whether all are finished.

    The model gets arrays of growing length: short ones first, so that a slow model still
    reports progress and can be stopped between two chunks.
    """
    evaluator = batch_evaluator_for(model)
    missing = np.flatnonzero(~runs.finished)
    done = runs.finished.size - len(missing)
    size, cost_per_run = _FIRST_CHUNK, 0.0
    while len(missing):
        if should_stop():
            return False
        chunk, missing = missing[:size], missing[size:]
        began = time.perf_counter()
        try:
            result = evaluator.evaluate(
                {**runs.design.columns(chunk), **constants}, runs.outputs, len(chunk), should_stop=should_stop,
                progress=lambda count, _size, before=done: progress(before + count),
            )
        except EvaluationCancelled:
            return False
        elapsed = time.perf_counter() - began
        rows, columns = np.divmod(chunk, runs.design.shape[1])
        runs.values[:, rows, columns] = result.values
        runs.finished[rows, columns] = True
        if result.errors and not runs.error:
            runs.error = result.errors[min(result.errors)]
        done += len(chunk)
        if done >= _HOPELESS and not np.isfinite(runs.values).any():
            raise ValueError(f"The first {done:,} evaluations all failed. First error: {runs.error or 'no finite value'}")
        previous_cost, cost_per_run = cost_per_run, elapsed / len(chunk)
        if not result.vectorized:
            size = max(1, min(4 * size, int(_CHUNK_SECONDS / max(cost_per_run, 1e-9))))
        elif elapsed < _CHUNK_SECONDS or cost_per_run < 0.5 * previous_cost:
            # A model with a high fixed cost per call is slow even for short arrays, but it
            # gains from longer ones.
            size *= 4
    return True
