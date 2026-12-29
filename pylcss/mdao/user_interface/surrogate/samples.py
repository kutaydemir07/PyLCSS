# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The samples of a function block, from its runs or from a file."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np

from pylcss.mdao.surrogate_modeling.block_sampling import BlockRuns, BlockSampling, RunOptions
from pylcss.mdao.surrogate_modeling.contracts import FloatArray
from pylcss.mdao.user_interface.run_control import duration_text
from pylcss.translation import tr

from .background_task import BackgroundTask
from .node_binding import NodeBinding

__all__ = ["Samples", "run_missing"]

_TEST_SEED = 1_000_000  # test samples are a spread of their own
_SHOWN_WAIT = 20.0  # seconds; a shorter one needs no announcement


@dataclass(frozen=True)
class Samples:
    """Samples to train and to test a surrogate of one function block."""

    binding: NodeBinding
    X: FloatArray
    y: FloatArray
    X_test: FloatArray
    y_test: FloatArray
    failed: int = 0
    # Only from runs of the function: how many to train and to test, and their designs.
    runs: tuple[int, int] | None = None
    designs: FloatArray | None = None
    origin: str | None = None  # changes with the ranges and the blocks in front
    file: str = ""  # only from a file

    @classmethod
    def none_yet(cls, binding: NodeBinding, sampling: BlockSampling) -> Samples:
        inputs, outputs = len(binding.input_names), len(binding.output_names)
        X, y = np.empty((0, inputs)), np.empty((0, outputs))
        designs = np.empty((0, len(sampling.ranges)))
        return cls(binding, X, y, X, y, 0, (0, 0), designs, sampling.origin)

    @property
    def count(self) -> int:
        return len(self.X) + len(self.X_test)

    def missing(self, wanted: tuple[int, int]) -> tuple[int, int]:
        """Return how many runs are missing to train and to test."""
        train, test = (max(0, more - done) for more, done in zip(wanted, self.runs))
        return train, test

    def with_runs(self, new: BlockRuns, for_test: bool) -> Samples:
        train, test = self.runs
        X, y = ("X_test", "y_test") if for_test else ("X", "y")
        return replace(
            self,
            **{X: np.vstack([getattr(self, X), new.X]), y: np.vstack([getattr(self, y), new.y])},
            failed=self.failed + len(new.failures),
            runs=(train, test + new.count) if for_test else (train + new.count, test),
            designs=_joined(self.designs, new.designs),
        )


def run_missing(
    samples: Samples,
    sampling: BlockSampling,
    wanted: tuple[int, int],
    options: RunOptions,
    task: BackgroundTask,
) -> tuple[Samples, str]:
    """Run the function for the samples that are missing.

    Returns all samples, also after a stop, and why the runs ended early.
    """
    missing = samples.missing(wanted)
    report = _Progress(sum(missing), task)
    for for_test, count in enumerate(missing):
        if not count:
            continue
        seed = samples.runs[for_test] + for_test * _TEST_SEED
        designs = sampling.spread_designs(count, seed, samples.designs)
        done = sum(samples.runs)
        runs = sampling.run(
            designs, lambda more, _failed: report(more), task.stopped, options
        )
        samples = samples.with_runs(runs, bool(for_test))
        report.finished += sum(samples.runs) - done
        if runs.error or task.stopped():
            return samples, runs.error
        if len(designs) < count:  # steps allow no other designs
            train, test = samples.runs
            samples = replace(samples, runs=(train, wanted[1]) if for_test else (wanted[0], test))
    return samples, ""


class _Progress:
    """Report the share of the runs and, if it takes long, the time that is left."""

    def __init__(self, total: int, task: BackgroundTask) -> None:
        self._total, self._task = total, task
        self._start = time.monotonic()
        self.finished = 0
        self(0)

    def __call__(self, more: int) -> None:
        done = self.finished + more
        left = (time.monotonic() - self._start) / max(done, 1) * (self._total - done)
        text = tr("{done} of {total} samples", done=done, total=self._total)
        if left > _SHOWN_WAIT:
            text = tr("{progress}, about {time} left", progress=text, time=duration_text(left))
        self._task.progress.emit(100 * done // self._total, text)


def _joined(known: FloatArray | None, new: FloatArray) -> FloatArray | None:
    """Projects of earlier versions do not know their designs."""
    return None if known is None else np.vstack([known, new])
