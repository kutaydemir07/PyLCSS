# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run designs at the same time, each in a process of its own.

CAD kernels and solvers are not thread-safe, but separate processes do not touch each
other. Most solvers gain little from the third or fourth thread, so several designs
with one thread each finish sooner than one after the other with all threads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
from multiprocessing.synchronize import Event
import os
from typing import TypeVar

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from pylcss.process_utils import worker_process_pool
from pylcss.project.links import open_project, set_open_project

from .contracts import FloatArray, StopFlag

__all__ = ["fitting_runs", "run_at_once"]

Outcome = TypeVar("Outcome")
_WAIT = 0.1  # seconds between two looks at the stop flag
_MOST_RUNS = 8
_RUN_MEMORY = 2e9  # bytes for the CAD kernel, the mesh and the solver of a usual study
_THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "PYLCSS_CALCULIX_THREADS",
    "PYLCSS_OPENCOURANT_THREADS",
)


def fitting_runs() -> int:
    """How many runs of a solver this computer can take at the same time."""
    memory = int(0.7 * psutil.virtual_memory().available / _RUN_MEMORY)
    return max(1, min(_MOST_RUNS, os.cpu_count() or 1, memory))


def run_at_once(
    prepare: Callable[[StopFlag], Callable[[FloatArray], Outcome]],
    designs: FloatArray,
    count: int,
    stopped: StopFlag,
) -> Iterator[tuple[int, Outcome]]:
    """Give the number and the outcome of each design, in the order they finish.

    ``prepare`` is called once in each of the ``count`` processes and returns what
    runs a design there. It has to be picklable. After a stop nothing more comes.
    """
    stop = multiprocessing.get_context("spawn").Event()
    threads = max(1, (os.cpu_count() or 1) // count)
    with worker_process_pool(count, _start, (prepare, stop, threads, open_project())) as pool:
        try:
            waiting = {pool.submit(_run, design): i for i, design in enumerate(designs)}
            while waiting and not stopped():
                finished, _others = wait(waiting, _WAIT, FIRST_COMPLETED)
                for future in finished:
                    yield waiting.pop(future), future.result()
        except BrokenProcessPool:
            raise RuntimeError(
                "A run ended its process, for example because the memory was not enough. "
                "Run fewer samples at the same time."
            ) from None
        finally:
            stop.set()


_run_design: Callable[[FloatArray], object]  # in the processes only


def _start(
    prepare: Callable[[StopFlag], Callable[[FloatArray], object]],
    stop: Event,
    threads: int,
    project: tuple,
) -> None:
    global _run_design
    for name in _THREAD_LIMITS:
        os.environ[name] = str(min(threads, _number(os.environ.get(name)) or threads))
    threadpool_limits(threads)
    set_open_project(*project)
    _run_design = prepare(stop.is_set)


def _run(design: FloatArray) -> object:
    return _run_design(np.asarray(design))


def _number(text: str | None) -> int:
    return int(text) if text and text.isdecimal() else 0
