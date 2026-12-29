# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Number of threads for CalculiX."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar


logger = logging.getLogger(__name__)

# Model size (nodes) from which more threads pay off.
LARGE_MODEL_NODES = 15_000

_THREAD_LIMIT: ContextVar[int | None] = ContextVar("calculix_thread_limit", default=None)


@contextmanager
def calculix_thread_limit(threads: int):
    """Most threads that a CalculiX run started here may use, for runs that share the processor."""
    token = _THREAD_LIMIT.set(max(1, threads))
    try:
        yield
    finally:
        _THREAD_LIMIT.reset(token)


def default_calculix_threads(node_count: int, available: int, contact: bool = False) -> int:
    """Thread count for a model of *node_count* nodes on *available* CPUs.

    Measured with CalculiX 2.23 on quadratic tetrahedra: a 6.7k-node static
    model solved 14 % faster on two threads than on four, and a 44k-node
    model 11 % faster on eight than on four. Beyond eight threads the
    overhead outweighs the gain. An unknown size keeps four threads.
    Contact surfaces make many small elements, and assembling them runs in
    parallel: a 3.9k-node model took 34 s on one thread, 22 s on two, 16 s on four.
    """
    if node_count <= 0:
        wanted = 4
    elif node_count < LARGE_MODEL_NODES and not contact:
        wanted = 2
    else:
        wanted = 8
    return max(1, min(wanted, available))


def calculix_thread_environment(
    warnings: list[str], *, serial_equation_solver: bool = False, node_count: int = 0, contact: bool = False,
) -> dict[str, str]:
    """Return the environment for CalculiX with its number of threads. Too many threads make small
    and medium models slower, so the number follows the model size (see
    :func:`default_calculix_threads`) unless it was set for CalculiX. The BLAS libraries get the
    same limit.

    *serial_equation_solver* factorizes on one thread while assembly and
    stress recovery keep the others. CalculiX 2.23's multithreaded SPOOLES
    factorization inside a *FREQUENCY step is not reproducible: the same deck
    returns a spurious negative eigenvalue or shifted frequencies in about one
    run in four, with or without supports.
    """
    available = max(1, os.cpu_count() or 1)
    threads = default_calculix_threads(int(node_count or 0), available, contact)
    setting = os.environ.get("PYLCSS_CALCULIX_THREADS")
    source = "default"
    if setting is not None:
        try:
            requested = int(setting)
            if requested <= 0:
                raise ValueError
        except ValueError:
            message = (
                f"Invalid PYLCSS_CALCULIX_THREADS={setting!r}; expected a positive "
                f"integer. Using {threads} CalculiX thread(s)."
            )
            warnings.append(message)
            logger.warning(message)
        else:
            threads = min(requested, available)
            source = "PYLCSS_CALCULIX_THREADS"
            if requested > available:
                message = (
                    f"PYLCSS_CALCULIX_THREADS={requested} exceeds the {available} "
                    f"available logical CPU(s); using {threads} CalculiX thread(s)."
                )
                warnings.append(message)
                logger.warning(message)

    limit = _THREAD_LIMIT.get()
    if limit is not None and limit < threads:
        threads, source = limit, "parallel runs"
    logger.info("CalculiX: using %d thread(s) (%s).", threads, source)
    environment = {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    if serial_equation_solver:
        environment["CCX_NPROC_EQUATION_SOLVER"] = "1"
    return environment
