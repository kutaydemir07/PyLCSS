# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Thread limits for CalculiX child processes."""

from __future__ import annotations

import logging
import os


logger = logging.getLogger(__name__)

# Model size (nodes) from which more threads pay off.
LARGE_MODEL_NODES = 15_000


def model_node_count(mesh) -> int:
    """Node count of a solver mesh, or 0 when it cannot be read."""
    try:
        return int(mesh.p.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0


def default_calculix_threads(node_count: int, available: int) -> int:
    """Thread count for a model of *node_count* nodes on *available* CPUs.

    Measured with CalculiX 2.23 on quadratic tetrahedra: a 6.7k-node static
    model solved 14 % faster on two threads than on four, and a 44k-node
    model 11 % faster on eight than on four. Beyond eight threads the
    overhead outweighs the gain. An unknown size keeps four threads.
    """
    if node_count <= 0:
        wanted = 4
    elif node_count < LARGE_MODEL_NODES:
        wanted = 2
    else:
        wanted = 8
    return max(1, min(wanted, available))


def calculix_thread_environment(
    warnings: list[str], *, serial_equation_solver: bool = False, node_count: int = 0
) -> dict[str, str]:
    """Select solver threads without changing the application's environment.

    Large inherited OpenMP thread counts can make small and medium FEA models
    substantially slower, so the default follows the model size (see
    :func:`default_calculix_threads`), with a solver-specific override.
    BLAS runtimes receive the same limit so an inherited library setting
    cannot independently oversubscribe the solve.

    *serial_equation_solver* factorizes on one thread while assembly and
    stress recovery keep the others. CalculiX 2.23's multithreaded SPOOLES
    factorization inside a *FREQUENCY step is not reproducible: the same deck
    returns a spurious negative eigenvalue or shifted frequencies in about one
    run in four, with or without supports.
    """
    available = max(1, os.cpu_count() or 1)
    threads = default_calculix_threads(int(node_count or 0), available)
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

    logger.info("CalculiX: using %d thread(s) (%s).", threads, source)
    environment = {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    if serial_equation_solver:
        environment["CCX_NPROC_EQUATION_SOLVER"] = "1"
    return environment
