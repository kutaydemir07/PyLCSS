# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Options and results that all external solvers share."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from collections.abc import Callable


_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class SolverBackendError(RuntimeError):
    """An error while preparing, running or reading a solver run; the text is shown to the user."""


def validate_job_name(value: object, *, default: str) -> str:
    """Return the job name if it is allowed, or raise an error. It becomes a file name and a
    command-line argument, so only letters, digits and a few other characters are allowed, and no
    paths.
    """
    name = str(value or default).strip()
    if name in {".", ".."} or not _JOB_NAME_RE.fullmatch(name):
        raise SolverBackendError(
            "Solver job_name must be 1-128 characters and contain only ASCII "
            "letters, digits, dots, underscores, or hyphens."
        )
    return name


@dataclass
class ExternalRunConfig:
    """Options of a solver run."""

    executable: str | None = None
    secondary_executable: str | None = None
    work_dir: str | None = None
    run_solver: bool = False
    timeout_s: float = 3600.0
    job_name: str = "pylcss_case"
    cancel_callback: Callable[[], bool] | None = None
    progress_callback: Callable[[str], None] | None = None
    allow_partial_results: bool = False
    # Temperature of every node before the first step (°C): the state that
    # temperature-dependent material data and thermal strain start from.
    initial_temperature: float | None = None

    def validated_timeout(self) -> float:
        """Return the time limit in seconds if it is a positive number."""
        try:
            timeout = float(self.timeout_s)
        except (TypeError, ValueError) as exc:
            raise SolverBackendError("Solver timeout must be a number.") from exc
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise SolverBackendError(
                "Solver timeout must be finite and greater than zero."
            )
        return timeout

    def validated_job_name(self, *, default: str) -> str:
        """Return the job name after checking it."""
        return validate_job_name(self.job_name, default=default)
