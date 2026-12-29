# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One function per optimization method."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

from ..evaluator import Evaluator
from ..methods import L_SHADE, MULTI_START, NSGA2, SLSQP
from ..models import FloatArray
from ..settings import Settings
from .global_search import run_global
from .local import LocalSearch
from .multi_start import run_multi_start
from .nsga2 import run_nsga2
from .outcome import Outcome, ParetoOutcome


def _run_local(evaluator: Evaluator, start: FloatArray, settings: Settings) -> Outcome:
    return LocalSearch(evaluator, settings).run(start)


SOLVERS: Final[dict[str, Callable[[Evaluator, FloatArray, Settings], Outcome]]] = {
    SLSQP: _run_local,
    MULTI_START: run_multi_start,
    L_SHADE: run_global,
    NSGA2: run_nsga2,
}

__all__ = ["SOLVERS", "Outcome", "ParetoOutcome"]
