# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The optimization methods, by the names that project files store."""

from __future__ import annotations

from typing import Final

from .models import Problem

SLSQP: Final = "SLSQP"
MULTI_START: Final = "Multi-Start"
L_SHADE: Final = "L-SHADE"
NSGA2: Final = "NSGA-II"
METHODS: Final = (SLSQP, MULTI_START, L_SHADE, NSGA2)


def check_method(method: str, problem: Problem) -> None:
    """Raise ``ValueError`` if the method cannot solve this kind of problem."""
    if method == NSGA2 and len(problem.objectives) < 2:
        raise ValueError("NSGA-II needs at least two objectives.")
    stepped = [item.name for item in problem.variables if item.step is not None]
    if stepped and method in (SLSQP, MULTI_START):
        raise ValueError(
            f"This solver cannot change variables with a step ({', '.join(stepped)}). "
            "Choose L-SHADE."
        )


__all__ = ["L_SHADE", "METHODS", "MULTI_START", "NSGA2", "SLSQP", "check_method"]
