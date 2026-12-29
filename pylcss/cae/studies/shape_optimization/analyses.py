# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CalculiX analyses of a design: static, natural frequency and buckling."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

from ..solvers import FEASolverSettings, solve_fea


def solve_load_case(
    study: Any, model: Any, loads: Sequence[Mapping[str, Any]], settings: FEASolverSettings, job_name: str,
    cancel_callback: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Result of the analysis in *settings* under *loads*."""
    return solve_fea(
        model.components, model.supports, list(loads), settings, cancel_callback, job_name,
        selection_sets=study.selection_sets)


def lowest_natural_frequency(
    study: Any, model: Any, job_name: str, cancel_callback: Callable[[], bool] | None = None,
) -> float:
    """Lowest natural frequency in Hz with the supports of the study and without loads."""
    result = solve_load_case(study, model, [], _settings(study, "Modal", 1), job_name, cancel_callback)
    return min(result.get("frequencies_hz") or [math.nan])


def lowest_buckling_factor(
    study: Any, model: Any, loads: Sequence[Mapping[str, Any]], job_name: str,
    cancel_callback: Callable[[], bool] | None = None,
) -> float:
    """Factor on *loads* at which the design buckles, infinite when only reversed loads buckle it."""
    # A negative factor belongs to loads in the opposite direction, so a few more modes are needed.
    result = solve_load_case(study, model, loads, _settings(study, "Linear Buckling", 4), job_name, cancel_callback)
    factors = [mode["factor"] for mode in result.get("buckling_factors") or []]
    if not factors:
        return math.nan
    return min((factor for factor in factors if factor > 0.0), default=math.inf)


def _settings(study: Any, analysis_type: str, modes: int) -> FEASolverSettings:
    settings = study.solver.fea_solver_proxy()
    settings.set_property("analysis_type", analysis_type)
    settings.set_property("num_modes", modes)
    return settings
