# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Run an FEA study: mesh the parts, apply the supports and loads, and solve every load case."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .analysis_model import AnalysisModel, build_analysis_model
from .load_factors import loads_of_case
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .solvers import solve_fea
from .study_result import StudyResult, compare_load_cases

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .model import Study

_STATIC = "Static Structural"


def run_fea(
    study: Study, cache: GeometryCache, progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
) -> StudyResult:
    settings = study.solver
    model = build_analysis_model(study, cache, progress_callback, cancel_callback)
    measure = _response_limits(study, model)
    analysis = settings.get_property("analysis_type")
    cases = study.load_case_list()
    if not study.loads_act:
        cases = cases[:1]  # the natural frequencies of an unloaded part do not depend on the load case
    names = _result_names(analysis, [case.name for case in cases])
    results: dict[str, dict[str, Any]] = {}
    for number, (case, name, job) in enumerate(zip(cases, names, _job_names(settings, names)), start=1):
        check_cancel(cancel_callback)
        what = f"{name} ({number}/{len(cases)}, CalculiX)" if len(cases) > 1 else f"{analysis} (CalculiX)"
        stage(progress_callback, f"Solving {what}")
        payload = results[name] = solve_fea(
            model.components, model.supports, loads_of_case(case, model.loads), settings, cancel_callback, job,
            selection_sets=study.selection_sets, keyword_edits=study.keyword_edits)
        if model.notes:
            payload.setdefault("warnings", []).extend(model.notes)
        payload["load_case"] = name
        if measure is not None:
            payload["scoped_responses"] = measure(name, payload)
    if analysis == _STATIC and not settings.input_file_dir:
        results.update(compare_load_cases(results, study.unique_name("Envelope (Max)", results)))
    return StudyResult("fea", results)


def _result_names(analysis: str, cases: list[str]) -> list[str]:
    if analysis == _STATIC:
        return cases
    return [analysis] if len(cases) == 1 else [f"{analysis} - {case}" for case in cases]


def _job_names(settings: Any, names: list[str]) -> list[str]:
    """The names of the input files. In a folder that the cases share, every case has files of its own."""
    if not (settings.input_file_dir or str(settings.get_property("external_work_dir") or "").strip()):
        return ["pylcss_calculix"] * len(names)
    jobs: list[str] = []
    for number, name in enumerate(names, start=1):
        text = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "case"
        job = f"pylcss_{text}"[:128]
        if job.lower() in {other.lower() for other in jobs}:
            job = f"{job[:120]}_{number}"
        jobs.append(job)
    return jobs


def _response_limits(study: Study, model: AnalysisModel) -> Callable[[str, dict[str, Any]], Any] | None:
    """Measures the limits of the optimization that this study checks, in the result of a load case."""
    verification = study.info.get("optimization_verification") or {}
    limits = [] if study.solver.input_file_dir else verification.get("response_limits") or []
    if not limits:
        return None
    from .shape_optimization.responses import measure_response_limits, resolve_response_nodes, validate_response_limits

    validate_response_limits(study, limits)
    nodes = resolve_response_nodes(model.components, study.selection_sets, limits)
    return lambda name, payload: measure_response_limits(name, payload, limits, nodes, verification["stress_metric"])
