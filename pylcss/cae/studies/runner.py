# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Run a study. The steps of each study type are fixed:

* FEA (``fea_run``): parts -> meshes -> supports and loads -> CalculiX for each load case
* Crash (``crash_run``): parts -> meshes -> supports and impact -> OpenCourant
* Topology optimization: design space -> supports and loads -> optimization -> surface
* Generative design (``generative_design``): design space -> many optimizations, each with an FEA
* Shape and size optimization (``shape_optimization``): FEA of many designs
* Lattice infill: body -> lattice geometry
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .condition_payloads import ConditionPayloads
from .coordinate_systems import structural_material
from .crash_run import run_crash_study
from .fea_run import run_fea
from .geometry_cache import GeometryCache
from .load_factors import loads_of_case
from .model import Study
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .settings import SettingsBlock, StudyError
from .study_result import StudyResult


def run_study(
    study: Study,
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    cache: GeometryCache | None = None,
    settings_runner: Callable[..., Any] | None = None,
    input_file_dir: str | None = None,
    finish_callback: CancelCallback | None = None,
    mesh_only: bool = False,
) -> StudyResult:
    """Run *study* and return its results; raise StudyError with the reason.

    *settings_runner* runs topology, lattice, shape and size studies in another way, for example in
    a separate process, so that the window stays responsive. *input_file_dir* writes the CalculiX,
    OpenCourant or OpenFOAM input to that folder without starting the solver; each
    result then names its ``input_file``. *finish_callback* ends a CFD run early and keeps its
    result, and *mesh_only* builds nothing but its mesh.
    """
    issues = study.issues()
    if issues:
        raise StudyError("\n".join(issues))
    if input_file_dir and study.kind not in {"fea", "crash", "cfd"}:
        raise StudyError(f"{study.title} studies have no solver input file.")
    study.set_project_dir(study.project_dir)
    started = time.perf_counter()
    if input_file_dir:
        study.solver.input_file_dir = str(input_file_dir)
    try:
        result = _run(
            study, cache or GeometryCache(), progress_callback, cancel_callback, settings_runner, finish_callback, mesh_only)
    finally:
        if input_file_dir:
            study.solver.input_file_dir = None
    result.elapsed_s = time.perf_counter() - started
    if study.kind == "fea" and not input_file_dir:
        _check_optimized_design(study, result)
    for payload in result.results.values():
        payload["study_name"] = study.name
        result.warnings.extend(str(warning) for warning in payload.get("warnings") or [])
    return result


def _run(study, cache, progress_callback, cancel_callback, settings_runner, finish_callback, mesh_only) -> StudyResult:
    if study.kind == "cfd":
        from .cfd import run_cfd

        return run_cfd(study, cache, progress_callback, cancel_callback, finish_callback, mesh_only=mesh_only)
    if study.kind == "fea":
        return run_fea(study, cache, progress_callback, cancel_callback)
    if study.kind == "crash":
        return run_crash_study(study, cache, progress_callback, cancel_callback)
    if study.kind == "generative":
        from .generative_design.exploration import explore

        return explore(study, cache, progress_callback, cancel_callback, finish_callback)
    if study.kind in {"topopt", "lattice"}:
        return _run_density(study, cache, progress_callback, cancel_callback, settings_runner)
    if settings_runner is not None:
        return settings_runner(study, progress_callback=progress_callback, cancel_callback=cancel_callback)
    from .shape_optimization import run_shape_optimization

    return run_shape_optimization(
        study, cache, progress_callback=progress_callback, cancel_callback=cancel_callback)


# -- topology optimization and lattice infill ----------------------------------------------
def prepare_density_settings(study: Study, cache: GeometryCache) -> SettingsBlock:
    """Give the design space, material, supports and loads to the settings of the optimization."""
    part = study.part()
    inputs: dict[str, Any] = {"design_domain": cache.shape(part)}
    if study.kind == "topopt":
        payloads = ConditionPayloads(study, cache)
        loads = payloads.loads()
        inputs.update(
            material=structural_material(study, part), supports=payloads.supports(),
            loads=[record for records in loads.values() for record in records])
        if study.load_cases:
            inputs["load_cases"] = [
                {"name": case.name, "loads": loads_of_case(case, loads), "weight": case.weight}
                for case in study.load_cases]
    study.solver.inputs = inputs
    return study.solver


def _run_density(study, cache, progress_callback, cancel_callback, settings_runner) -> StudyResult:
    stage(progress_callback, f"Preparing {study.part().name}")
    settings = prepare_density_settings(study, cache)
    if settings_runner is not None:
        output = settings_runner(settings, progress_callback, cancel_callback)
    else:
        output = settings.run(progress_callback=progress_callback, cancel_callback=cancel_callback)
    if output is None:
        check_cancel(cancel_callback)
        raise StudyError(settings.get_error() or f"{study.title} did not produce a result.")
    settings._last_result = output
    return StudyResult(study.kind, {study.title: output})


# -- check of an exported design -----------------------------------------------------------
def _check_optimized_design(study: Study, result: StudyResult) -> None:
    """Compare the analysis of an exported design with what the optimization promised."""
    verification = study.info.get("optimization_verification")
    if not isinstance(verification, dict) or not verification.get("cases"):
        return
    from .shape_optimization import evaluate_export_verification, export_verification_signature

    report = evaluate_export_verification(verification, result.results)
    include_scopes = bool(verification.get("signature_includes_scopes"))
    if verification.get("setup_signature") != export_verification_signature(study, include_scopes=include_scopes):
        report["status"] = "Setup changed"
        report["failures"].insert(0, "Geometry, materials, selections, loads, or solver settings changed.")
    if verification.get("manual_scope_review"):
        report["scope_note"] = ("Some selections were made again on the imported STEP body. "
                                "Check them before you use this result.")
        if report["status"] == "Passed":
            report["status"] = "Review scopes"
    for payload in result.results.values():
        payload["cad_verification"] = report
