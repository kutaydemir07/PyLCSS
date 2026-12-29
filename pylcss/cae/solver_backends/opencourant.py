# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Run a crash study with OpenCourant: write its input, start Starter and Engine, read the results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.execution import make_work_dir, tail
from pylcss.cae.solver_backends.mesh import shell_quad_triangles
from pylcss.cae.solver_backends.opencourant_animation import Frame, read_animation
from pylcss.cae.solver_backends.opencourant_deck import RunControls, build_engine_deck, build_keyword_deck
from pylcss.cae.solver_backends.opencourant_history import read_time_history
from pylcss.cae.solver_backends.opencourant_results import build_crash_result, node_masses
from pylcss.cae.solver_backends.opencourant_runtime import (
    native_run_directory,
    read_solver_messages,
    resolve_opencourant_executables,
    run_engine,
    run_starter,
)
from pylcss.cae.solver_backends.opencourant_time_step import automatic_time_step
from pylcss.process_utils import windows_io_path

__all__ = ["run_opencourant_crash"]

Report = Callable[[str, float | None], None]


def _write(path: Path, content: str) -> None:
    try:
        windows_io_path(path).write_text(content, encoding="utf-8")
    except OSError as exc:
        raise SolverBackendError(f"Could not write {path}: {exc}") from exc


def _solve(starter: str | None, engine: str | None, work_dir: Path, job_name: str, controls: RunControls,
           mesh: Any, node_mass: np.ndarray, config: ExternalRunConfig, report: Report) -> tuple[list[Frame], dict[str, Any], str]:
    """Run both programs in the folder of the input files; returns the animation, the history and the log."""
    for name, program in (("Starter", starter), ("Engine", engine)):
        if program is None:
            raise SolverBackendError(f"The OpenCourant {name} was not found. Set it under Solver programs in the main "
                                     "menu, or run scripts/install_solvers.py --only opencourant.")
    # A quadrilateral shell is stored as two triangles.
    elements = np.asarray(mesh.t).shape[1] - len(shell_quad_triangles(mesh))
    options: dict[str, Any] = {
        "timeout_s": config.validated_timeout(), "cancel_callback": config.cancel_callback, "job_name": job_name}
    with native_run_directory(work_dir, job_name) as folder:
        report("OpenCourant Starter · Checking the model", None)
        starter_log = run_starter(starter, folder / f"{job_name}.k", work_dir=folder, **options)
        if controls.mass_scaling_step is None:
            step = automatic_time_step(folder / f"{job_name}_0000.out", node_mass)
            controls = replace(controls, mass_scaling_step=controls.time_step_scale * step)
        # This replaces the Engine file that the Starter writes.
        _write(folder / f"{job_name}_0001.rad", build_engine_deck(job_name, controls))
        report("OpenCourant Engine", 0.0)
        engine_log = run_engine(engine, folder / f"{job_name}_0001.rad", work_dir=folder, element_count=elements,
                                on_time=lambda time_ms: report("OpenCourant Engine", time_ms), **options)
        report("Reading the results", None)
        frames, history = read_animation(folder, job_name, mesh), read_time_history(folder, job_name)
    return frames, history, tail(engine_log + "\n" + starter_log)


def run_opencourant_crash(
    mesh: Any,
    material: dict[str, Any],
    supports: list[dict[str, Any]],
    impact: dict[str, Any],
    config: ExternalRunConfig,
    controls: RunControls,
    *,
    acceleration_cfc: int = 60,
    force_cfc: int = 600,
    progress_callback: Report | None = None,
) -> dict[str, Any]:
    """Write the input files of a crash study and, if *config* asks for it, solve them and return the results."""
    report = progress_callback or (lambda _stage, _time_ms: None)
    job_name = config.validated_job_name(default="pylcss_opencourant")
    work_dir = make_work_dir("pylcss_opencourant_", config.work_dir, isolate=True)
    report("Writing OpenCourant input", None)
    warnings: list[str] = []
    deck = build_keyword_deck(mesh, material, supports, impact, controls, warnings)
    keyword_file, engine_file = work_dir / f"{job_name}.k", work_dir / f"{job_name}_0001.rad"
    _write(keyword_file, deck.text)
    _write(engine_file, build_engine_deck(job_name, controls))
    starter, engine = resolve_opencourant_executables(config.executable, config.secondary_executable)
    run = {"backend": "OpenCourant", "wall": deck.wall, "input_file": str(keyword_file), "engine_file": str(engine_file),
           "work_dir": str(work_dir), "solver_executable": starter}
    if not config.run_solver:
        if controls.mass_scaling_step is None:
            warnings.append("The written files have no mass scaling. A run sets it after the Starter has read the model.")
        return {**run, "type": "external_solver", "external_status": "deck_written", "mesh": mesh,
                "end_time": controls.end_time, "warnings": warnings}

    frames, history, log = _solve(
        starter, engine, work_dir, job_name, controls, mesh, node_masses(mesh, material), config, report)
    try:
        result = build_crash_result(
            mesh=mesh, material=material, frames=frames, solver_history=history,
            measurement={**deck.measurement, "solver_messages": read_solver_messages(work_dir, job_name)},
            engine_listing=work_dir / f"{job_name}_0001.out", end_time=controls.end_time,
            acceleration_cfc=acceleration_cfc, force_cfc=force_cfc, warnings=warnings)
    except ValueError as exc:
        raise SolverBackendError(f"The crash results could not be calculated: {exc} Solver files: {work_dir}") from exc
    return {**result, **run, "solver_log": log}
