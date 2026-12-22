# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX static-structural backend adapter."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.calculix_deck import (
    _build_input_deck,
)
from pylcss.cae.solver_backends.calculix_results import (
    _ingest_frd_into_result,
    parse_calculix_cvg,
    parse_calculix_sta,
)
from pylcss.cae.solver_backends.calculix_locale_fix import calculix_launch_path
from pylcss.cae.solver_backends.calculix_loads import with_initial_temperature
from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_environment, model_node_count
from pylcss.cae.solver_backends.calculix_assembly import (
    ContactOptions,
    assembly_result_summary,
    prepare_calculix_assembly,
)
from pylcss.cae.solver_backends.execution import (
    make_work_dir,
    resolve_executable,
    run_process,
    tail,
)
from pylcss.cae.solver_backends.validation import validate_isotropic_material
from pylcss.cae.solver_backends.validation import record_list


_STATIC_PIVOT_RE = re.compile(r"Number of static pivots\s+(\d+)")


def _warn_on_static_pivots(stdout: str, warnings: list[str]) -> None:
    """Surface PaStiX static pivoting on the final factorization."""
    matches = _STATIC_PIVOT_RE.findall(stdout)
    if not matches:
        return
    pivots = int(matches[-1])
    if pivots > 0:
        warnings.append(
            f"CalculiX applied {pivots} static pivot(s) during the final "
            "factorization. Verify that the model has no unconstrained "
            "rigid-body modes or severely ill-conditioned regions."
        )


def _read_missed_tie_nodes(path: Path, previous_mtime_ns: int) -> list[int]:
    """Read the fresh CalculiX node set for slave nodes omitted from tie constraints."""
    try:
        if path.stat().st_mtime_ns == previous_mtime_ns:
            return []
        with path.open(encoding="ascii", errors="replace") as stream:
            return sorted({
                int(token) for line in stream if not line.lstrip().startswith("*")
                for token in line.replace(",", " ").split() if token.isdecimal()
            })
    except FileNotFoundError:
        return []


def _collect_calculix_failure_context(
    work_dir: Path, job_name: str, returncode: int, executable: str
) -> str:
    """Build a diagnostic block when ccx exits non-zero with little to no stdout.

    Reads the small log files CalculiX writes (.sta, .cvg, .dat, .log) and
    surfaces them.  Also detects common Windows native failure codes such as
    0xC0000135 (missing DLL) and 0xC0000005 (access violation: the Fortran
    runtime's locale bug when unpatched, or memory exhaustion).
    """
    parts: list[str] = []
    parts.append(f"Exit code: {returncode} (0x{(returncode & 0xFFFFFFFF):08X})")
    parts.append(f"Executable: {executable}")
    launched = calculix_launch_path(executable)
    if launched != str(executable):
        parts.append(f"Started as: {launched} (the copy without the Fortran runtime's locale bug)")

    if returncode in (-1073741515, 3221225781):
        parts.append(
            "Windows reports STATUS_DLL_NOT_FOUND (0xC0000135).  This ccx "
            "binary needs a runtime DLL that is not next to it on PATH.  The "
            "'ccx_dynamic.exe' build requires Intel MKL's mkl_rt.2.dll; use "
            "'ccx_static.exe' instead (already preferred by install_solvers.py "
            "as of CalculiX 2.23).  Re-run:  python scripts/install_solvers.py "
            "--only ccx  to refresh the path."
        )
    elif returncode in (-1073741819, 3221225477):
        parts.append("Windows reports STATUS_ACCESS_VIOLATION (0xC0000005).")
        if str(executable).lower().endswith(".exe") and launched == str(executable):
            parts.append(
                "This CalculiX ran without the PyLCSS fix for the locale "
                "use-after-free of its Fortran runtime (PYLCSS_CALCULIX_LOCALE_FIX "
                "is off, or the build does not match the known pattern). That bug "
                "stops about one run in tens at random; when the same model solves "
                "on a second try, it is the cause."
            )
        parts.append(
            "On large meshes the sparse direct equation solver may also have "
            "exhausted the available RAM or the Windows commit limit (buffered "
            "solver output right before the crash may be missing above).  Try "
            "a coarser element size, linear C3D4 elements, closing other "
            "memory-heavy applications, or increasing the Windows paging file."
        )

    for ext in (".sta", ".cvg", ".log", ".dat"):
        path = work_dir / f"{job_name}{ext}"
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        content = content.strip()
        if not content:
            continue
        parts.append(f"--- {path.name} (last 2000 chars) ---\n{tail(content, 2000)}")
    return "\n".join(parts)


def resolve_calculix_executable(override: str | None = None) -> str | None:
    """Resolve the preferred CalculiX executable without launching it."""
    return resolve_executable(
        override,
        env_vars=("PYLCSS_CALCULIX_CCX", "CALCULIX_CCX"),
        # Prefer the self-contained static build.  Dynamic builds are a final
        # fallback because they may require Intel MKL runtime DLLs.
        candidates=(
            "ccx_static",
            "ccx_static.exe",
            "ccx",
            "ccx.exe",
            "ccx_dynamic",
            "ccx_dynamic.exe",
        ),
    )


def check_calculix_deck(path: Path, *, executable=None, timeout_s=120.0, cancel_callback=None):
    """Run CalculiX's geometry and equation setup check across every step of the deck."""
    executable = resolve_calculix_executable(executable)
    if executable is None:
        raise SolverBackendError("CalculiX executable not found. Set it in Tools > Solver Programs.")
    source = path.read_text(encoding="utf-8").splitlines()
    deck = []
    keyword = ""
    in_step = False
    step_count = 0
    skipped_outputs = {
        "EL FILE", "NODE FILE", "CONTACT FILE",
        "EL PRINT", "NODE PRINT", "CONTACT PRINT", "SECTION PRINT",
        "NODE OUTPUT", "ELEMENT OUTPUT",
    }
    procedure_keywords = {
        "STATIC", "FREQUENCY", "BUCKLE", "HEAT TRANSFER",
        "COUPLED TEMPERATURE-DISPLACEMENT", "UNCOUPLED TEMPERATURE-DISPLACEMENT",
        "DYNAMIC", "MODAL DYNAMIC", "STEADY STATE DYNAMICS", "COMPLEX FREQUENCY",
    }
    for line in source:
        if line.startswith("*") and not line.startswith("**"):
            keyword = line[1:].split(",", 1)[0].strip().upper()
            if keyword == "STEP":
                in_step = True
                step_count += 1
                deck.extend(("*STEP", "*NO ANALYSIS"))
                continue
            if keyword == "END STEP":
                in_step = False
                deck.append("*END STEP")
                keyword = ""
                continue
        if in_step and keyword in (skipped_outputs | procedure_keywords | {"STEP"}):
            continue
        deck.append(line)
    if step_count == 0:
        raise SolverBackendError(f"{path.name}: the input has no analysis step.")

    check_name = path.stem + "_check"
    (path.parent / f"{check_name}.inp").write_text("\n".join(deck) + "\n", encoding="utf-8")
    proc = run_process(
        [calculix_launch_path(executable), check_name], cwd=path.parent, timeout_s=timeout_s,
        extra_path_dirs=(str(Path(executable).resolve().parent),), cancel_callback=cancel_callback,
    )
    log = proc.stdout or ""
    warnings = _read_missed_tie_nodes(path.parent / f"{check_name}_WarnNodeMissTiedContact.nam", -1)
    passed = proc.returncode == 0 and not re.search(r"^\s*\*ERROR\b", log, re.MULTILINE | re.IGNORECASE)
    if warnings:
        log += f"\n{len(warnings):,} secondary nodes were left untied."
    return {"passed": passed and not warnings, "log": tail(log, 8000), "steps_checked": step_count}


def _step_convergence_metadata(
    work_dir: Path, job_name: str, warnings: list[str], *, failed_returncode: int = 0
) -> dict[str, Any]:
    """Read ``.sta`` and ``.cvg`` solver status and verify full step completion."""
    sta_rows = parse_calculix_sta(work_dir / f"{job_name}.sta")
    cvg_rows = parse_calculix_cvg(work_dir / f"{job_name}.cvg")
    converged_rows = [r for r in sta_rows if r.get("converged")]
    if converged_rows:
        step_time: float | None = converged_rows[-1]["step_time"]
    elif sta_rows:
        step_time = 0.0
    else:
        step_time = None
    converged = failed_returncode == 0
    if step_time is not None and step_time < 1.0 - 1e-4:
        converged = False
        warnings.append(
            f"CalculiX stopped at step time {step_time:.4g} of 1.0 "
            "(incomplete load increment). Inspect Solver Log and adjust step controls."
        )
    elif failed_returncode != 0:
        converged = False
        warnings.append(
            f"CalculiX exited with code {failed_returncode}; partial results from the "
            "last written increment were loaded for inspection."
        )
    return {
        "converged": converged,
        "failed_with_results": bool(failed_returncode != 0),
        "step_time_reached": step_time if step_time is not None else (0.0 if failed_returncode else 1.0),
        "step_summary": sta_rows,
        "convergence_history": cvg_rows,
    }


def run_calculix_static(
    mesh: Any,
    material: dict,
    constraints: list[dict],
    loads: list[dict],
    config: ExternalRunConfig,
    visualization_mode: str = "Von Mises Stress",
    analysis_type: str = "Linear",
    deformation_scale: Any = "Auto",
    step_controls: dict[str, Any] | None = None,
    beam_section: tuple[float, float, str] | None = None,
) -> dict:
    """Write and optionally run a CalculiX static analysis deck.

    ``analysis_type`` is one of ``'Linear'``, ``'Nonlinear (Geometric)'``,
    or ``'Nonlinear (Plastic)'``.  Plasticity is enabled only by the explicit
    nonlinear-plastic selection.
    """
    warnings: list[str] = []
    allowed_analysis = {"Linear", "Nonlinear (Geometric)", "Nonlinear (Plastic)"}
    if analysis_type not in allowed_analysis:
        raise SolverBackendError(
            f"Unsupported CalculiX analysis type: {analysis_type!r}."
        )
    from .calculix_deck import _uses_advanced_material
    if not _uses_advanced_material(material):
        validate_isotropic_material(
            material,
            require_yield=analysis_type == "Nonlinear (Plastic)" and material.get("plastic", True),
        )
    constraints = record_list(constraints, label="Constraints")
    loads = record_list(loads, label="Loads")
    effective_analysis_type = analysis_type
    section = None
    if beam_section is not None or hasattr(mesh, "shell_thickness"):
        from .calculix_sections import make_section_deck, section_result

        section = make_section_deck(
            mesh,
            material,
            constraints,
            loads,
            beam_section,
            analysis_type=analysis_type,
            step_controls=step_controls,
        )

    job_name = config.validated_job_name(default="pylcss_calculix")
    timeout_s = config.validated_timeout() if config.run_solver else config.timeout_s
    work_dir = make_work_dir("pylcss_calculix_", config.work_dir)
    inp_path = work_dir / f"{job_name}.inp"
    try:
        inp_path.write_text(
            with_initial_temperature(
                section.text if section is not None else _build_input_deck(
                    mesh,
                    material,
                    constraints,
                    loads,
                    warnings,
                    analysis_type=effective_analysis_type,
                    step_controls=step_controls,
                ),
                config.initial_temperature,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        raise SolverBackendError(
            f"Could not write CalculiX input deck {inp_path}: {exc}"
        ) from exc

    executable = resolve_calculix_executable(config.executable)

    status = "deck_written"
    solver_log = ""
    result_payload: dict = {}
    solver_elapsed_s: float | None = None
    solver_threads: int | None = None
    if config.run_solver:
        if executable is None:
            raise SolverBackendError(
                "CalculiX executable not found. Set it in Tools > Solver Programs, "
                "add ccx to PATH, define PYLCSS_CALCULIX_CCX, or run scripts/install_solvers.py."
            )
        else:
            exe_dir = str(Path(executable).resolve().parent)
            thread_env = calculix_thread_environment(warnings, node_count=model_node_count(mesh))
            solver_threads = int(thread_env["OMP_NUM_THREADS"])
            started = time.perf_counter()
            proc = run_process(
                [calculix_launch_path(executable), job_name],
                cwd=work_dir,
                timeout_s=timeout_s,
                extra_path_dirs=(exe_dir,),
                extra_env=thread_env,
                stdout_file=(work_dir / f"{job_name}.log") if config.progress_callback else None,
                cancel_callback=config.cancel_callback,
                on_cycle=config.progress_callback,
            )
            solver_elapsed_s = time.perf_counter() - started
            raw_stdout = proc.stdout or ""
            solver_log = tail(raw_stdout)
            frd_path = work_dir / f"{job_name}.frd"
            partial_recovery = (
                proc.returncode != 0
                and bool(config.allow_partial_results)
                and frd_path.is_file()
                and frd_path.stat().st_size > 0
            )
            if proc.returncode != 0 and not partial_recovery:
                aux = _collect_calculix_failure_context(
                    work_dir, job_name, proc.returncode, executable
                )
                raise SolverBackendError(
                    "CalculiX failed. Last solver output:\n"
                    + (solver_log or "(stdout was empty)\n")
                    + "\n"
                    + aux
                )
            _warn_on_static_pivots(raw_stdout, warnings)
            status = "failed_with_results" if partial_recovery else "completed"
            if not frd_path.is_file():
                raise SolverBackendError(
                    f"CalculiX run completed but {frd_path.name} was not produced. "
                    "Check the .dat / .sta logs in the work directory."
                )
            else:
                try:
                    if section is not None:
                        result_payload = section_result(
                            section, frd_path, material, visualization_mode, deformation_scale, warnings,
                        )
                    else:
                        result_payload = _ingest_frd_into_result(
                            mesh, frd_path, visualization_mode, warnings,
                            deformation_scale=deformation_scale,
                            analysis_type=effective_analysis_type, constraints=constraints, loads=loads,
                            material=material,
                        )
                    rho = float(material.get("rho", material.get("density", 0.0)))
                    if rho > 0.0 and "volume" in result_payload:
                        result_payload["mass"] = float(result_payload["volume"] * rho)
                    result_payload.update(
                        _step_convergence_metadata(
                            work_dir, job_name, warnings,
                            failed_returncode=proc.returncode if partial_recovery else 0,
                        )
                    )
                except Exception as exc:
                    if partial_recovery:
                        aux = _collect_calculix_failure_context(
                            work_dir, job_name, proc.returncode, executable
                        )
                        raise SolverBackendError(
                            "CalculiX failed and partial FRD could not be loaded:\n"
                            + (solver_log or "(stdout was empty)\n") + "\n" + aux
                        ) from exc
                    raise SolverBackendError(
                        f"CalculiX FRD ingest failed: {exc}"
                    ) from exc

    output = {
        "type": result_payload.get("type", "external_solver"),
        "backend": "CalculiX",
        "external_status": status,
        "mesh": mesh,
        "visualization_mode": visualization_mode,
        "input_file": str(inp_path),
        "work_dir": str(work_dir),
        "solver_executable": executable,
        "solver_log": solver_log,
        "analysis_type": effective_analysis_type,
        "solver_elapsed_s": solver_elapsed_s,
        "solver_threads": solver_threads,
        "warnings": warnings,
        "message": (
            "CalculiX deck generated. Enable external execution and configure ccx "
            "to run the solve from PyLCSS."
            if status == "deck_written"
            else (
                "CalculiX run complete; results imported."
                if result_payload
                else "CalculiX run finished but no FRD results could be loaded."
            )
        ),
    }
    output.update(result_payload)
    return output


def run_calculix_assembly(
    components: list[dict],
    constraints: list[dict],
    loads: list[dict],
    config: ExternalRunConfig,
    visualization_mode: str = "Von Mises Stress",
    analysis_type: str = "Linear",
    deformation_scale: Any = "Auto",
    connection_mode: str = "Automatic Bonded",
    connection_tolerance_mm: float = 0.25,
    contact_friction: float = 0.0,
    contact_stiffness: float = 0.0,
    contact_pairs: list[dict[str, Any]] | None = None,
    contact_options: ContactOptions | None = None,
    step_controls: dict[str, Any] | None = None,
) -> dict:
    """Write and optionally solve a bonded or contacting multi-component CalculiX model."""
    warnings: list[str] = []
    allowed_analysis = {"Linear", "Nonlinear (Geometric)", "Nonlinear (Plastic)"}
    if analysis_type not in allowed_analysis:
        raise SolverBackendError(
            f"Unsupported CalculiX analysis type: {analysis_type!r}."
        )
    components = record_list(components, label="Components")
    constraints = record_list(constraints, label="Constraints")
    loads = record_list(loads, label="Loads")
    prepared = prepare_calculix_assembly(
        components,
        constraints,
        loads,
        warnings,
        analysis_type=analysis_type,
        connection_mode=connection_mode,
        connection_tolerance_mm=connection_tolerance_mm,
        contact_friction=contact_friction,
        contact_stiffness=contact_stiffness,
        contact_pairs=contact_pairs,
        contact_options=contact_options,
        step_controls=step_controls,
        sample_clearance=not config.run_solver,
    )

    job_name = config.validated_job_name(default="pylcss_calculix")
    timeout_s = config.validated_timeout() if config.run_solver else config.timeout_s
    work_dir = make_work_dir("pylcss_calculix_", config.work_dir)
    inp_path = work_dir / f"{job_name}.inp"
    try:
        inp_path.write_text(with_initial_temperature(prepared.deck, config.initial_temperature), encoding="utf-8")
    except OSError as exc:
        raise SolverBackendError(
            f"Could not write CalculiX input deck {inp_path}: {exc}"
        ) from exc

    executable = resolve_calculix_executable(config.executable)
    status = "deck_written"
    solver_log = ""
    result_payload: dict[str, Any] = {}
    solver_elapsed_s: float | None = None
    solver_threads: int | None = None
    if config.run_solver:
        if executable is None:
            raise SolverBackendError(
                "CalculiX executable not found. Set it in Tools > Solver Programs, "
                "add ccx to PATH, define PYLCSS_CALCULIX_CCX, or run scripts/install_solvers.py."
            )
        exe_dir = str(Path(executable).resolve().parent)
        thread_env = calculix_thread_environment(warnings, node_count=model_node_count(prepared.mesh))
        missed_tie_path = work_dir / f"{job_name}_WarnNodeMissTiedContact.nam"
        previous_tie_mtime = missed_tie_path.stat().st_mtime_ns if missed_tie_path.exists() else -1
        solver_threads = int(thread_env["OMP_NUM_THREADS"])
        started = time.perf_counter()
        proc = run_process(
            [calculix_launch_path(executable), job_name],
            cwd=work_dir,
            timeout_s=timeout_s,
            extra_path_dirs=(exe_dir,),
            extra_env=thread_env,
            stdout_file=(work_dir / f"{job_name}.log") if config.progress_callback else None,
            cancel_callback=config.cancel_callback,
            on_cycle=config.progress_callback,
        )
        solver_elapsed_s = time.perf_counter() - started
        raw_stdout = proc.stdout or ""
        solver_log = tail(raw_stdout)
        frd_path = work_dir / f"{job_name}.frd"
        partial_recovery = (
            proc.returncode != 0
            and bool(config.allow_partial_results)
            and frd_path.is_file()
            and frd_path.stat().st_size > 0
        )
        if proc.returncode != 0 and not partial_recovery:
            context = _collect_calculix_failure_context(
                work_dir,
                job_name,
                proc.returncode,
                executable,
            )
            raise SolverBackendError(
                "CalculiX failed. Last solver output:\n"
                + (solver_log or "(stdout was empty)\n")
                + "\n"
                + context
            )
        _warn_on_static_pivots(raw_stdout, warnings)
        missed_nodes = _read_missed_tie_nodes(missed_tie_path, previous_tie_mtime)
        if missed_nodes:
            warnings.append(
                f"CalculiX left {len(missed_nodes):,} secondary nodes untied. "
                "Check the selected interfaces and mesh before using local stresses."
            )
        status = "failed_with_results" if partial_recovery else "completed"
        if not frd_path.is_file():
            raise SolverBackendError(
                f"CalculiX run completed but {frd_path.name} was not produced. "
                "Check the .dat / .sta logs in the work directory."
            )
        try:
            result_payload = _ingest_frd_into_result(
                prepared.mesh,
                frd_path,
                visualization_mode,
                warnings,
                deformation_scale=deformation_scale,
                analysis_type=analysis_type,
                constraints=[],
            )
            result_payload.update(
                assembly_result_summary(result_payload, prepared)
            )
            result_payload.update(
                _step_convergence_metadata(
                    work_dir, job_name, warnings,
                    failed_returncode=proc.returncode if partial_recovery else 0,
                )
            )
            result_payload["tie_diagnostics"] = {
                "missed_node_count": len(missed_nodes),
                "missed_solver_node_ids": missed_nodes,
            }
        except Exception as exc:
            raise SolverBackendError(
                f"CalculiX assembly FRD ingest failed: {exc}"
            ) from exc

    output = {
        "type": result_payload.get("type", "external_solver"),
        "backend": "CalculiX",
        "external_status": status,
        "mesh": prepared.mesh,
        "visualization_mode": visualization_mode,
        "input_file": str(inp_path),
        "work_dir": str(work_dir),
        "solver_executable": executable,
        "solver_log": solver_log,
        "analysis_type": analysis_type,
        "solver_elapsed_s": solver_elapsed_s,
        "solver_threads": solver_threads,
        "warnings": warnings,
        "components": result_payload.get(
            "components",
            [
                {
                    "name": part.name,
                    "material": str(part.material.get("name") or "Material"),
                    "nodes": part.node_count,
                    "elements": part.element_count,
                }
                for part in prepared.parts
            ],
        ),
        "connections": list(prepared.connections),
        "component_count": len(prepared.parts),
        "connection_count": len(prepared.connections),
        "assembly_model": prepared.assembly_model,
        "message": (
            "CalculiX assembly deck generated."
            if status == "deck_written"
            else "CalculiX assembly run complete; results imported."
        ),
    }
    output.update(result_payload)
    return output
