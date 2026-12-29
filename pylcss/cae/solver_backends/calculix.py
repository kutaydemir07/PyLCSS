# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Start CalculiX, check an input file with it, and read what a run wrote."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.calculix_convergence import step_convergence
from pylcss.cae.solver_backends.calculix_dat_reader import read_dat
from pylcss.cae.solver_backends.calculix_increments import classify_increments, read_deck_steps
from pylcss.cae.solver_backends.calculix_locale_fix import calculix_launch_path
from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_environment
from pylcss.cae.solver_backends.execution import (
    make_work_dir,
    place_in_work_dir,
    resolve_executable,
    run_process,
    tail,
)
from pylcss.cae.solver_backends.frd_reader import read_frd

_NOT_FOUND = "CalculiX executable not found. Set it under Solver programs in the main menu."


def _warn_on_static_pivots(stdout: str, warnings: list[str]) -> None:
    """Report static pivoting of PaStiX in the last factorization."""
    pivots = int((re.findall(r"Number of static pivots\s+(\d+)", stdout) or [0])[-1])
    if pivots > 0:
        warnings.append(
            f"CalculiX had to replace {pivots} pivots close to zero. Check that every part is held "
            "and that the parts do not differ too much in stiffness."
        )


def _untied_nodes(log: str) -> list[int]:
    """The nodes that found no face to be tied to.

    The file ``_WarnNodeMissTiedContact.nam`` also names those that a support holds in some
    direction. They are tied in the others.
    """
    return sorted({int(node) for node in re.findall(r"no tied MPC\s+generated for node\s+(\d+)", log)})


def _failure_message(work_dir: Path, job_name: str, returncode: int, executable: str, log: str) -> str:
    """Why a run failed: what CalculiX says about the error, or else its logs and what the exit code means."""
    found = _error_lines(log)
    if found:
        return f"CalculiX stopped with an error:\n{found}\nSolver files: {work_dir}"
    if returncode == -9:  # SIGKILL, which Linux sends when the memory is full
        return "The system stopped CalculiX because the memory was full. Use larger elements or close other programs."
    parts = [f"CalculiX stopped without a message. Exit code: {returncode} (0x{returncode & 0xFFFFFFFF:08X})."]
    if returncode in (-1073741515, 3221225781):  # STATUS_DLL_NOT_FOUND
        parts.append(
            f"{executable} needs a runtime DLL that Windows does not find. Use ccx_static.exe, or run "
            "python scripts/install_solvers.py --only ccx.")
    elif returncode in (-1073741819, 3221225477):  # STATUS_ACCESS_VIOLATION
        if str(executable).lower().endswith(".exe") and calculix_launch_path(executable) == str(executable):
            parts.append(
                "This CalculiX runs without the PyLCSS fix of its Fortran runtime, which stops about one run in "
                "ten at random. When the model solves on a second try, that is the cause.")
        parts.append(
            "On a large mesh the equation solver may have used up the memory. Use larger elements, close other "
            "programs, or enlarge the Windows paging file.")
    logs = [("output", log), *((path.name, path.read_text(encoding="utf-8", errors="replace")) for path in (
        work_dir / f"{job_name}{suffix}" for suffix in (".sta", ".cvg")) if path.is_file())]
    parts.extend(f"--- {name} ---\n{tail(text.strip(), 2000)}" for name, text in logs if text.strip())
    parts.append(f"Solver files: {work_dir}")
    return "\n".join(parts)


def _error_lines(log: str) -> str:
    """The error messages in the output of CalculiX."""
    lines = log.splitlines()
    found: list[str] = []
    for start, line in enumerate(lines):
        if not line.lstrip().upper().startswith("*ERROR"):
            continue
        block = [line.rstrip()]
        for following in lines[start + 1:start + 8]:
            if not following.strip() or following.lstrip().startswith("*"):
                break
            block.append(following.rstrip())
        if "\n".join(block) not in found:
            found.append("\n".join(block))
    return "\n".join(found[:5])


def resolve_calculix_executable(override: str | None = None) -> str | None:
    """Return the path of the CalculiX program, without starting it."""
    return resolve_executable(
        override,
        env_vars=("PYLCSS_CALCULIX_CCX", "CALCULIX_CCX"),
        # The static build comes first, because the dynamic ones may need the DLLs of Intel MKL.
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
    """Let CalculiX check the geometry and equations of every step without solving."""
    executable = resolve_calculix_executable(executable)
    if executable is None:
        raise SolverBackendError(_NOT_FOUND)
    source = path.read_text(encoding="utf-8").splitlines()
    deck = []
    keyword = ""
    in_step = False
    step_count = 0
    skipped_outputs = {
        "EL FILE", "NODE FILE", "CONTACT FILE",
        "EL PRINT", "NODE PRINT", "CONTACT PRINT", "SECTION PRINT",
        "NODE OUTPUT", "ELEMENT OUTPUT", "CONTACT OUTPUT",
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
    untied = _untied_nodes(log)
    passed = proc.returncode == 0 and not re.search(r"^\s*\*ERROR\b", log, re.MULTILINE | re.IGNORECASE)
    if untied:
        log += f"\n{len(untied):,} secondary nodes were left untied."
    return {"passed": passed and not untied, "log": tail(log, 8000), "steps_checked": step_count}


def run_calculix(
    deck: str,
    config: ExternalRunConfig,
    *,
    mesh: Any,
    node_count: int,
    expanded: bool = False,
    serial_equation_solver: bool = False,
    work_files: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Write the input file, solve it and read the results.

    *expanded* also reads the solids that CalculiX makes of shells and beams. *work_files* are the
    files that the input file names, by their name in the run folder.
    With ``config.run_solver`` off the input file is all there is.
    """
    warnings: list[str] = []
    job_name = config.validated_job_name(default="pylcss_calculix")
    work_dir = make_work_dir("pylcss_calculix_", config.work_dir)
    input_file = work_dir / f"{job_name}.inp"
    try:
        input_file.write_text(deck, encoding="utf-8")
    except OSError as exc:
        raise SolverBackendError(f"Could not write the CalculiX input file {input_file}: {exc}") from exc
    for name, source in (work_files or {}).items():
        place_in_work_dir(source, work_dir, name)
    executable = resolve_calculix_executable(config.executable)
    result: dict[str, Any] = {
        "type": "fea",
        "backend": "CalculiX",
        "external_status": "deck_written",
        "input_file": str(input_file),
        "work_dir": str(work_dir),
        "solver_executable": executable,
        "mesh": mesh,
        "warnings": warnings,
    }
    if not config.run_solver:
        return result
    if executable is None:
        raise SolverBackendError(_NOT_FOUND)

    environment = calculix_thread_environment(
        warnings, serial_equation_solver=serial_equation_solver, node_count=node_count,
        contact="\n*CONTACT PAIR" in deck)
    started = time.perf_counter()
    process = run_process(
        [calculix_launch_path(executable), job_name],
        cwd=work_dir,
        timeout_s=config.validated_timeout(),
        extra_path_dirs=(str(Path(executable).resolve().parent),),
        extra_env=environment,
        cancel_callback=config.cancel_callback,
    )
    elapsed = time.perf_counter() - started
    frd_path = work_dir / f"{job_name}.frd"
    written = frd_path.is_file() and frd_path.stat().st_size > 0
    failed = process.returncode != 0
    if not written or (failed and not config.allow_partial_results):
        raise SolverBackendError(
            _failure_message(work_dir, job_name, process.returncode, executable, process.stdout or ""))
    _warn_on_static_pivots(process.stdout or "", warnings)
    untied = _untied_nodes(process.stdout or "")
    if untied:
        warnings.append(
            f"CalculiX left {len(untied):,} secondary nodes untied: they lie too far from the other part. "
            "Check the connection tolerance.")

    fields = read_frd(frd_path, read_section_elements=expanded)
    increments = fields["increments"]
    deck_steps = read_deck_steps(deck)
    classify_increments(increments, deck_steps)
    result.update(
        external_status="failed_with_results" if failed else "completed",
        solver_log=tail(process.stdout or ""),
        solver_elapsed_s=elapsed,
        solver_threads=int(environment["OMP_NUM_THREADS"]),
        frd_file=str(frd_path),
        nodes=fields["nodes"],
        node_ids=fields["node_ids"],
        increments=increments,
        deck_steps=[step._asdict() for step in deck_steps],
        cell_blocks=fields["cell_blocks"],
        cell_materials=fields["cell_materials"],
        **read_dat(work_dir / f"{job_name}.dat"),
        **step_convergence(work_dir, job_name, warnings, failed_returncode=process.returncode),
    )
    if untied:
        result["tie_diagnostics"] = {"missed_node_count": len(untied), "missed_solver_node_ids": untied}
    return result
