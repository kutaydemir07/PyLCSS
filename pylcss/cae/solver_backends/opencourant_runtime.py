# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Find and run the programs of OpenCourant."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.execution import (
    _RUNS_ROOT,
    resolve_executable,
    run_in_progress,
    run_process,
    tail,
)
from pylcss.process_utils import windows_io_path


logger = logging.getLogger(__name__)

_STARTER_NAMES = (
    "starter_win64.exe",
    "starter_win64",
    "starter_linux64_gf",
    "starter_linux64_gf_sp",
    "starter_linux64_gf_dp",
)
_ENGINE_NAMES = (
    "engine_win64.exe",
    "engine_win64",
    "engine_linux64_gf",
    "engine_linux64_gf_sp",
    "engine_linux64_gf_dp",
)
_CYCLE_TIME = re.compile(r"\bT=\s*([+\-\d.eEdD]+)")


@contextmanager
def native_run_directory(output_dir: Path, job_name: str):
    """On Windows, run in a folder with a short path and move the files to the run folder afterwards."""
    # Leave room for the endings that the solver adds to its file names.
    if os.name != "nt" or len(str(output_dir)) + len(job_name) + 32 <= 235:
        yield output_dir
        return

    for candidate in (_RUNS_ROOT, Path(tempfile.gettempdir())):
        try:
            root = candidate.resolve()
            if len(str(root)) + len(job_name) + 52 > 235:
                continue
            root.mkdir(parents=True, exist_ok=True)
            scratch = Path(tempfile.mkdtemp(prefix="courant-", dir=root)).resolve()
        except OSError:
            continue
        break
    else:
        raise SolverBackendError(
            f"OpenCourant needs a shorter Windows path. No temporary folder was available for {output_dir}."
        )

    try:
        shutil.copytree(windows_io_path(output_dir), scratch, dirs_exist_ok=True)
        with run_in_progress(windows_io_path(output_dir)):
            yield scratch
    finally:
        try:
            shutil.copytree(scratch, windows_io_path(output_dir), dirs_exist_ok=True)
        except OSError as exc:
            raise SolverBackendError(
                f"Could not copy the OpenCourant files to {output_dir}. The files are in {scratch}: {exc}"
            ) from exc
        if scratch.parent == root:
            shutil.rmtree(scratch, ignore_errors=True)


# Warnings that say nothing about the study, by their number:
#   506        The Starter sets the stiffness of a spot weld to that of its force curve.
#   343, 1167  Nodes are closer than the thickness of the sheets, as at flanges that touch. The contact
#              takes the given distance as the start, and PyLCSS itself warns about parts that overlap.
_EXPECTED_WARNINGS = frozenset({343, 506, 1167})
_WARNING = re.compile(r"^WARNING ID :\s*(\d+)\s*\n\**\s*(?:WARNING:\s*)?(\S.*)$", re.MULTILINE)
_ERROR_COUNT = re.compile(r"^\s*(\d+)\s+ERROR\(S\)\s*$", re.MULTILINE)
# Warning 312 names every pair of conditions that acts on the same node.
_KINEMATIC_WARNING = 312
_KINEMATIC_PAIR = re.compile(r"KINEMATIC CONDITIONS BETWEEN:\s*\n\s*(\S.*?)\s*\n\s*(\S.*?)\s*\n")
_SUPPORT_AND_WALL = {"BOUNDARY CONDITION", "RIGID WALL"}


def _listing_messages(listing: Path) -> dict[str, Any]:
    text = windows_io_path(listing).read_text(encoding="utf-8", errors="replace")
    warnings = {int(number): title.strip() for number, title in _WARNING.findall(text) if int(number) not in _EXPECTED_WARNINGS}
    if all({first, second} == _SUPPORT_AND_WALL for first, second in _KINEMATIC_PAIR.findall(text)):
        # A symmetry plane and the wall hold different directions of a node.
        warnings.pop(_KINEMATIC_WARNING, None)
    errors = _ERROR_COUNT.findall(text)
    return {
        "errors": int(errors[-1]) if errors else 0,
        "warnings": list(warnings.values()),
        "finished": "NORMAL TERMINATION" in text or "TERMINATION WITH WARNING" in text,
    }


def read_solver_messages(work_dir: Path, job_name: str) -> dict[str, dict[str, Any]]:
    """Errors, unexpected warnings and the end of the Starter and of the Engine, from their listings."""
    return {name: _listing_messages(work_dir / f"{job_name}_{number}.out")
            for name, number in (("starter", "0000"), ("engine", "0001"))}


def resolve_opencourant_executables(
    starter_override: str | None,
    engine_override: str | None,
) -> tuple[str | None, str | None]:
    """Find the Starter and Engine programs."""
    starter = resolve_executable(
        starter_override,
        env_vars=(
            "PYLCSS_OPENCOURANT_STARTER",
            "OPENCOURANT_STARTER",
        ),
        candidates=_STARTER_NAMES,
    )
    engine = resolve_executable(
        engine_override,
        env_vars=(
            "PYLCSS_OPENCOURANT_ENGINE",
            "OPENCOURANT_ENGINE",
        ),
        candidates=_ENGINE_NAMES,
    )
    return starter, engine


def _runtime_environment(binary_path: str) -> tuple[list[str], dict[str, str]]:
    """Return the environment variables that an OpenCourant installation needs."""
    binary = Path(binary_path).resolve()
    extra_paths = [str(binary.parent)]
    root = next(
        (
            parent
            for parent in (binary.parent, *binary.parent.parents)
            if (parent / "extlib").is_dir()
        ),
        None,
    )
    if root is None:
        return extra_paths, {}

    platform = "win64" if binary.suffix.lower() == ".exe" else "linux64"
    for candidate in (
        root / "extlib" / "intelOneAPI_runtime" / platform,
        root / "extlib" / "hm_reader" / platform,
        root / "extlib" / "h3d" / "lib" / platform,
    ):
        if candidate.is_dir():
            extra_paths.append(str(candidate))

    environment: dict[str, str] = {}
    environment["OPENCOURANT_PATH"] = str(root)
    if platform == "linux64":
        # Linux looks for shared libraries here, not on PATH.
        inherited = os.environ.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*extra_paths[1:], *([inherited] if inherited else [])]
        )
    if "KMP_STACKSIZE" not in os.environ:
        environment["KMP_STACKSIZE"] = "400m"

    config_dir = root / "hm_cfg_files"
    if config_dir.is_dir():
        environment["RAD_CFG_PATH"] = str(config_dir)
    h3d_dir = root / "extlib" / "h3d" / "lib" / platform
    if h3d_dir.is_dir():
        environment["RAD_H3D_PATH"] = str(h3d_dir)
    return extra_paths, environment


def _failure_context(
    work_dir: Path,
    job_name: str,
    returncode: int,
    executable: str,
    stage: str,
) -> str:
    parts = [
        f"Stage: {stage}",
        f"Exit code: {returncode} (0x{(returncode & 0xFFFFFFFF):08X})",
        f"Executable: {executable}",
    ]
    if returncode in (-1073741515, 3221225781):
        parts.append(
            "Windows STATUS_DLL_NOT_FOUND (0xC0000135). A runtime DLL is "
            "missing; verify the OpenCourant installation or rerun "
            "scripts/install_solvers.py --only opencourant --force."
        )

    for name in (
        f"{job_name}_0000.out",
        f"{job_name}_0001.out",
        f"{job_name}_0000.txt",
        f"{job_name}_0001.txt",
        f"{job_name}.out",
        f"{job_name}.log",
    ):
        path = work_dir / name
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if content:
            parts.append(
                f"--- {path.name} (last 2500 chars) ---\n{tail(content, 2500)}"
            )
    return "\n".join(parts)


def _run_stage(
    *,
    executable: str,
    arguments: list[str],
    input_path: Path,
    work_dir: Path,
    timeout_s: float,
    cancel_callback: Callable[[], bool] | None,
    job_name: str,
    stage: str,
    thread_count: int | None = None,
    on_cycle: Callable[[str], None] | None = None,
) -> str:
    extra_paths, extra_environment = _runtime_environment(executable)
    if thread_count is not None:
        # Keep the OpenMP/BLAS runtimes aligned with the requested SMP width.
        # OMP_NUM_THREADS of the computer must not raise it.
        extra_environment.update(
            {
                "OMP_NUM_THREADS": str(thread_count),
                "MKL_NUM_THREADS": str(thread_count),
                "OPENBLAS_NUM_THREADS": str(thread_count),
            }
        )
    started_at = time.monotonic()
    logger.info("OpenCourant %s: launching %s", stage, input_path.name)
    process = run_process(
        [executable, "-i", input_path.name, *arguments],
        cwd=work_dir,
        timeout_s=timeout_s,
        extra_path_dirs=extra_paths,
        extra_env=extra_environment,
        stdout_file=work_dir / f"_pylcss_{stage.lower()}.log",
        cancel_callback=cancel_callback,
        on_cycle=on_cycle,
    )
    logger.info(
        "OpenCourant %s: completed in %.1fs (exit=%d)",
        stage,
        time.monotonic() - started_at,
        process.returncode,
    )
    output = tail(process.stdout or "")
    if process.returncode == 0:
        return output

    context = _failure_context(
        work_dir,
        job_name,
        process.returncode,
        executable,
        stage,
    )
    raise SolverBackendError(
        f"OpenCourant {stage} failed. Last solver output:\n"
        + (output or "(stdout was empty)\n")
        + "\n"
        + context
    )


def run_starter(
    executable: str,
    deck_path: Path,
    *,
    work_dir: Path,
    timeout_s: float,
    cancel_callback: Callable[[], bool] | None,
    job_name: str,
) -> str:
    """Run Starter in the single SPMD domain required by the bundled Engine."""
    return _run_stage(
        executable=executable,
        arguments=["-nspmd", "1"],
        input_path=deck_path,
        work_dir=work_dir,
        timeout_s=timeout_s,
        cancel_callback=cancel_callback,
        job_name=job_name,
        stage="Starter",
        thread_count=1,
    )


# Minimum elements per SMP thread.  Explicit dynamics synchronizes every
# thread on every cycle, so a thread that owns too few elements spends more
# time at the barrier than integrating.  Measured on the 3394-shell crashbox
# (0.5 ms, identical deck and I/O, 22 logical CPUs), wall time was:
#
#     1 thread 4.3 s | 2 threads 2.9 s | 4 threads 2.5 s
#     8 threads 3.7 s | 16 threads 7.6 s | 22 threads 24.7 s
#
# The 26,520-shell example also ran its first 2 ms in 11.7 s with four
# threads versus 15.9 s with 22. So the number follows the elements of small models and is at most
# four unless the user sets another one.
_MIN_ELEMENTS_PER_SMP_THREAD = 800
_DEFAULT_MAX_SMP_THREADS = 4


def _engine_thread_count(element_count: int) -> int:
    """Choose an SMP width that keeps enough work on each thread.

    At most four, or the number in the environment variable ``PYLCSS_OPENCOURANT_THREADS``.
    """
    logical_cpus = max(1, os.cpu_count() or 1)
    override = str(os.environ.get("PYLCSS_OPENCOURANT_THREADS") or "").strip()
    if override:
        try:
            requested = int(override)
        except ValueError:
            logger.warning(
                "Ignoring non-integer PYLCSS_OPENCOURANT_THREADS=%r.", override
            )
        else:
            if requested >= 1:
                return min(requested, logical_cpus)
            logger.warning(
                "Ignoring PYLCSS_OPENCOURANT_THREADS=%d; must be >= 1.", requested
            )
    default_limit = min(logical_cpus, _DEFAULT_MAX_SMP_THREADS)
    affordable = element_count // _MIN_ELEMENTS_PER_SMP_THREAD
    return max(1, min(default_limit, affordable))


def run_engine(
    executable: str,
    engine_deck_path: Path,
    *,
    work_dir: Path,
    timeout_s: float,
    cancel_callback: Callable[[], bool] | None,
    job_name: str,
    element_count: int,
    on_time: Callable[[float], None] | None = None,
) -> str:
    """Run Engine with an SMP width matched to the model size."""
    thread_count = _engine_thread_count(element_count)
    logger.info(
        "OpenCourant Engine: using %d SMP thread(s) for %d element(s) "
        "on %d logical CPU(s)",
        thread_count,
        element_count,
        max(1, os.cpu_count() or 1),
    )

    def report_cycle(line: str) -> None:
        match = _CYCLE_TIME.search(line)
        if match and on_time is not None:
            on_time(float(match[1].upper().replace("D", "E")))

    return _run_stage(
        executable=executable,
        arguments=["-nthread", str(thread_count)],
        input_path=engine_deck_path,
        work_dir=work_dir,
        timeout_s=timeout_s,
        cancel_callback=cancel_callback,
        job_name=job_name,
        stage="Engine",
        thread_count=thread_count,
        on_cycle=report_cycle if on_time is not None else None,
    )
