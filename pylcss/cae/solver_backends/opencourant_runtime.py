# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""OpenCourant-specific executable discovery and process supervision."""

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

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.execution import _RUNS_ROOT, resolve_executable, run_process, tail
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
    """Keep Windows solver intermediates short and publish them to the run folder."""
    # Reserve room for restart suffixes and temporary PID/hostname-based names.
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
        yield scratch
    finally:
        try:
            shutil.copytree(scratch, windows_io_path(output_dir), dirs_exist_ok=True)
        except OSError as exc:
            raise SolverBackendError(
                f"Could not copy OpenCourant artifacts to {output_dir}. The files are in {scratch}: {exc}"
            ) from exc
        if scratch.parent == root:
            shutil.rmtree(scratch, ignore_errors=True)


def read_courant_diagnostics(
    work_dir: Path,
    job_name: str,
) -> dict[str, object]:
    """Read Starter/Engine termination and summary counts from OUT files."""

    def stage(path: Path) -> dict[str, object]:
        io_path = windows_io_path(path)
        if not io_path.is_file():
            return {
                "path": str(path),
                "available": False,
                "normal_termination": False,
                "error_count": None,
                "warning_count": None,
            }
        text = io_path.read_text(encoding="utf-8", errors="replace")
        errors = re.findall(r"(?mi)^\s*(\d+)\s+ERROR\(S\)\s*$", text)
        warnings = re.findall(r"(?mi)^\s*(\d+)\s+WARNING\(S\)\s*$", text)
        # A Starter with warnings ends "TERMINATION WITH WARNING": a normal end
        # whose warnings the summary counts.
        upper = text.upper()
        normal_termination = "NORMAL TERMINATION" in upper or "TERMINATION WITH WARNING" in upper
        return {
            "path": str(path.resolve()),
            "available": True,
            "normal_termination": normal_termination,
            "error_count": (
                int(errors[-1]) if errors else 0 if normal_termination else None
            ),
            "warning_count": (
                int(warnings[-1]) if warnings else 0 if normal_termination else None
            ),
        }

    return {
        "starter": stage(work_dir / f"{job_name}_0000.out"),
        "engine": stage(work_dir / f"{job_name}_0001.out"),
    }


def resolve_opencourant_executables(
    starter_override: str | None,
    engine_override: str | None,
) -> tuple[str | None, str | None]:
    """Resolve the Starter and Engine binaries using the shared policy."""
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


def stage_file(source: Path, work_dir: Path) -> Path:
    """Copy a deck into the run directory without overwriting itself."""
    destination = work_dir / source.name
    try:
        already_staged = destination.resolve() == source.resolve()
    except OSError:
        already_staged = False
    if already_staged:
        return destination
    try:
        shutil.copy2(windows_io_path(source), windows_io_path(destination))
    except OSError as exc:
        raise SolverBackendError(
            f"Could not stage OpenCourant deck {source} in {work_dir}: {exc}"
        ) from exc
    return destination


def _runtime_environment(binary_path: str) -> tuple[list[str], dict[str, str]]:
    """Return paths required by an official OpenCourant installation."""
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
    failure_subject: str,
    thread_count: int | None = None,
    on_cycle: Callable[[str], None] | None = None,
) -> str:
    extra_paths, extra_environment = _runtime_environment(executable)
    if thread_count is not None:
        # Keep the OpenMP/BLAS runtimes aligned with the requested SMP width.
        # A machine-wide OMP_NUM_THREADS must not expand this solver's pool.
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
        f"OpenCourant {stage} failed{failure_subject}. Last solver output:\n"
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
    user_supplied: bool,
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
        failure_subject=" on the user-supplied deck" if user_supplied else "",
        thread_count=1,
    )


# Minimum elements per SMP thread.  Explicit dynamics synchronises every
# thread on every cycle, so a thread that owns too few elements spends more
# time at the barrier than integrating.  Measured on the 3394-shell crashbox
# (0.5 ms, identical deck and I/O, 22 logical CPUs), wall time was:
#
#     1 thread 4.3 s | 2 threads 2.9 s | 4 threads 2.5 s
#     8 threads 3.7 s | 16 threads 7.6 s | 22 threads 24.7 s
#
# The 26,520-shell example also ran its first 2 ms in 11.7 s with four
# threads versus 15.9 s with 22. Keep the element-based rule for tiny models,
# with a conservative ceiling until an operator explicitly tunes their model.
_MIN_ELEMENTS_PER_SMP_THREAD = 800
_DEFAULT_MAX_SMP_THREADS = 4


def _engine_thread_count(element_count: int | None) -> int:
    """Choose an SMP width that keeps enough work on each thread.

    Default to at most four threads, including for user-supplied decks with
    unknown model size. ``PYLCSS_OPENCOURANT_THREADS`` overrides this limit
    for operators who have profiled their own models.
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
    if element_count is None or element_count <= 0:
        return default_limit
    affordable = int(element_count) // _MIN_ELEMENTS_PER_SMP_THREAD
    return max(1, min(default_limit, affordable))


def run_engine(
    executable: str,
    engine_deck_path: Path,
    *,
    work_dir: Path,
    timeout_s: float,
    cancel_callback: Callable[[], bool] | None,
    job_name: str,
    user_supplied: bool,
    element_count: int | None = None,
    on_time: Callable[[float], None] | None = None,
) -> str:
    """Run Engine with an SMP width matched to the model size."""
    thread_count = _engine_thread_count(element_count)
    logger.info(
        "OpenCourant Engine: using %d SMP thread(s) for %s element(s) "
        "on %d logical CPU(s)",
        thread_count,
        element_count if element_count else "an unknown number of",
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
        failure_subject=" on the user-supplied deck" if user_supplied else "",
        thread_count=thread_count,
        on_cycle=report_cycle if on_time is not None else None,
    )
