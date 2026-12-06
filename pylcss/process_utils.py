# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Cross-platform options for child processes: headless launch and worker pools."""

from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def headless_subprocess_kwargs(
    *,
    new_process_group: bool = False,
) -> dict[str, Any]:
    """Return subprocess options that prevent console-window flashes.

    PyLCSS is a windowed application, but Windows console executables such as
    CalculiX, OpenCourant, ``anim_to_vtk``, and FreeCADCmd otherwise create a
    short-lived black or white console window.  ``CREATE_NO_WINDOW`` is the
    primary control; the hidden ``STARTUPINFO`` is included for executables
    that inspect the show-window setting themselves.
    """
    if os.name != "nt":
        return {}

    creationflags = subprocess.CREATE_NO_WINDOW
    if new_process_group:
        creationflags |= subprocess.CREATE_NEW_PROCESS_GROUP

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": creationflags,
        "startupinfo": startupinfo,
    }


def windows_io_path(path: Path) -> Path:
    """Use the extended Windows path for filesystem I/O, including UNC paths."""
    if os.name != "nt":
        return path
    value = os.path.abspath(path)
    if value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


# Worker processes a background job may start, set by the job's launcher.
WORKER_PROCESS_BUDGET = "PYLCSS_WORKER_PROCESSES"
_worker_budget = 1


def claim_worker_budget() -> None:
    """Take this job's worker budget from its environment.

    The variable is removed, so no child process, worker or external tool
    inherits it: only the job process itself starts workers.
    """
    global _worker_budget
    try:
        _worker_budget = max(1, int(os.environ.pop(WORKER_PROCESS_BUDGET, "") or 1))
    except ValueError:
        _worker_budget = 1


def worker_process_count(tasks: int) -> int:
    """Worker processes for ``tasks`` independent CPU-bound tasks.

    Only a background job that claimed a core budget starts workers; anywhere
    else, including the interface process, the work stays serial.
    """
    return max(1, min(int(tasks), _worker_budget))


@contextmanager
def worker_process_pool(workers: int, initializer=None, initargs=()):
    """A spawned process pool for a ``with`` block.

    Spawning never copies the caller's threads or Qt state. Leaving the block
    early, on an error or a stop, cancels the tasks that have not started.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=initializer, initargs=initargs)
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
