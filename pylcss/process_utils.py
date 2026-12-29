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
    """Return subprocess options that keep console windows hidden. On Windows, console programs such
    as CalculiX, OpenCourant and FreeCADCmd would otherwise open a window for a
    moment. ``CREATE_NO_WINDOW`` prevents that; the hidden ``STARTUPINFO`` is for programs that read
    the show-window setting themselves.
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
