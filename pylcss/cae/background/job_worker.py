# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The program of a job process: ``python -m pylcss.cae.background.job_worker <process number of PyLCSS>``.

It reads the folder of each job from its standard input, one per line.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psutil

from .job_files import JobFolder

# How often a job looks whether PyLCSS still runs, in seconds
_LOOK = 3.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if sys.argv[1:] and sys.argv[1].isdigit():  # not from a PyLCSS that was open during an update
        threading.Thread(target=_end_with, args=(int(sys.argv[1]),), daemon=True).start()
    if "--prepare" in sys.argv[1:]:
        _load_solvers()
    for line in sys.stdin:
        run_job_of(JobFolder(json.loads(line)))
        gc.collect()


def _end_with(number: int) -> None:
    """End this process when PyLCSS ends. A job could go on for minutes, and nobody would read its result."""
    try:
        program = psutil.Process(number)
        while program.is_running():
            time.sleep(_LOOK)
    except psutil.Error:
        pass
    os._exit(1)


def run_job_of(folder: JobFolder) -> None:
    """Run one job and write its result or its error."""
    with _output_to(folder.log):
        try:
            function, arguments = folder.read_job()
            folder.write_result(function(*arguments, **_callbacks(function, folder)))
        except Exception as error:
            traceback.print_exc()
            folder.write_error(error)
    folder.mark_finished()


def _callbacks(function: Callable[..., Any], folder: JobFolder) -> dict[str, Any]:
    """The callbacks that the function takes."""
    def report(payload: dict[str, Any], _density: Any, step: int, total: int) -> None:
        folder.report(payload, step, total)

    offered = {"progress_callback": report, "stop_callback": folder.stop_asked}
    return {name: offered[name] for name in offered if name in inspect.signature(function).parameters}


@contextmanager
def _output_to(log: Path) -> Iterator[None]:
    """Write the output of this process, also that of the CAD and solver libraries, to a file."""
    def flush() -> None:
        sys.stdout.flush()
        sys.stderr.flush()

    flush()
    saved = os.dup(1), os.dup(2)
    try:
        with log.open("wb") as stream:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
        yield
    finally:
        flush()
        for number, one in enumerate(saved, 1):
            os.dup2(one, number)
            os.close(one)


def _load_solvers() -> None:
    from pylcss.cae.background import cad_jobs, export_jobs, optimization_jobs  # noqa: F401
    from pylcss.cae.design_studio.topology_optimization.integration import topology_settings  # noqa: F401
    from pylcss.cae.design_studio.topology_optimization.optimization import matrix_free

    matrix_free.prepare_kernels()


if __name__ == "__main__":
    main()
