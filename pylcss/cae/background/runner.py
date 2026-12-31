# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Run a function in a separate process and wait for its result."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .failed_jobs import keep_failed_job
from .job_files import JobFolder, temporary_folder
from .job_process import JobCancelled, JobProcess, OwnProcess, job_process

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any], Any, int, int], None]
Question = Callable[[], bool]


def run_job(
    function: Callable[..., Any], *arguments: Any, progress_callback: ProgressCallback | None = None,
    cancel_callback: Question | None = None, stop_callback: Question | None = None,
    own_process: bool | OwnProcess = False, keep_files: bool = False,
) -> Any:
    """Return ``function(*arguments)``, called in a separate process.

    *cancel_callback* ends the job without a result. *stop_callback* asks an optimization to finish
    early with the design that it has. The jobs share one process and wait for each other; with
    *own_process* a job starts at once in a new one, or in the given one. *keep_files* keeps the inputs of a
    job that fails.
    """
    cancelled = cancel_callback or (lambda: False)
    with temporary_folder("pylcss_job_") as path:
        folder = JobFolder(path)
        folder.write_job(function, arguments)
        with own_process.use() if isinstance(own_process, OwnProcess) else job_process(own_process, cancelled) as process:
            process.start_job(folder)
            while not folder.finished and process.exit_code is None:
                if cancelled():
                    raise JobCancelled("Cancelled")
                if stop_callback is not None and stop_callback():
                    folder.ask_to_stop()
                _pass_on(folder, progress_callback)
                process.wait(0.1)
            _pass_on(folder, progress_callback)
            if not folder.finished or folder.read_error() is not None:
                error = _reason(folder, process)
                kept = keep_failed_job(folder, function, arguments, error) if keep_files else None
                raise RuntimeError(error if kept is None else f"{error}\nDiagnostics saved to: {kept}")
        return folder.read_result()


def _pass_on(folder: JobFolder, progress_callback: ProgressCallback | None) -> None:
    if progress_callback is not None:
        for payload, step, total in folder.updates():
            progress_callback(payload, None, step, total)


def _reason(folder: JobFolder, process: JobProcess) -> str:
    output = folder.log.read_text(encoding="utf-8", errors="replace") if folder.log.is_file() else process.output()
    logger.error("The output of the failed job:\n%s", output)
    error = folder.read_error()
    if error is None:
        last = next((line.strip() for line in reversed(output.splitlines()) if line.strip()), "")
        error = f"The calculation process ended with exit code {process.exit_code}. {last}".strip()
    return error
