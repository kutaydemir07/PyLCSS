# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Python processes that the jobs run in."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil

from pylcss.process_utils import headless_subprocess_kwargs

from .job_files import JobFolder

_PROGRAM_FOLDER = Path(__file__).resolve().parents[3]
_THREAD_SETTINGS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS", "VTK_SMP_MAX_THREADS",
)
_MOST_THREADS = 8
# The shared process is replaced after this many jobs, or when it keeps this much memory.
_MOST_JOBS = 8
_MOST_MEMORY_BYTES = 3 * 1024**3


class JobCancelled(RuntimeError):
    """The job was stopped before it had a result."""


class JobProcess:
    """A process that runs jobs one after the other. With *prepared* it loads the solvers at its start.

    *threads* is for processes that work at the same time; without it, one process uses most of the cores.
    """

    def __init__(self, *, prepared: bool = False, threads: int | None = None) -> None:
        self.jobs = 0
        self._log = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            [sys.executable, "-m", "pylcss.cae.background.job_worker", str(os.getpid()),
             *(["--prepare"] if prepared else [])],
            stdin=subprocess.PIPE, stdout=self._log, stderr=self._log, text=True, encoding="utf-8",
            cwd=_PROGRAM_FOLDER, **_process_options(threads))

    def start_job(self, folder: JobFolder) -> None:
        self.jobs += 1
        try:
            self._process.stdin.write(json.dumps(str(folder.path)) + "\n")
            self._process.stdin.flush()
        except OSError:
            pass  # the process has ended, which exit_code tells

    @property
    def exit_code(self) -> int | None:
        """None while the process runs."""
        return self._process.poll()

    def wait(self, seconds: float) -> None:
        try:
            self._process.wait(seconds)
        except subprocess.TimeoutExpired:
            pass

    def output(self) -> str:
        """What the process wrote outside its jobs, such as an error during its start."""
        self._log.seek(0)
        return self._log.read().decode("utf-8", errors="replace")

    def is_worn(self) -> bool:
        """Whether a new process is better for the next job."""
        if self.exit_code is not None or self.jobs >= _MOST_JOBS:
            return True
        try:
            process = psutil.Process(self._process.pid)
            # The python.exe of a virtual environment on Windows starts another one, which does the work.
            memory = sum(one.memory_info().rss for one in (process, *process.children(recursive=True)))
        except psutil.Error:
            return True
        return memory > _MOST_MEMORY_BYTES

    def close(self) -> None:
        if self._process.poll() is None:
            if os.name == "nt":
                # Without /T the process that a virtual environment started would stay.
                subprocess.run(["taskkill", "/PID", str(self._process.pid), "/T", "/F"],
                               capture_output=True, **headless_subprocess_kwargs())
            self._process.kill()
            self._process.wait()
        try:
            self._process.stdin.close()
        except OSError:
            pass  # a job that the process no longer read
        self._log.close()


def _process_options(threads: int | None = None) -> dict:
    """The process leaves a processor core to the window, and Windows prefers the window."""
    options = headless_subprocess_kwargs()
    # A parallel loop is as slow as its last thread, which waits when another program has its core.
    limit = max(1, min(threads or _MOST_THREADS, _MOST_THREADS, (os.cpu_count() or 1) - 1))
    environment = os.environ.copy()
    for name in _THREAD_SETTINGS:
        try:
            wanted = int(environment.get(name, limit))
        except ValueError:
            wanted = limit
        environment[name] = str(max(1, min(limit, wanted)))
    options["env"] = environment
    if os.name == "nt":
        options["creationflags"] |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
    return options


class OwnProcess:
    """Keeps one process for the jobs of one thread, so that not every job has to load the solvers again."""

    def __init__(self, threads: int) -> None:
        self._threads = threads
        self._process: JobProcess | None = None

    @contextmanager
    def use(self) -> Iterator[JobProcess]:
        """The process for one job. After an error or a stop, the next job gets a new one."""
        if self._process is None or self._process.is_worn():
            self.close()
            self._process = JobProcess(prepared=True, threads=self._threads)
        try:
            yield self._process
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            process.close()


# -- the process that most jobs share ----------------------------------------------------
_lock = threading.Lock()
_shared: JobProcess | None = None


def _shared_process() -> JobProcess:
    global _shared
    if _shared is None or _shared.exit_code is not None:
        _close_shared_process()
        _shared = JobProcess(prepared=True)
    return _shared


def _close_shared_process() -> None:
    global _shared
    # The thread of a job and the end of the program may both close it.
    process, _shared = _shared, None
    if process is not None:
        process.close()


atexit.register(_close_shared_process)


def prepare_shared_process() -> None:
    """Start the shared process early, because loading the solvers takes several seconds."""
    if _lock.acquire(blocking=False):
        try:
            _shared_process()
        finally:
            _lock.release()


@contextmanager
def job_process(own_process: bool, cancelled: Callable[[], bool]) -> Iterator[JobProcess]:
    """The process for one job: the shared one as soon as it is free, or a new one of its own.

    After an error or a stop, the shared process is replaced.
    """
    if own_process:
        process = JobProcess()
        try:
            yield process
        finally:
            process.close()
        return
    while not _lock.acquire(timeout=0.1):
        if cancelled():
            raise JobCancelled("Cancelled")
    try:
        process = _shared_process()
        try:
            yield process
        except BaseException:
            _close_shared_process()
            raise
        if process.is_worn():
            _close_shared_process()
    finally:
        _lock.release()
