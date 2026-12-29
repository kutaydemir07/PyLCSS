# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Start FreeCAD, one process per document."""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from pylcss.cae.design_studio.freecad_bridge.mod_installer import (
    install_pylcss_mod,
    pylcss_mod_arguments,
)
from pylcss.cae.design_studio.freecad_bridge.paths import (
    freecad_console_command,
    find_freecad_executable,
)
from pylcss.process_utils import headless_subprocess_kwargs

logger = logging.getLogger(__name__)


# The running FreeCAD processes by document, so that two clicks do not open the same file twice.
_RUNNING: Dict[str, QProcess] = {}


class FreeCadLauncher(QObject):
    """Start FreeCAD for a ``.FCStd`` file, or use the process that is already running.

    Signals
    -------
    process_started : str
        FCStd path of the file the launched FreeCAD opened.
    process_exited : (str, int)
        FCStd path + the exit code reported by FreeCAD.
    error_occurred : (str, str)
        FCStd path + the error message for the user.
    """

    process_started = Signal(str)
    process_exited = Signal(str, int)
    error_occurred = Signal(str, str)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._exe: Optional[str] = None
        # When this object is deleted, its processes are disconnected, so that their signals do not
        # call functions that no longer exist.
        self.destroyed.connect(self._cleanup_running)

    # ------------------------------------------------------------------
    # For other modules
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        if self._exe is None:
            self._exe = find_freecad_executable()
        return bool(self._exe)

    def open(
        self,
        fcstd_path: Path | str,
        *,
        prepared: bool = False,
        wait_for_started: bool = True,
    ) -> bool:
        """Launch FreeCAD on ``fcstd_path``.  Returns True on a clean spawn.

        Missing documents are seeded through the console runner. An existing
        tracked process is reused without bringing its window to the foreground.
        The export observer is loaded by the installed FreeCAD Mod.

        When ``prepared=True``, the caller already ran :func:`prepare_document`
        off the GUI thread. When ``wait_for_started=False``, startup completes
        via ``QProcess`` signals without blocking the caller's event loop.
        """
        if not self.is_available():
            msg = (
                "FreeCAD executable not found. Run "
                "`python scripts/install_solvers.py --only freecad`, "
                "or set PYLCSS_FREECAD_EXE."
            )
            logger.error(msg)
            self.error_occurred.emit(str(fcstd_path), msg)
            return False

        fcstd_path = Path(fcstd_path).resolve()
        key = str(fcstd_path)

        existing = _RUNNING.get(key)
        if existing is not None and existing.state() != QProcess.NotRunning:
            logger.info(
                "FreeCAD is already running on %s.", key
            )
            self.process_started.emit(key)
            return True

        # FreeCAD does not open a file that does not exist, so FreeCADCmd creates an empty document first.
        if not prepared and not fcstd_path.exists():
            ok = _seed_empty_fcstd(fcstd_path)
            if not ok:
                msg = (
                    f"Could not create an empty FreeCAD document at {fcstd_path}.\n"
                    "FreeCAD opens without a file. Save the document to this path with File > "
                    "Save As, so that PyLCSS finds the geometry."
                )
                logger.warning(msg)
                self.error_occurred.emit(key, msg)

        proc = QProcess(self)
        proc.setProgram(self._exe)

        # The observer is loaded by Mod/PyLCSS/InitGui.py.
        args = pylcss_mod_arguments()
        if fcstd_path.exists():
            args.append(str(fcstd_path))
        proc.setArguments(args)

        proc.finished.connect(lambda code, _status, k=key: self._on_finished(k, code))
        proc.errorOccurred.connect(
            lambda err, k=key: self._on_error(k, proc, err)
        )

        cmdline = self._exe + " " + " ".join(shlex.quote(a) for a in args)
        logger.info("Launching FreeCAD: %s", cmdline)
        _RUNNING[key] = proc
        if not wait_for_started:
            timer = QTimer(proc)
            timer.setSingleShot(True)

            def _on_started(k=key, t=timer):
                t.stop()
                self.process_started.emit(k)

            def _on_timeout(k=key, p=proc):
                if p.state() == QProcess.Starting:
                    if _RUNNING.get(k) is p:
                        _RUNNING.pop(k, None)
                    p.kill()
                    self.error_occurred.emit(k, "FreeCAD failed to start within 5s.")

            proc.started.connect(_on_started)
            timer.timeout.connect(_on_timeout)
            timer.start(5_000)
            proc.start()
            return True

        proc.start()
        if not proc.waitForStarted(5_000):
            if _RUNNING.get(key) is proc:
                _RUNNING.pop(key, None)
            self.error_occurred.emit(key, "FreeCAD failed to start within 5s.")
            return False

        self.process_started.emit(key)
        return True

    def is_open(self, fcstd_path: Path | str) -> bool:
        proc = _RUNNING.get(str(Path(fcstd_path).resolve()))
        return proc is not None and proc.state() != QProcess.NotRunning

    def close(self, fcstd_path: Path | str, force: bool = False) -> None:
        """Close the FreeCAD process of this file. With ``force`` the process is killed.
        """
        key = str(Path(fcstd_path).resolve())
        proc = _RUNNING.get(key)
        if proc is None or proc.state() == QProcess.NotRunning:
            return
        if force:
            proc.kill()
        else:
            proc.terminate()

    # ------------------------------------------------------------------
    # For this module
    # ------------------------------------------------------------------
    def _on_error(self, key: str, proc: QProcess, err: QProcess.ProcessError) -> None:
        if proc.state() == QProcess.NotRunning and _RUNNING.get(key) is proc:
            _RUNNING.pop(key, None)
        try:
            self.error_occurred.emit(key, _qprocess_error_text(err))
        except RuntimeError:
            pass

    def _on_finished(self, key: str, code: int) -> None:
        _RUNNING.pop(key, None)
        try:
            self.process_exited.emit(key, int(code))
        except RuntimeError:
            # Already deleted, which is normal when the application closes.
            pass

    def _cleanup_running(self, *_args) -> None:
        """Remove the processes of this object from ``_RUNNING`` when it is deleted."""
        for key, proc in list(_RUNNING.items()):
            if proc.parent() is self:
                try:
                    proc.finished.disconnect()
                except (TypeError, RuntimeError):
                    pass
                try:
                    proc.errorOccurred.disconnect()
                except (TypeError, RuntimeError):
                    pass
                _RUNNING.pop(key, None)


def prepare_document(fcstd_path: Path | str) -> str | None:
    """Install the export macro and create a missing ``.FCStd`` file.

    Returns a warning message if seeding failed (FreeCAD can still open empty),
    or ``None`` on success. Safe to run in a worker thread.
    """
    install_pylcss_mod()
    resolved = Path(fcstd_path).resolve()
    if resolved.exists():
        return None
    if _seed_empty_fcstd(resolved):
        return None
    msg = (
        f"Could not create an empty FreeCAD document at {resolved}.\n"
        "FreeCAD opens without a file. Save the document to this path with File > Save As, so "
        "that PyLCSS finds the geometry."
    )
    logger.warning(msg)
    return msg


def _seed_empty_fcstd(target: Path) -> bool:
    """Create a valid empty document through FreeCAD's console runner."""
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = freecad_console_command()
    if not cmd:
        return False

    # A macro that saves an empty document. It is passed as a file, because the ``-c`` option does
    # not work in every FreeCAD version.
    script = (
        "import FreeCAD\n"
        "import sys\n"
        f"doc = FreeCAD.newDocument({target.stem!r})\n"
        f"doc.saveAs({str(target)!r})\n"
        "FreeCAD.closeDocument(doc.Name)\n"
        "sys.exit(0)\n"
    )
    script_handle = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".FCMacro", delete=False, encoding="utf-8"
        ) as fh:
            fh.write(script)
            script_handle = fh.name
        proc = subprocess.run(
            [*cmd, script_handle],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            **headless_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not target.exists():
            logger.warning(
                "FreeCADCmd could not create the document (rc=%s): %s",
                proc.returncode,
                (proc.stderr or proc.stdout or "").strip()[:300],
            )
            return False
        return True
    except Exception as exc:
        logger.warning("FreeCADCmd error while creating the document: %s", exc)
        return False
    finally:
        if script_handle:
            try:
                os.unlink(script_handle)
            except OSError:
                pass


def _qprocess_error_text(err: QProcess.ProcessError) -> str:
    """Return the message for a QProcess error."""
    mapping = {
        QProcess.FailedToStart: "FreeCAD failed to start (executable missing or not runnable).",
        QProcess.Crashed: "FreeCAD crashed.",
        QProcess.Timedout: "FreeCAD took too long to start.",
        QProcess.ReadError: "Error while reading the output of FreeCAD.",
        QProcess.WriteError: "Error while writing to FreeCAD.",
        QProcess.UnknownError: "FreeCAD reported an unknown error.",
    }
    if err in mapping:
        return mapping[err]
    # Not every version of PySide6 can convert ProcessError with int().
    code = getattr(err, "value", err)
    return f"QProcess error #{code}"
