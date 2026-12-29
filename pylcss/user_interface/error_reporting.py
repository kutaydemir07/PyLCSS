# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Log unexpected errors and tell the user about them.

Without these hooks an error in a button handler or a worker thread ends in
nothing: the installed application has no console to print it to.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr

__all__ = ["ErrorReporter", "install_error_reporting"]

logger = logging.getLogger(__name__)

# An error raised while painting comes back as soon as its message is closed.
_REPEAT_PAUSE_SECONDS = 10.0


class ErrorReporter(QtCore.QObject):
    """Show one message at a time for errors raised on any thread."""

    # Queued, so that a message never opens inside the handler that failed.
    _reported = QtCore.Signal(str, str, str)

    def __init__(self, log_dir: str, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._log_dir = log_dir
        self._message: QtWidgets.QMessageBox | None = None
        self._last_shown: dict[str, float] = {}
        self._active = True
        self._reported.connect(self._show, QtCore.Qt.ConnectionType.QueuedConnection)

    def stop(self) -> None:
        """Keep logging, but open no more messages; used while closing."""
        self._active = False

    def handle(self, exc_type, exc, tb) -> None:
        """Log an exception and queue its message."""
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.critical("Unexpected error", exc_info=(exc_type, exc, tb))
        if not self._active:
            return
        frames = traceback.extract_tb(tb)
        place = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else ""
        summary = f"{exc_type.__name__}: {exc}"
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            self._reported.emit(f"{exc_type.__name__}@{place}", summary, details)
        except RuntimeError:
            # Qt has already deleted this object during shutdown.
            pass

    def handle_thread(self, args) -> None:
        """Adapter for :data:`threading.excepthook`."""
        if args.exc_type is not SystemExit:
            self.handle(args.exc_type, args.exc_value, args.exc_traceback)

    def _show(self, key: str, summary: str, details: str) -> None:
        if not self._active or self._message is not None:
            return
        shown = self._last_shown.get(key)
        if shown is not None and time.monotonic() - shown < _REPEAT_PAUSE_SECONDS:
            return

        message = QtWidgets.QMessageBox(QtWidgets.QApplication.activeWindow())
        message.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        message.setIcon(QtWidgets.QMessageBox.Critical)
        message.setWindowTitle(tr("Unexpected error"))
        message.setText(tr("PyLCSS could not finish the last action."))
        message.setInformativeText(
            f"{summary}\n\n" + tr(
                "Your work is still open. Save it under a new name before you go on.\n"
                "The error is also in the log folder:\n{folder}", folder=self._log_dir)
        )
        copy = message.addButton(tr("Copy details"), QtWidgets.QMessageBox.ActionRole)
        folder = message.addButton(tr("Open log folder"), QtWidgets.QMessageBox.ActionRole)
        message.setDefaultButton(message.addButton(QtWidgets.QMessageBox.Close))
        # Any button closes a QMessageBox unless its own connection is removed.
        copy.clicked.disconnect()
        copy.clicked.connect(lambda: QtGui.QGuiApplication.clipboard().setText(details))
        folder.clicked.disconnect()
        folder.clicked.connect(
            lambda: QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(self._log_dir)
            )
        )

        def closed() -> None:
            self._message = None
            self._last_shown[key] = time.monotonic()

        # destroyed also covers a message that goes away with its parent window.
        message.destroyed.connect(closed)
        self._message = message
        message.open()


def install_error_reporting(log_dir: str | os.PathLike[str]) -> ErrorReporter:
    """Send uncaught errors of every thread to the log and to a message box."""
    reporter = ErrorReporter(os.fspath(log_dir), QtCore.QCoreApplication.instance())
    sys.excepthook = reporter.handle
    threading.excepthook = reporter.handle_thread
    return reporter
