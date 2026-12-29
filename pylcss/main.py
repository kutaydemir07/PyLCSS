# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""
Start the PyLCSS application.
"""

import os
import sys
import logging
import faulthandler
from pathlib import Path

from pylcss.config import CRASH_LOG_PATH, LOG_DIR, open_log_file, setup_logging

# Install the fault handler first. Python cannot catch a crash inside VTK, OpenCASCADE or another
# C++ library; Windows only shows an error dialog. faulthandler then writes the Python stack that
# led to the crash to pylcss_crash.log.
try:
    _crash_log_file = open_log_file(CRASH_LOG_PATH)
    faulthandler.enable(file=_crash_log_file, all_threads=True)
except Exception:
    # The application must start even if the crash log cannot be opened.
    try:
        faulthandler.enable()
    except Exception:
        pass

import numpy as np  # noqa: E402 - after the fault handler

# Patch for NumPy 2.0 compatibility
if not hasattr(np, 'float_'):
    np.float_ = np.float64

from typing import NoReturn  # noqa: E402

# Read by QtPy, which NodeGraphQt imports.
os.environ['QT_API'] = 'pyside6'

from PySide6 import QtCore, QtWidgets  # noqa: E402

setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)

# Many texts are created when a module is loaded, so the language comes before the interface.
from pylcss.user_interface.common.language import apply_language, start_saved_language  # noqa: E402

start_saved_language()


def _announce_running() -> None:
    """Tell the launcher and the setup program that PyLCSS files are in use.

    Windows closes the mutex when this process ends, so nothing has to be kept.
    """
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.CreateMutexW(None, False, "PyLCSS-Running")


def _signal_launcher_ready() -> None:
    """Tell the Windows launcher that the main window is on screen."""
    event_name = os.environ.pop("PYLCSS_STARTUP_EVENT", "")
    if sys.platform != "win32" or not event_name:
        return

    try:
        import ctypes
        import ctypes.wintypes

        event_modify_state = 0x0002
        open_event = ctypes.windll.kernel32.OpenEventW
        open_event.argtypes = [
            ctypes.wintypes.DWORD,
            ctypes.wintypes.BOOL,
            ctypes.wintypes.LPCWSTR,
        ]
        open_event.restype = ctypes.wintypes.HANDLE
        set_event = ctypes.windll.kernel32.SetEvent
        set_event.argtypes = [ctypes.wintypes.HANDLE]
        set_event.restype = ctypes.wintypes.BOOL
        close_handle = ctypes.windll.kernel32.CloseHandle
        close_handle.argtypes = [ctypes.wintypes.HANDLE]
        close_handle.restype = ctypes.wintypes.BOOL
        event_handle = open_event(event_modify_state, False, event_name)
        if not event_handle:
            return
        try:
            set_event(event_handle)
        finally:
            close_handle(event_handle)
    except OSError:
        # If this fails, the launcher hides the splash screen after its time limit.
        pass

from pylcss.user_interface.common.theme_manager import apply_saved_theme  # noqa: E402


def main() -> NoReturn:
    """
    Create the Qt application, show the main window and run until it closes.
    """
    _announce_running()
    app: QtWidgets.QApplication = QtWidgets.QApplication(sys.argv)
    from pylcss.user_interface.background_shutdown import (
        finish_background_shutdown,
        prepare_application_quit,
    )

    from pylcss.user_interface.error_reporting import install_error_reporting
    from pylcss.user_interface.garbage_collection import GuiThreadGarbageCollector

    GuiThreadGarbageCollector(app)
    error_reporter = install_error_reporting(LOG_DIR)
    app.aboutToQuit.connect(error_reporter.stop)
    app.aboutToQuit.connect(prepare_application_quit)
    apply_language(app)
    # Set the saved theme before any widget reads its colors.
    apply_saved_theme()
    import argparse
    from pylcss.workspaces import WORKSPACES, installed_workspaces
    from pylcss.user_interface.app_window import AppWindow

    parser = argparse.ArgumentParser(description="PyLCSS engineering workspaces")
    parser.add_argument("--workspace", choices=WORKSPACES, help="page to open first")
    parser.add_argument("file", nargs="?", type=Path, help="project or study to open")
    # Use Python's arguments, because Qt can lose characters of Windows paths.
    arguments, _ = parser.parse_known_args()
    window = AppWindow(installed_workspaces())
    window.show_as_left()
    if arguments.file is not None:
        QtCore.QTimer.singleShot(0, window, lambda: window.open_project(arguments.file))
    elif arguments.workspace:
        QtCore.QTimer.singleShot(0, window, lambda: window.open_page(arguments.workspace))
    window.raise_()
    window.activateWindow()
    # Let Qt process its initial show/paint events before dismissing the splash.
    QtCore.QTimer.singleShot(100, _signal_launcher_ready)
    
    exit_code = app.exec()
    finish_background_shutdown(exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
