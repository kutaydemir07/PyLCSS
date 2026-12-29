# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the file that the person chose, and say how it went the same way everywhere.

A written file is one line in the status bar. A file that could not be written
is a window with the reason.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_message

__all__ = ["save_file", "say_saved", "show_save_error", "show_status", "with_ending"]

logger = logging.getLogger(__name__)

_STATUS_TIME = 10_000  # milliseconds


def with_ending(path: str, *endings: str) -> Path:
    """``path`` with the first of ``endings``, unless it has one of them already."""
    return Path(path if path.lower().endswith(endings) else f"{path}{endings[0]}")


def save_file(parent: QtWidgets.QWidget, path: str | Path, write: Callable[[Path], object]) -> bool:
    """Call ``write(path)`` and say how it went. Returns whether the file was written."""
    path = Path(path)
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
    try:
        write(path)
    except Exception as exc:
        if not isinstance(exc, OSError):
            logger.exception("%s could not be made", path)
        problem = exc
    else:
        problem = None
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()
    if problem is not None:
        show_save_error(parent, path, problem)
        return False
    say_saved(parent, path)
    return True


def say_saved(widget: QtWidgets.QWidget, path: str | Path) -> None:
    show_status(widget, tr("Exported {path}", path=path))


def show_save_error(parent: QtWidgets.QWidget, path: str | Path, problem: Exception | str) -> None:
    """Say why ``path`` was not written, and what helps."""
    if isinstance(problem, OSError):
        text = tr("{name} could not be written.", name=Path(path).name)
        if problem.strerror:
            text += (" " if text.endswith(".") else "") + tr_message(f"{problem.strerror}.")
        in_use = isinstance(problem, PermissionError) or not problem.strerror
        text += "\n" + (tr("Close it in other programs, or choose another folder.") if in_use
                        else tr("Choose another folder."))
    else:
        text = tr_message(problem)
    QtWidgets.QMessageBox.critical(parent, tr("Export failed"), text)


def show_status(widget: QtWidgets.QWidget | None, text: str) -> None:
    """Show ``text`` in the status bar of the window that holds ``widget``."""
    while widget is not None:
        # statusBar() would add one to a window that has none.
        bar = widget.findChild(QtWidgets.QStatusBar) if isinstance(widget, QtWidgets.QMainWindow) else None
        if bar is not None:
            bar.showMessage(text, _STATUS_TIME)
            return
        widget = widget.parentWidget()
