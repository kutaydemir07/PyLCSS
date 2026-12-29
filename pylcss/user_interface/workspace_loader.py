# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Load the engineering libraries of a workspace while the window stays usable."""

from __future__ import annotations

import importlib
import logging
import threading

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.workspaces import WINDOW_MODULES

logger = logging.getLogger(__name__)

__all__ = ["WorkspaceLoader"]


def _create_qt_types() -> None:
    """Let PySide6 create all its types now, in the main thread.

    It creates each one at its first use. The program crashes when an import in
    the background and the window cause that at the same moment.
    """
    for module in (QtCore, QtGui, QtWidgets):
        for name in dir(module):
            getattr(module, name)


class WorkspaceLoader(QtCore.QObject):
    """Import workspaces in the background, one after the other."""

    loaded = QtCore.Signal(str)
    failed = QtCore.Signal(str, str)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._one_at_a_time = threading.Lock()

    def load(self, name: str) -> None:
        """Import *name* and emit ``loaded`` or ``failed`` once."""
        _create_qt_types()
        threading.Thread(
            target=self._import, args=(name,), name="pylcss-workspace-import", daemon=True
        ).start()

    def _import(self, name: str) -> None:
        try:
            with self._one_at_a_time:
                importlib.import_module(WINDOW_MODULES[name])
        except Exception as exc:
            logger.exception("The workspace %s could not be loaded", name)
            self._tell(self.failed, name, str(exc) or type(exc).__name__)
        else:
            self._tell(self.loaded, name)

    @staticmethod
    def _tell(signal: QtCore.SignalInstance, *args: str) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            pass  # the window was closed meanwhile
