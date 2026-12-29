# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The row above the pages that offers a new version and follows its preparation."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss import __version__, updater
from pylcss.translation import mid_sentence, tr, tr_message
from pylcss.user_interface.common.language import margins

logger = logging.getLogger(__name__)

__all__ = ["UpdateRow"]

_START_DELAY_MS = 5_000
_HOUR_MS = 60 * 60 * 1000
_FOLLOW_MS = 500
_DAY = 24 * 60 * 60
_TRUE = {"1", "true", "yes", "on"}

_Button = tuple[str, Callable[[], object]]


def _installed_root() -> Path | None:
    """The folder of the Windows installation, or None for a copy that runs from source."""
    root = os.environ.get("PYLCSS_INSTALL_ROOT")
    return Path(root) if root else None


def _has_setup() -> bool:
    """Whether the setup program for Linux or macOS installed this copy. It also updates it."""
    return (Path(updater.__file__).resolve().parents[2] / "install" / "installation.json").is_file()


class UpdateRow(QtWidgets.QWidget):
    """Hidden until there is something to say. *host* is the application window.

    The work itself is done by other processes (see :mod:`pylcss.updater`), so nothing
    here waits, and an update that is being prepared outlives the window.
    """

    def __init__(self, host: QtWidgets.QWidget) -> None:
        super().__init__()
        self._host = host
        self._root = _installed_root()
        self._latest = ""
        self._asked = False  # by the user, who then gets every answer
        self._check: QtCore.QProcess | None = None
        self._preparing: subprocess.Popen | None = None

        self.setObjectName("UpdateRow")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setAccessibleName(tr("Update"))
        self._row = QtWidgets.QHBoxLayout(self)
        self._row.setContentsMargins(margins(16, 6, 12, 6))
        self._row.setSpacing(8)
        self.label = QtWidgets.QLabel()
        self.label.setTextFormat(QtCore.Qt.PlainText)
        self.label.setWordWrap(True)
        self._row.addWidget(self.label, 1)
        self.buttons: list[QtWidgets.QPushButton] = []
        # As high without buttons as with them, or the page below would jump.
        button = QtWidgets.QPushButton(tr("Update"), self)
        button.ensurePolished()
        edges = self._row.contentsMargins()
        self.setMinimumHeight(button.sizeHint().height() + edges.top() + edges.bottom())
        button.deleteLater()
        self.hide()

        self._follow = QtCore.QTimer(self)
        self._follow.setInterval(_FOLLOW_MS)
        self._follow.timeout.connect(self._show_state)
        if self._root is not None:
            # Hourly, because a window can stay open for days.
            self._hourly = QtCore.QTimer(self)
            self._hourly.setInterval(_HOUR_MS)
            self._hourly.timeout.connect(self.check_when_due)
            self._hourly.start()
            QtCore.QTimer.singleShot(_START_DELAY_MS, self, self.check_when_due)

    # -- row -------------------------------------------------------------------
    def _say(self, text: str, *buttons: _Button) -> None:
        self.label.setText(text)
        for button in self.buttons:
            button.hide()
            button.deleteLater()
        self.buttons = []
        for title, action in buttons:
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(lambda _checked=False, action=action: action())
            self._row.addWidget(button)
            self.buttons.append(button)
        self.show()

    # -- looking for a version -------------------------------------------------
    @staticmethod
    def _settings() -> QtCore.QSettings:
        return QtCore.QSettings("PyLCSS", "PyLCSS")

    def _seconds_since(self, key: str) -> float:
        try:
            return abs(time.time() - float(self._settings().value(key, 0)))
        except (TypeError, ValueError):
            return float("inf")

    def check_when_due(self) -> None:
        """Without being asked: at most once a day, and silent unless there is an update."""
        if self._root is None or self.isVisible() or self._check is not None:
            return
        if updater.read_state(self._root).name in ("preparing", "interrupted", "ready"):
            self._show_state()
        elif (os.environ.get("PYLCSS_DISABLE_UPDATE_CHECK", "").strip().lower() not in _TRUE
              and self._seconds_since("updates/checked") >= _DAY):
            self._look()

    def check_now(self) -> None:
        """The command in the menu."""
        self._asked = True
        if self._root is not None:
            state = updater.read_state(self._root).name
            if state in ("preparing", "interrupted", "ready") or self._preparing is not None:
                self._show_state()
                return
        self._say(tr("Looking for a new version\u2026"))
        self._look()

    def _look(self) -> None:
        if self._check is not None:
            return
        self._check = QtCore.QProcess(self)
        self._check.finished.connect(self._on_checked)
        self._check.errorOccurred.connect(self._on_check_error)
        self._check.start(sys.executable, ["-X", "utf8", updater.__file__, "check"])

    def _on_check_error(self, error: QtCore.QProcess.ProcessError) -> None:
        if error == QtCore.QProcess.FailedToStart:  # any other error also finishes
            self._on_checked()

    def _on_checked(self, *_result) -> None:
        check, self._check = self._check, None
        answer = bytes(check.readAllStandardOutput().data()).decode("utf-8", errors="replace")
        problem = bytes(check.readAllStandardError().data()).decode("utf-8", errors="replace").strip()
        check.deleteLater()
        asked, self._asked = self._asked, False
        try:
            found = json.loads(answer)
            self._latest, newer = str(found["latest"]), bool(found["newer"])
        except (ValueError, KeyError, TypeError):
            logger.info("Looking for an update failed: %s", problem or check.errorString())
            if asked:
                self._say(tr_message(problem) or tr("The program that looks for updates did not start."),
                          (tr("Try again"), self.check_now), (tr("Close"), self.hide))
            return
        self._settings().setValue("updates/checked", time.time())
        if newer and (asked or self._latest != self._rejected()):
            self._offer()
        elif asked:
            self._say(tr("PyLCSS {version} is up to date.", version=__version__), (tr("Close"), self.hide))

    def _rejected(self) -> str:
        return updater.rejected_version(self._root) if self._root is not None else ""

    def _offer(self) -> None:
        found = tr("PyLCSS {latest} is available. You have {installed}.", latest=self._latest, installed=__version__)
        if self._root is None and _has_setup():
            self._say(found, (tr("Open download page"), self._open_download_page), (tr("Close"), self.hide))
            return
        if self._root is None:
            self._say(found + " " + tr("This copy runs from source, so update it with git pull."),
                      (tr("Close"), self.hide))
            return
        if self._latest == self._rejected():
            found += " " + tr("It did not start on this computer before.")
        self._say(found, (tr("Update"), self.update_now), (tr("Later"), self.hide))

    # -- preparing and installing ----------------------------------------------
    def update_now(self) -> None:
        """Prepare the update beside the installation, while the user goes on working."""
        if updater.read_state(self._root).name != "preparing":
            try:
                self._preparing = updater.start_preparing(self._root, self._latest)
            except OSError as exc:
                self._say(tr("The update could not be started: {exc}", exc=tr_message(exc)), (tr("Close"), self.hide))
                return
        self._show_state()

    def _show_state(self) -> None:
        """Show how far the update is, also one that an earlier window has started."""
        if self._preparing is not None and self._preparing.poll() is not None:
            self._preparing = None
        state = updater.read_state(self._root)
        # A process that has just started does not hold its lock yet.
        running = state.name == "preparing" or (
            self._preparing is not None and state.name in ("idle", "interrupted"))
        self._latest = state.version or self._latest
        name = " ".join(filter(None, ("PyLCSS", self._latest)))
        self._follow.stop()
        if running:
            text = tr("Preparing {name}: {step}\u2026 You can go on working.",
                      name=name, step=mid_sentence(tr_message(state.text)))
            if self.label.text() != text or not self.isVisible():
                self._say(text)
            self._follow.start()
        elif state.name == "ready":
            self._say(tr("{name} is ready. It is installed the next time PyLCSS starts.", name=name),
                      (tr("Restart now"), self.restart), (tr("Later"), self.hide))
        elif state.name == "interrupted":
            self._say(tr("The preparation of {name} was interrupted.", name=name),
                      (tr("Continue"), self.update_now), (tr("Later"), self.hide))
        elif state.name == "setup":
            self._say(tr("{name} cannot be installed from here. {reason}", name=name, reason=tr_message(state.text)),
                      (tr("Open download page"), self._open_download_page), (tr("Close"), self.hide))
        elif state.name == "failed":
            self._say(tr("{name} could not be prepared. {reason} PyLCSS {installed} is unchanged. "
                         "Details are in {log}.", name=name, reason=tr_message(state.text),
                         installed=__version__, log=updater.log_file(self._root)),
                      (tr("Try again"), self.update_now), (tr("Close"), self.hide))
        else:
            self.hide()

    @staticmethod
    def _open_download_page() -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(updater.DOWNLOAD_PAGE))

    def restart(self) -> None:
        """Close the window, which asks about unsaved work, and let the launcher go on."""
        project = self._host.project.path
        if not self._host.close():
            return
        command = [str(self._root / "PyLCSS.exe"), "--wait-for", str(os.getpid())]
        if self._host.project.path is not None:
            project = self._host.project.path  # saved under a name while closing
        if project is not None:
            command.append(str(project))
        # Without this the frozen launcher takes itself for a part of the one that
        # started this window, and looks for the files that that one has deleted.
        environment = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
        subprocess.Popen(command, cwd=self._root, env=environment)
