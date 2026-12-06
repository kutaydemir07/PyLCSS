# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose an installed PyLCSS workspace before loading engineering libraries."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.user_interface.common.theme_manager import is_dark_theme
from pylcss.workspaces import create_window

import threading

logger = logging.getLogger(__name__)


class WorkspaceImportWorker(QtCore.QObject):
    """Asynchronously imports one workspace at a time off the Qt event loop."""

    finished = QtCore.Signal(str)
    failed = QtCore.Signal(str, str)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._loaded: set[str] = set()
        self._in_progress: str | None = None
        self._requested: str | None = None
        self._warmup_queue: list[str] = []
        self._worker_running = False

    def warmup(self, available: Sequence[str]) -> None:
        """Queue optional background imports on the single serialized worker."""
        start_thread = False
        with self._lock:
            if self._requested is not None:
                return
            for name in ("mdao", "cae"):
                if (
                    name in available
                    and name not in self._loaded
                    and name != self._in_progress
                    and name not in self._warmup_queue
                ):
                    self._warmup_queue.append(name)
            if self._warmup_queue and not self._worker_running:
                self._worker_running = True
                start_thread = True
        if start_thread:
            self._start_thread()

    def request_load(self, name: str) -> None:
        """Ensure *name* is imported, emitting finished or failed exactly once."""
        emit_loaded = False
        start_thread = False
        with self._lock:
            # Never keep warming an unchosen workspace once the user chooses one.
            self._warmup_queue.clear()
            if name in self._loaded:
                self._requested = None
                emit_loaded = True
            else:
                self._requested = name
                if not self._worker_running:
                    self._worker_running = True
                    start_thread = True

        # Emit outside the lock so queued/direct receivers cannot deadlock.
        if emit_loaded:
            self._emit_safe(self.finished, name)
        elif start_thread:
            self._start_thread()

    def cancel(self) -> None:
        """Drop pending warmup and suppress notifications for in-flight loads."""
        with self._lock:
            self._warmup_queue.clear()
            self._requested = None

    def _start_thread(self) -> None:
        threading.Thread(
            target=self._run_loop,
            name="pylcss-workspace-import",
            daemon=True,
        ).start()

    @staticmethod
    def _emit_safe(signal: QtCore.SignalInstance, *args: object) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            # The StartPage QObject was already destroyed during shutdown.
            pass

    def _run_loop(self) -> None:
        try:
            while True:
                emit_already_loaded: str | None = None
                with self._lock:
                    name: str | None = None
                    if self._requested is not None:
                        if self._requested in self._loaded:
                            emit_already_loaded = self._requested
                            self._requested = None
                        else:
                            name = self._requested
                    while name is None and emit_already_loaded is None and self._warmup_queue:
                        candidate = self._warmup_queue.pop(0)
                        if candidate not in self._loaded:
                            name = candidate
                    if name is None and emit_already_loaded is None:
                        self._in_progress = None
                        self._worker_running = False
                        return
                    self._in_progress = name

                if emit_already_loaded is not None:
                    self._emit_safe(self.finished, emit_already_loaded)
                    continue

                assert name is not None
                error: str | None = None
                try:
                    self._import_one(name)
                except Exception as exc:
                    logger.exception("Background import failed for workspace %s", name)
                    error = str(exc)

                with self._lock:
                    self._in_progress = None
                    if error is None:
                        self._loaded.add(name)
                    notify = self._requested == name
                    if notify:
                        self._requested = None

                if notify:
                    if error is None:
                        self._emit_safe(self.finished, name)
                    else:
                        self._emit_safe(self.failed, name, error)
        except BaseException:
            with self._lock:
                self._in_progress = None
                self._worker_running = False
            raise

    def _import_one(self, name: str) -> None:
        if name == "mdao":
            import pylcss.mdao.user_interface.main_application_window  # noqa: F401
        elif name == "cae":
            import pylcss.cae.user_interface.main_window  # noqa: F401
        else:
            raise ValueError(f"Unknown workspace: {name}")


class WorkspaceButton(QtWidgets.QPushButton):
    """Clean, two-line workspace launch button."""

    def __init__(
        self,
        title: str,
        description: str,
        enabled: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(2)

        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.title_label.setAlignment(QtCore.Qt.AlignCenter)

        desc_text = (
            description
            if enabled
            else f"{description} • Not installed"
        )
        self.desc_label = QtWidgets.QLabel(desc_text)
        self.desc_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.desc_label.setAlignment(QtCore.Qt.AlignCenter)

        layout.addWidget(self.title_label)
        layout.addWidget(self.desc_label)
        self.setFixedHeight(64)
        self.setEnabled(enabled)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        if hasattr(self, "title_label") and hasattr(self, "desc_label"):
            if enabled:
                self.title_label.setStyleSheet(
                    "font-size: 13px; font-weight: bold; color: #ffffff; background: transparent;"
                )
                self.desc_label.setStyleSheet(
                    "font-size: 10.5px; color: rgba(255, 255, 255, 0.85); background: transparent;"
                )
                self.setCursor(QtCore.Qt.PointingHandCursor)
            else:
                self.title_label.setStyleSheet(
                    "font-size: 13px; font-weight: bold; color: #888888; background: transparent;"
                )
                self.desc_label.setStyleSheet(
                    "font-size: 10.5px; color: #888888; background: transparent;"
                )
                self.setCursor(QtCore.Qt.ForbiddenCursor)


class StartPage(QtWidgets.QMainWindow):
    """Compact workspace chooser dialog with canonical branding and async loading."""

    def __init__(self, available: Sequence[str], preload: bool = False) -> None:
        super().__init__()
        QtWidgets.QApplication.instance().setQuitOnLastWindowClosed(False)
        self.setWindowTitle("PyLCSS — Choose a workspace")

        icon_path = Path(__file__).with_name("icon.png")
        if icon_path.is_file():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))

        self.setFixedSize(460, 390)
        self.setWindowFlags(
            QtCore.Qt.Window
            | QtCore.Qt.WindowTitleHint
            | QtCore.Qt.WindowSystemMenuHint
            | QtCore.Qt.WindowMinimizeButtonHint
            | QtCore.Qt.WindowCloseButtonHint
        )
        self._available = set(available)
        self._windows: dict[str, QtWidgets.QMainWindow] = {}
        self._buttons: dict[str, WorkspaceButton] = {}
        self._centered = False
        self._loading_workspace: str | None = None
        self._awaiting_import: str | None = None
        self._cursor_overridden = False
        self._closing = False

        container = QtWidgets.QWidget()
        self.setCentralWidget(container)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(36, 20, 36, 20)
        layout.setSpacing(7)

        # PyLCSS Brand Logo
        if icon_path.is_file():
            logo_label = QtWidgets.QLabel()
            pixmap = QtGui.QPixmap(str(icon_path))
            scaled_pixmap = pixmap.scaled(
                68, 68, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
            )
            logo_label.setPixmap(scaled_pixmap)
            logo_label.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(logo_label)

        # App Title
        title = QtWidgets.QLabel("PyLCSS")
        title.setAlignment(QtCore.Qt.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        layout.addWidget(title)

        # Subtitle
        self.subtitle = QtWidgets.QLabel("Choose a workspace to open")
        self.subtitle.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.subtitle)

        # Indeterminate Progress Bar for Loading
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        # Workspace Buttons
        for name, title_text, description in (
            (
                "mdao",
                "PyLCSS MDAO",
                "System modeling, optimization & surrogate models",
            ),
            (
                "cae",
                "PyLCSS CAE",
                "CAD, meshing, simulation & topology optimization",
            ),
        ):
            is_avail = name in self._available
            button = WorkspaceButton(title_text, description, enabled=is_avail)
            button.clicked.connect(
                lambda checked=False, selected=name: self.open_workspace(selected)
            )
            layout.addWidget(button)
            self._buttons[name] = button

        self._apply_theme()

        # Non-blocking background loader (serialized single worker, queued Qt delivery)
        self._worker = WorkspaceImportWorker(self)
        self._worker.finished.connect(
            self._on_import_finished, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self._worker.failed.connect(
            self._on_import_failed, QtCore.Qt.ConnectionType.QueuedConnection
        )
        if preload:
            preload_targets = tuple(available)
            QtCore.QTimer.singleShot(
                0, lambda targets=preload_targets: self._start_preload(targets)
            )

    def _start_preload(self, available: Sequence[str]) -> None:
        if not self._closing and self._loading_workspace is None:
            self._worker.warmup(available)

    def center_on_screen(self) -> None:
        """Center the compact window on the active primary screen."""
        screen = QtGui.QGuiApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + (geo.height() - self.height()) // 2
            self.move(x, y)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if not self._centered:
            self.center_on_screen()
            self._centered = True

    def _apply_theme(self, theme_name: str | None = None) -> None:
        dark = is_dark_theme() if theme_name is None else (theme_name == "dark")
        chosen = "dark" if dark else "light"
        dim_color = "#b5bac1" if dark else "#667085"
        self.subtitle.setStyleSheet(
            f"font-size: 11px; color: {dim_color}; margin-bottom: 2px;"
        )
        bg_col = "#282a2e" if dark else "#d5dce5"
        chunk_col = "#d29922" if dark else "#4f6f91"
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ border: none; background-color: {bg_col}; height: 4px; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background-color: {chunk_col}; border-radius: 2px; }}"
        )
        self.setProperty("_pylcss_theme_ready", chosen)

    def apply_theme(self, theme_name: str | None = None) -> None:
        """Called automatically when application theme changes."""
        self._apply_theme(theme_name)

    def _set_wait_cursor(self, active: bool) -> None:
        if active and not self._cursor_overridden:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            self._cursor_overridden = True
        elif not active and self._cursor_overridden:
            QtWidgets.QApplication.restoreOverrideCursor()
            self._cursor_overridden = False

    def open_workspace(self, name: str) -> None:
        if self._closing or self._loading_workspace is not None:
            return
        if name in self._windows:
            window = self._windows[name]
            window.showMaximized()
            window.raise_()
            window.activateWindow()
            self.hide()
            return
        if name not in self._available:
            return

        # Immediate visual feedback so the user sees work is active
        self._loading_workspace = name
        self._awaiting_import = name
        self.subtitle.setText(f"Loading PyLCSS {name.upper()}...")
        self.progress_bar.show()
        for btn in self._buttons.values():
            btn.setEnabled(False)
        self._set_wait_cursor(True)

        # Delegate library import to the single background worker so Qt stays responsive
        self._worker.request_load(name)

    def _on_import_finished(self, name: str) -> None:
        if self._closing or self._awaiting_import != name:
            return
        self._awaiting_import = None
        self.subtitle.setText(f"Initializing {name.upper()}...")
        # Yield back to the normal Qt event loop so the subtitle paints cleanly
        # without re-entrant processEvents().
        QtCore.QTimer.singleShot(
            0, lambda selected=name: self._initialize_workspace(selected)
        )

    def _initialize_workspace(self, name: str) -> None:
        if self._closing or self._loading_workspace != name:
            return
        error: Exception | None = None
        try:
            if name not in self._windows:
                window = create_window(name)
                window.setAttribute(QtCore.Qt.WA_DeleteOnClose)
                window.destroyed.connect(
                    lambda _obj=None, selected=name: self.workspace_closed(selected)
                )
                self._windows[name] = window
            window = self._windows[name]
            window.showMaximized()
            window.raise_()
            window.activateWindow()
            self.hide()
        except Exception as exc:
            logger.exception("Workspace startup failed")
            error = exc
        finally:
            self._loading_workspace = None
            self._awaiting_import = None
            self._set_wait_cursor(False)
            self._reset_loading_state()

        if error is not None and not self._closing:
            QtWidgets.QMessageBox.critical(
                self, "Could not open workspace", str(error)
            )

    def _on_import_failed(self, name: str, error: str) -> None:
        if self._closing or self._awaiting_import != name:
            return
        self._loading_workspace = None
        self._awaiting_import = None
        self._set_wait_cursor(False)
        self._reset_loading_state()
        logger.error("Failed to load workspace %s: %s", name, error)
        QtWidgets.QMessageBox.critical(self, "Could not open workspace", error)

    def _reset_loading_state(self) -> None:
        self.progress_bar.hide()
        self.subtitle.setText("Choose a workspace to open")
        self._apply_theme()
        for k, btn in self._buttons.items():
            btn.setEnabled(k in self._available)

    def workspace_closed(self, name: str) -> None:
        self._windows.pop(name, None)
        if self._closing:
            return
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._closing = True
        if any(not window.close() for window in list(self._windows.values())):
            self._closing = False
            event.ignore()
            return
        self._worker.cancel()
        self._loading_workspace = None
        self._awaiting_import = None
        self._set_wait_cursor(False)
        QtWidgets.QApplication.instance().quit()
        event.accept()

