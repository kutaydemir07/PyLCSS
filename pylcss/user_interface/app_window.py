# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The one window of PyLCSS: Home, CAE and MDAO as pages that share a project."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
import logging
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.io_manager.cad_io import CAD_IMPORT_FORMATS
from pylcss.project import is_project_file
from pylcss.translation import tr, tr_message
from pylcss.user_interface.background_shutdown import prepare_window_close
from pylcss.user_interface.common.fields import FieldsInPanels, FieldUndo
from pylcss.user_interface.common.language import add_languages
from pylcss.user_interface.common.theme_manager import apply_theme, current_theme, make_primary
from pylcss.user_interface.example_browser import bundled_examples
from pylcss.user_interface.home_page import EXAMPLE_KINDS, HomePage
from pylcss.user_interface.project_session import ProjectSession
from pylcss.user_interface.recent_projects import forget_project, keep_picture, remember_project
from pylcss.user_interface.shell import Command, Rail, WorkspaceFrame, menu_commands, refresh_icons
from pylcss.user_interface.updates import UpdateRow
from pylcss.user_interface.workspace_loader import WorkspaceLoader
from pylcss.user_interface.workspace_window import (
    WorkspaceWindow,
    app_icon,
    may_close,
    require_idle,
    show_user_guide,
)
from pylcss.workspaces import create_window

logger = logging.getLogger(__name__)

__all__ = ["HOME", "AppWindow"]

HOME = "home"
_WORKSPACES = {
    "cae": ("CAE", "ph.cube", tr("Studies: geometry, mesh, simulation and optimization"), "Ctrl+2"),
    "mdao": ("MDAO", "ph.tree-structure", tr("System model, solution space, optimization and surrogates"), "Ctrl+3"),
}


class _LoadingPage(QtWidgets.QWidget):
    """Stands in for a workspace until its libraries are there."""

    retry = QtCore.Signal()

    def __init__(self, title: str) -> None:
        super().__init__()
        self._title = title
        outer = QtWidgets.QVBoxLayout(self)
        outer.addStretch(2)
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(12)
        self.label = QtWidgets.QLabel()
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setMinimumWidth(420)
        column.addWidget(self.label)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(220)
        column.addWidget(self.bar, 0, QtCore.Qt.AlignCenter)
        self.button = make_primary(QtWidgets.QPushButton(tr("Try again")))
        self.button.clicked.connect(lambda _checked=False: self.retry.emit())
        column.addWidget(self.button, 0, QtCore.Qt.AlignCenter)
        outer.addLayout(column)
        outer.addStretch(3)
        self.show_loading()

    def show_loading(self) -> None:
        self.label.setText(tr("Opening {title}\u2026", title=self._title))
        self.bar.show()
        self.button.hide()

    def show_error(self, message: str) -> None:
        self.label.setText(tr("{title} could not be opened.\n\n{message}",
                              title=self._title, message=tr_message(message)))
        self.bar.hide()
        self.button.show()


class AppWindow(QtWidgets.QMainWindow):
    """A rail at the left and the page that it opens.

    A workspace is loaded when it is first opened, because its engineering libraries
    take seconds and memory. Until then a :class:`_LoadingPage` holds its place.
    """

    def __init__(self, available: Collection[str]) -> None:
        super().__init__()
        self.setObjectName("AppWindow")
        self.setWindowIcon(app_icon())
        self.setMinimumSize(1080, 560)
        self.setAcceptDrops(True)
        self.resize(QtCore.QSize(1600, 900).boundedTo(self.screen().availableGeometry().size() * 0.9))
        self.project = ProjectSession(self)
        self.workspaces: dict[str, WorkspaceWindow] = {}
        self._available = set(available)
        self._after_loading: dict[str, list[Callable[[WorkspaceWindow], object]]] = {}
        self._remembered: Path | None = None

        body = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.rail = Rail()
        self.pages = QtWidgets.QStackedWidget()
        row.addWidget(self.rail)
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(0)
        self.updates = UpdateRow(self)
        column.addWidget(self.updates)
        column.addWidget(self.pages, 1)
        row.addLayout(column, 1)
        self.setCentralWidget(body)

        self.home = HomePage(self, available)
        self._pages: dict[str, QtWidgets.QWidget] = {HOME: self.home}
        self.pages.addWidget(self.home)
        self.rail.add_page(HOME, tr("Home"), "ph.house", tr("New studies, recent projects and examples"), "Ctrl+1")
        for name, (title, icon, tip, keys) in _WORKSPACES.items():
            self.rail.add_page(name, title, icon, tip, keys)
            if name not in self._available:
                self.rail.disable_page(name, tr("PyLCSS {title} is not installed. Run the setup again to add it.",
                                                title=title))
        self.rail.page_requested.connect(self.open_page)
        self.language_button = self.rail.add_menu(tr("Language"), "ph.globe", tr("Language of the program"))
        add_languages(self.language_button.menu(), self)
        self.theme_button = self.rail.add_command(tr("Theme"), "ph.circle-half", "", self._switch_theme)
        self.help_button = self.rail.add_command(
            tr("Help"), "ph.question", tr("User guide (F1)"), lambda: show_user_guide(self))
        self.help_button.setShortcut("F1")

        app = QtWidgets.QApplication.instance()
        self._field_undo = FieldUndo(app)
        self._fields_in_panels = FieldsInPanels(self)
        app.installEventFilter(self._fields_in_panels)
        self._loader = WorkspaceLoader(self)
        self._loader.loaded.connect(self._on_loaded, QtCore.Qt.QueuedConnection)
        self._loader.failed.connect(self._on_load_failed, QtCore.Qt.QueuedConnection)
        self.project.changed.connect(self._on_project_changed)
        self._on_project_changed()
        self.apply_theme(current_theme())
        self.open_page(HOME)

    # Panels deep inside a workspace look for it through the window they are in.
    @property
    def cad_widget(self):
        return self._part_of("cae", "cad_widget")

    @property
    def modeling_widget(self):
        return self._part_of("mdao", "modeling_widget")

    def _part_of(self, workspace: str, name: str):
        if workspace not in self.workspaces:
            raise AttributeError(f"{workspace} is not open")
        return getattr(self.workspaces[workspace], name)

    # -- pages -----------------------------------------------------------------
    def page_name(self) -> str:
        shown = self.pages.currentWidget()
        return next(name for name, page in self._pages.items() if page is shown)

    def open_page(self, name: str, then: Callable[[WorkspaceWindow], object] | None = None) -> None:
        """Show Home or a workspace; *then* gets the workspace once it is there."""
        if name != self.page_name():
            self._keep_picture()
        if name == HOME:
            self.home.refresh_recent()
        elif name not in self._available:
            QtWidgets.QMessageBox.information(
                self, tr("Not installed"),
                tr("PyLCSS {value} is not installed. Run the setup again to add it.",
                   value=_WORKSPACES[name][0]),
            )
            self.rail.set_current(self.page_name())
            return
        elif name not in self.workspaces:
            self._load(name, then)
        self._show(self._pages[name])
        self.rail.set_current(name)
        if then is not None and name in self.workspaces:
            then(self.workspaces[name])

    def _show(self, page: QtWidgets.QWidget) -> None:
        """Bring *page* to the front, with the focus where it was left."""
        left = page.focusWidget()
        self.pages.setCurrentWidget(page)
        if left is not None and left.isVisible() and left.isEnabled():
            left.setFocus()
            return
        frame = page.findChild(WorkspaceFrame)
        if frame is not None:
            frame.take_focus()
        else:
            page.setFocus()

    def _load(self, name: str, then: Callable[[WorkspaceWindow], object] | None) -> None:
        waiting = self._after_loading.get(name)
        if waiting is None:
            waiting = self._after_loading[name] = []
            if name not in self._pages:
                page = _LoadingPage(_WORKSPACES[name][0])
                page.retry.connect(lambda: self.open_page(name))
                self._pages[name] = page
                self.pages.addWidget(page)
            self._pages[name].show_loading()
            self._loader.load(name)
        if then is not None:
            waiting.append(then)

    def _on_loaded(self, name: str) -> None:
        # The loading page is painted before the widgets are built.
        QtCore.QTimer.singleShot(0, self, lambda: self._add_workspace(name))

    def _add_workspace(self, name: str) -> None:
        try:
            workspace = create_window(name, self.project)
            workspace.embed(self)
        except Exception as exc:
            logger.exception("The workspace %s could not be opened", name)
            self._on_load_failed(name, str(exc) or type(exc).__name__)
            return
        placeholder = self._pages[name]
        shown = self.pages.currentWidget() is placeholder
        self.workspaces[name] = self._pages[name] = workspace
        self.pages.addWidget(workspace)
        if shown:
            self._show(workspace)
        self.pages.removeWidget(placeholder)
        placeholder.deleteLater()
        for then in self._after_loading.pop(name, []):
            then(workspace)

    def _on_load_failed(self, name: str, message: str) -> None:
        self._after_loading.pop(name, None)
        self._pages[name].show_error(message)

    # -- commands --------------------------------------------------------------
    def commands(self) -> Iterator[Command]:
        """What the search offers on every page, besides the commands of the page."""
        for name, title, keys in ((HOME, tr("Home"), "Ctrl+1"),
                                  *((name, title, keys) for name, (title, _icon, _tip, keys) in _WORKSPACES.items())):
            if name != self.page_name() and (name == HOME or name in self._available):
                yield Command(title, tr("Page"), lambda name=name: self.open_page(name), keys)
        yield Command(self.theme_button.toolTip(), tr("Theme"), self._switch_theme)
        yield from menu_commands(self.language_button.menu(), tr("Language"))
        yield Command(tr("User guide"), tr("Help"), lambda: show_user_guide(self), "F1")
        for name, kind in EXAMPLE_KINDS.items():
            if name in self._available:
                for example in bundled_examples(kind):
                    yield Command(tr_message(example.title), tr("Example"),
                                  lambda name=name, path=example.path: self.open_example(name, path))

    # -- project ---------------------------------------------------------------
    def new_project(self) -> None:
        if not require_idle(self, self.workspaces.values(), tr("starting a new project")):
            return
        self._keep_picture()
        if self.project.new():
            self.open_page(HOME)

    def open_project(self, path: str | Path | None = None) -> None:
        """Open a project and the workspace that it was made in."""
        if not require_idle(self, self.workspaces.values(), tr("opening another project")):
            return
        self._keep_picture()
        if self.project.open(path):
            used = [workspace for workspace, *_rest in self.project.status()]
            if used and self.page_name() not in used:
                self.open_page(used[0])
        elif path is not None and not Path(path).exists():
            forget_project(path)
            self.home.refresh_recent()

    def open_example(self, workspace: str, path: str | Path) -> None:
        self.open_page(workspace, lambda window: window.open_example(path))

    def _opener_for(self, data: QtCore.QMimeData) -> Callable[[], object] | None:
        """What opens the file that is dragged over the window, or ``None``."""
        paths = [Path(url.toLocalFile()) for url in data.urls() if url.isLocalFile()]
        if len(paths) != 1:
            return None
        path = paths[0]
        if is_project_file(path):
            return lambda: self.open_project(path)
        if path.suffix.lower() in CAD_IMPORT_FORMATS and "cae" in self._available:
            return lambda: self.open_page("cae", lambda window: window.import_geometry(path))
        return None

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        if self._opener_for(event.mimeData()):
            event.setDropAction(QtCore.Qt.CopyAction)
            event.accept()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:  # noqa: N802 - Qt API
        opener = self._opener_for(event.mimeData())
        if opener:
            event.setDropAction(QtCore.Qt.CopyAction)
            event.accept()
            # The file manager waits until the drop is over, so nothing is asked here.
            QtCore.QTimer.singleShot(0, self, opener)

    def _on_project_changed(self) -> None:
        name, path = self.project.name, self.project.path
        self.setWindowTitle(tr("{name} - PyLCSS", name=name) if name else "PyLCSS")
        if path is not None and path != self._remembered:
            remember_project(path)
        self._remembered = path

    def _keep_picture(self) -> None:
        """Show the project on Home the way it was left."""
        workspace = self.workspaces.get(self.page_name())
        if workspace is None or self.project.path is None:
            return
        try:
            keep_picture(self.project.path, workspace.picture())
        except (OSError, RuntimeError):
            logger.warning("No picture of the project could be stored", exc_info=True)

    # -- theme -----------------------------------------------------------------
    def _switch_theme(self) -> None:
        apply_theme("light" if current_theme() == "dark" else "dark")

    def apply_theme(self, theme_name: str) -> None:
        """Bring the pages in line; the theme manager calls this for every window."""
        dark = theme_name == "dark"
        self.theme_button.setToolTip(tr("Switch to the light theme") if dark else tr("Switch to the dark theme"))
        self.theme_button.setAccessibleName(self.theme_button.toolTip())
        refresh_icons(self.rail)
        self.home.apply_theme(theme_name)
        for workspace in self.workspaces.values():
            workspace.apply_theme(theme_name)

    # -- opening and closing ---------------------------------------------------
    def show_as_left(self) -> None:
        """Appear with the size and place of the last time; the first time fill the screen."""
        if self.restoreGeometry(self._settings().value("ui/window", QtCore.QByteArray())):
            self.show()
        else:
            self.showMaximized()

    @staticmethod
    def _settings() -> QtCore.QSettings:
        return QtCore.QSettings("PyLCSS", "PyLCSS")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt API
        workspaces = list(self.workspaces.values())
        if not may_close(self, workspaces, self.project):
            event.ignore()
            return
        self._keep_picture()
        self._settings().setValue("ui/window", self.saveGeometry())
        prepare_window_close(self)
        super().closeEvent(event)
        for workspace in workspaces:
            workspace.shut_down()
