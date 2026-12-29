# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What the CAE and the MDAO window have in common: project, menu keys, theme and guide."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.background_shutdown import prepare_window_close
from pylcss.user_interface.common.language import add_languages
from pylcss.user_interface.common.theme_manager import apply_theme, current_theme, is_theme_applied
from pylcss.user_interface.project_session import ProjectSession
from pylcss.user_interface.recent_projects import recent_projects
from pylcss.user_interface.shell import ProjectChip

__all__ = [
    "WorkspaceWindow",
    "add_command",
    "add_project_commands",
    "app_icon",
    "may_close",
    "require_idle",
    "show_user_guide",
]

_guide: QtWidgets.QDialog | None = None


def app_icon() -> QtGui.QIcon:
    return QtGui.QIcon(str(Path(__file__).with_name("icon.png")))


def add_command(owner: QtWidgets.QWidget, menu: QtWidgets.QMenu, text: str, slot: Callable[[], object],
                keys: str = "", tip: str = "") -> QtGui.QAction:
    """Add an action to *menu* whose keys work everywhere in *owner*."""
    action = menu.addAction(text)
    action.triggered.connect(lambda _checked=False: slot())
    if keys:
        action.setShortcut(keys)
        # A menu that hangs on a button does not listen to its own keys.
        owner.addAction(action)
    if tip:
        action.setToolTip(tip)
        action.setStatusTip(tip)
    return action


class _NeedsContent(QtCore.QObject):
    """Offers commands only while the project holds something."""

    def __init__(self, menu: QtWidgets.QMenu, project: ProjectSession, actions: list[QtGui.QAction]) -> None:
        super().__init__(menu)
        self._project, self._actions = project, actions
        project.changed.connect(self.refresh)
        self.refresh()

    @QtCore.Slot()
    def refresh(self) -> None:
        for action in self._actions:
            action.setEnabled(not self._project.is_empty())


def add_project_commands(owner: QtWidgets.QWidget, menu: QtWidgets.QMenu, project: ProjectSession,
                         open_project: Callable[..., object], new_project: Callable[[], object]) -> None:
    """The commands for the whole project, the same in every menu of the application."""
    def fill_recent() -> None:
        recent.clear()
        for path in recent_projects():
            action = recent.addAction(path.stem, lambda path=path: open_project(path))
            action.setToolTip(str(path))
        if recent.isEmpty():
            recent.addAction(tr("No recent projects")).setEnabled(False)

    new = add_command(owner, menu, tr("New project"), new_project, "Ctrl+N",
                      tr("Close this project and start an empty one"))
    add_command(owner, menu, tr("Open project\u2026"), open_project, "Ctrl+O")
    recent = menu.addMenu(tr("Open recent"))
    recent.setToolTipsVisible(True)
    recent.aboutToShow.connect(fill_recent)
    menu.addSeparator()
    save = add_command(owner, menu, tr("Save project"), project.save, "Ctrl+S",
                       tr("Save every study, the system model and all results"))
    save_as = add_command(owner, menu, tr("Save project as\u2026"), project.save_as, "Ctrl+Shift+S")
    _NeedsContent(menu, project, [new, save, save_as])


def _tasks(workspaces: Iterable[WorkspaceWindow]) -> str:
    return " and ".join(task for workspace in workspaces for task in workspace.active_tasks())


def require_idle(parent: QtWidgets.QWidget, workspaces: Iterable[WorkspaceWindow], action: str) -> bool:
    """Whether nothing is computed; otherwise say what *action* has to wait for."""
    tasks = _tasks(workspaces)
    if tasks:
        QtWidgets.QMessageBox.information(
            parent, tr("Still running"), tr("Stop {tasks} or wait for it to finish before {action}.",
                                        tasks=tasks, action=action)
        )
    return not tasks


def may_close(parent: QtWidgets.QWidget, workspaces: Sequence[WorkspaceWindow],
              project: ProjectSession) -> bool:
    """Ask about runs that would be lost and about unsaved changes."""
    tasks = _tasks(workspaces)
    if tasks:
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            parent, tr("Still running"),
            tr("PyLCSS is still computing {tasks}. Stop and close? The results of this run will be lost.",
               tasks=tasks),
            buttons.Yes | buttons.No, buttons.No,
        )
        if answer != buttons.Yes:
            return False
        for workspace in workspaces:
            workspace.stop_tasks()
    return project.confirm_close()


def show_user_guide(parent: QtWidgets.QWidget) -> QtWidgets.QDialog:
    """Open the user guide beside the work, or bring the open one to the front."""
    global _guide
    if _guide is None:
        from pylcss.user_interface.help import HelpWidget

        _guide = _GuideDialog(HelpWidget(), parent.window())
        _guide.destroyed.connect(_forget_guide)
    _guide.show()
    _guide.raise_()
    _guide.activateWindow()
    return _guide


def _forget_guide(*_args) -> None:
    global _guide
    _guide = None


class _GuideDialog(QtWidgets.QDialog):
    def __init__(self, guide: QtWidgets.QWidget, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle(tr("PyLCSS user guide"))
        self.resize(1050, 750)
        self._guide = guide
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(guide)
        self.apply_theme(current_theme())

    def apply_theme(self, theme_name: str) -> None:
        """Called for every open window when the theme changes."""
        self._guide.apply_theme(theme_name)


class WorkspaceWindow(QtWidgets.QMainWindow):
    """A workspace, on its own or as one page of the application window.

    *name* is its part of the project. Every workspace of a window works on the same
    :class:`ProjectSession`; without one it starts its own.
    """

    def __init__(self, name: str, title: str, project: ProjectSession | None = None) -> None:
        super().__init__()
        self.name = name
        self._title = title
        self.setWindowIcon(app_icon())
        self.resize(1600, 900)
        self.project = project if project is not None else ProjectSession(self)
        self.project.changed.connect(self._show_project_name)
        self._show_project_name()
        self._host = None
        self._theme_actions: dict[str, QtGui.QAction] = {}
        self.window_actions: list[QtGui.QAction] = []
        self.host_actions: list[QtGui.QAction] = []

    def picture(self) -> QtGui.QImage | None:
        """The work as it looks now, for the list of recent projects."""
        return None

    # -- menu ------------------------------------------------------------------
    def add_project_commands(self, menu: QtWidgets.QMenu) -> None:
        add_project_commands(self, menu, self.project, self.open_project, self.new_project)

    def add_window_commands(self, menu: QtWidgets.QMenu) -> None:
        """Theme, guide and closing, which the application window has on its rail.

        Only the application window can update PyLCSS, so that command waits for it.
        """
        self.window_actions.append(menu.addSeparator())
        theme_menu = menu.addMenu(tr("Theme"))
        self.window_actions.append(theme_menu.menuAction())
        choice = QtGui.QActionGroup(self)
        for theme_name, label in (("dark", tr("Dark")), ("light", tr("Light"))):
            action = add_command(self, theme_menu, label, lambda name=theme_name: self._set_theme(name))
            action.setCheckable(True)
            choice.addAction(action)
            self._theme_actions[theme_name] = action
        language_menu = menu.addMenu(tr("Language"))
        self.window_actions.append(language_menu.menuAction())
        add_languages(language_menu, self)
        self.window_actions.append(add_command(self, menu, tr("User guide"), lambda: show_user_guide(self), "F1"))
        self.window_actions.append(add_command(self, menu, tr("Close window"), self.close))
        self.host_actions = [
            menu.addSeparator(),
            add_command(self, menu, tr("Check for updates"), lambda: self._host.updates.check_now()),
        ]
        for action in self.host_actions:
            action.setVisible(False)

    def embed(self, host) -> None:
        """Become a page of *host*, which offers the theme, the guide and closing."""
        self._host = host
        self.setWindowFlags(QtCore.Qt.Widget)
        for action in self.window_actions:
            action.setVisible(False)
        for action in self.host_actions:
            action.setVisible(True)

    def neighbours(self) -> list[WorkspaceWindow]:
        """Every workspace that works on the same project, this one included."""
        return [self] if self._host is None else list(self._host.workspaces.values())

    # -- project ---------------------------------------------------------------
    def _show_project_name(self) -> None:
        self.setWindowTitle(f"{self.project.name} - {self._title}" if self.project.name else self._title)

    def new_project(self) -> None:
        if self._host is not None:
            self._host.new_project()
        elif require_idle(self, [self], tr("starting a new project")):
            self.project.new()

    def open_project(self, path: str | Path | None = None) -> None:
        if self._host is not None:
            self._host.open_project(path)
        elif require_idle(self, [self], tr("opening another project")):
            self.project.open(path)

    def project_opened(self) -> None:
        """The project session has filled this workspace with another project."""

    # -- running and closing ---------------------------------------------------
    def active_tasks(self) -> list[str]:
        """What is computed right now, in words for a sentence."""
        return []

    def stop_tasks(self) -> None:
        """Stop everything that :meth:`active_tasks` names."""

    def shut_down(self) -> None:
        """Let go of what does not end with the widgets."""

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not may_close(self, [self], self.project):
            event.ignore()
            return
        prepare_window_close(self)
        super().closeEvent(event)
        self.shut_down()

    # -- theme -----------------------------------------------------------------
    def start_theme(self) -> None:
        """Use the active theme once every widget exists."""
        if is_theme_applied():
            self.apply_theme(current_theme())
        else:
            self._set_theme(current_theme(), persist=False)

    def _set_theme(self, name: str, *, persist: bool = True) -> None:
        theme_name = apply_theme(name, persist=persist)
        app = QtWidgets.QApplication.instance()
        if app is None or self not in app.topLevelWidgets():
            self.apply_theme(theme_name)

    def apply_theme(self, theme_name: str) -> None:
        """Bring everything in line that a style sheet cannot reach."""
        for name, action in self._theme_actions.items():
            action.setChecked(name == str(theme_name).lower())
        for chip in self.findChildren(ProjectChip):
            chip.refresh()
