# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The first page: start a study, go on with a project, or open an example."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.language import draw_line, margins
from pylcss.user_interface.common.ui_kit import TwoLineButton, field_hint
from pylcss.user_interface.example_browser import bundled_examples, choose_bundled_example
from pylcss.user_interface.recent_projects import PICTURE_SIZE, recent_projects, saved_picture
from pylcss.user_interface.shell import Command, CommandPalette, TopBar, menu_commands, refresh_icons
from pylcss.user_interface.study_kinds import STUDY_GROUPS, StudyKind
from pylcss.user_interface.workspace_window import add_command, add_project_commands

__all__ = ["EXAMPLE_KINDS", "HomePage"]

_SYSTEM_MODEL = StudyKind("system", tr("System model"), tr("System model"),
                          tr("Connected functions for solution spaces, sensitivity analysis and optimization."))
_NEW = (*STUDY_GROUPS, ("MDAO", (_SYSTEM_MODEL,)))
EXAMPLE_KINDS = {"cae": "design", "mdao": "modeling"}
_EXAMPLES_SHOWN = 3
_RECENT_SHOWN = 4
_CARD_COLUMNS = 2
_NOT_INSTALLED = tr("Not installed. Run the PyLCSS setup again to add it.")


class _ElidedLabel(QtWidgets.QLabel):
    """One line that ends in an ellipsis where the card is too narrow."""

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QtGui.QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideMiddle, self.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        draw_line(painter, self.rect(), text)


class _Picture(QtWidgets.QWidget):
    """The picture of a project over the full width, or a plain area without one."""

    def __init__(self, picture: QtGui.QPixmap | None) -> None:
        super().__init__()
        self.setObjectName("ProjectPicture")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._picture = picture
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.setFixedHeight(round(self.width() * PICTURE_SIZE.height() / PICTURE_SIZE.width()))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)
        if self._picture is not None:
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            painter.drawPixmap(self.rect(), self._picture)


class ProjectCard(QtWidgets.QPushButton):
    """A recent project: how it was left, its name and its folder."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.setObjectName("ProjectCard")
        self.setAccessibleName(path.stem)
        self.setAccessibleDescription(str(path.parent))
        self.setToolTip(str(path))
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 9)
        layout.setSpacing(1)
        layout.addWidget(_Picture(saved_picture(path)))
        layout.addSpacing(7)
        texts = QtWidgets.QVBoxLayout()
        texts.setContentsMargins(11, 0, 11, 0)
        texts.setSpacing(1)
        layout.addLayout(texts)
        for text, name in ((path.stem, "ButtonTitle"), (str(path.parent), "FieldHint")):
            label = _ElidedLabel(text)
            label.setObjectName(name)
            label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            texts.addWidget(label)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(200, self.layout().sizeHint().height())

    minimumSizeHint = sizeHint


class HomePage(QtWidgets.QWidget):
    """Everything that can be opened. *host* is the application window."""

    def __init__(self, host, available: Collection[str]) -> None:
        super().__init__()
        self._host = host
        self._available = set(available)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.top_bar = TopBar()
        self.top_bar.show_run(False)
        self.top_bar.follow_project(host.project)
        self.top_bar.search_requested.connect(self.open_command_palette)
        outer.addWidget(self.top_bar)
        outer.addWidget(self._build_page(), 1)

        menu = self.top_bar.menu
        add_project_commands(self, menu, host.project, host.open_project, host.new_project)
        menu.addSeparator()
        add_command(self, menu, tr("Examples\u2026"), self.choose_example)
        menu.addSeparator()
        add_command(self, menu, tr("Check for updates"), host.updates.check_now)
        add_command(self, menu, tr("Exit"), host.close)
        find = QtGui.QAction(tr("Find a command or setting"), self)
        find.setShortcut("Ctrl+K")
        find.triggered.connect(lambda _checked=False: self.open_command_palette())
        self.addAction(find)
        host.project.changed.connect(self._show_project)
        self._show_project()

    # -- layout ----------------------------------------------------------------
    def _build_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        page.setObjectName("StartPanel")
        centred = QtWidgets.QHBoxLayout(page)
        centred.setContentsMargins(32, 40, 32, 32)
        centred.addStretch(1)
        columns = QtWidgets.QWidget()
        columns.setMaximumWidth(1120)
        row = QtWidgets.QHBoxLayout(columns)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(48)
        row.addLayout(self._build_new(), 5)
        row.addLayout(self._build_open(), 6)
        centred.addWidget(columns, 30)
        centred.addStretch(1)
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        area.setWidget(page)
        return area

    @staticmethod
    def _heading(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setObjectName("StartTitle")
        label.setContentsMargins(margins(12, 0, 0, 0))
        return label

    def _build_new(self) -> QtWidgets.QVBoxLayout:
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(4)
        column.addWidget(self._heading(tr("New study")))
        self.new_hint = QtWidgets.QLabel()
        self.new_hint.setObjectName("FieldHint")
        self.new_hint.setContentsMargins(margins(12, 0, 0, 0))
        column.addWidget(self.new_hint)
        column.addSpacing(4)
        self.new_buttons: dict[str, TwoLineButton] = {}
        for title, kinds in _NEW:
            group = field_hint(title)
            group.setContentsMargins(12, 12, 0, 0)
            column.addWidget(group)
            for kind in kinds:
                installed = ("mdao" if kind is _SYSTEM_MODEL else "cae") in self._available
                button = TwoLineButton(kind.short, "" if installed else _NOT_INSTALLED)
                button.setToolTip(kind.tip if installed else "")
                button.setEnabled(installed)
                button.clicked.connect(lambda _checked=False, key=kind.key: self.start(key))
                column.addWidget(button)
                self.new_buttons[kind.key] = button
        column.addStretch(1)
        return column

    def _build_open(self) -> QtWidgets.QVBoxLayout:
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(4)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(self._heading(tr("Recent projects")))
        head.addStretch(1)
        self.open_button = QtWidgets.QPushButton(tr("Open project\u2026"))
        self.open_button.setFocusPolicy(QtCore.Qt.TabFocus)
        self.open_button.clicked.connect(lambda _checked=False: self._host.open_project())
        head.addWidget(self.open_button)
        column.addLayout(head)
        column.addSpacing(8)
        self._recent = QtWidgets.QGridLayout()
        self._recent.setContentsMargins(margins(12, 0, 0, 0))
        self._recent.setSpacing(12)
        for index in range(_CARD_COLUMNS):
            self._recent.setColumnStretch(index, 1)
        column.addLayout(self._recent)
        self.no_recent = QtWidgets.QLabel(tr("Projects that you save or open are listed here."))
        self.no_recent.setObjectName("FieldHint")
        self.no_recent.setContentsMargins(margins(12, 0, 0, 0))
        column.addWidget(self.no_recent)

        column.addSpacing(28)
        column.addWidget(self._heading(tr("Examples")))
        column.addSpacing(4)
        for workspace, example in self._examples():
            button = TwoLineButton(tr_message(example.title), example.analysis)
            button.clicked.connect(lambda _checked=False, workspace=workspace, path=example.path:
                                   self._host.open_example(workspace, path))
            column.addWidget(button)
        everything = QtWidgets.QPushButton(tr("All examples\u2026"))
        everything.setFocusPolicy(QtCore.Qt.TabFocus)
        everything.clicked.connect(lambda _checked=False: self.choose_example())
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(margins(12, 6, 0, 0))
        row.addWidget(everything)
        row.addStretch(1)
        column.addLayout(row)
        column.addStretch(1)
        return column

    def _examples(self) -> Iterator[tuple[str, object]]:
        """A few examples, each with another kind of analysis."""
        for workspace, count in (("cae", _EXAMPLES_SHOWN - 1), ("mdao", 1)):
            if workspace not in self._available:
                continue
            seen: set[str] = set()
            for example in bundled_examples(EXAMPLE_KINDS[workspace]):
                if example.analysis not in seen and len(seen) < count:
                    seen.add(example.analysis)
                    yield workspace, example

    # -- content ---------------------------------------------------------------
    def refresh_recent(self) -> None:
        while self._recent.count():
            card = self._recent.takeAt(0).widget()
            card.hide()
            card.deleteLater()
        paths = recent_projects()[:_RECENT_SHOWN]
        for index, path in enumerate(paths):
            card = ProjectCard(path)
            card.clicked.connect(lambda _checked=False, path=path: self._host.open_project(path))
            self._recent.addWidget(card, *divmod(index, _CARD_COLUMNS))
        self.no_recent.setVisible(not paths)

    def apply_theme(self, _theme_name: str) -> None:
        refresh_icons(self)
        self.top_bar.project_chip.refresh()

    def _show_project(self) -> None:
        project = self._host.project
        self.top_bar.title.set_title(project.name or "PyLCSS")
        self.top_bar.title.set_project("")
        self.new_hint.setText(tr("Added to {name}", name=project.name) if project.name else tr("Added to the open project"))
        self.new_hint.setVisible(bool(project.status()))

    # -- commands --------------------------------------------------------------
    def start(self, kind: str) -> None:
        """Open the workspace of a new study or of the system model."""
        if kind == "system":
            self._host.open_page("mdao")
        else:
            self._host.open_page("cae", lambda workspace: workspace.new_study(kind))

    def choose_example(self) -> None:
        kinds = [EXAMPLE_KINDS[name] for name in EXAMPLE_KINDS if name in self._available]
        path = choose_bundled_example(kinds[0] if len(kinds) == 1 else "all", self)
        if path is not None:
            workspace = "mdao" if _is_system_model(path) else "cae"
            self._host.open_example(workspace, path)

    def open_command_palette(self) -> None:
        CommandPalette(self.commands(), self).show_below(self.top_bar.search)

    def commands(self) -> Iterator[Command]:
        for title, kinds in _NEW:
            for kind in kinds:
                if self.new_buttons[kind.key].isEnabled():
                    yield Command(kind.short, f"{tr('New study')} \u203a {title}", lambda key=kind.key: self.start(key))
        yield from menu_commands(self.top_bar.menu)


def _is_system_model(path: Path) -> bool:
    return path in {example.path for example in bundled_examples("modeling")}
