# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The bar at the top of a workspace: menu, name, search, history and the Run button."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr, tr_n
from pylcss.user_interface.common.language import draw_line, margins, mirrored, open_below
from pylcss.user_interface.common.theme_manager import COLORS, make_primary

from .icons import set_icon
from .project_chip import ProjectChip

__all__ = ["TopBar"]

# Work that ends sooner does not show, so that the bar does not flicker.
_SHOW_PROGRESS_AFTER_MS = 400
_PROGRESS_TEXT_WIDTH = 260


class _TitleButton(QtWidgets.QAbstractButton):
    """Project, open document and its kind; opens the list of documents."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._name = ""
        self._kind = ""
        self._project = ""
        self._menu: QtWidgets.QMenu | None = None
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.clicked.connect(self._open_menu)

    def set_menu(self, menu: QtWidgets.QMenu) -> None:
        self._menu = menu

    def set_title(self, name: str, kind: str = "") -> None:
        self._name, self._kind = name, kind
        self._show_names()

    def set_project(self, name: str) -> None:
        """Name the project that the document belongs to."""
        self._project = name
        self._show_names()

    def _show_names(self) -> None:
        self.setAccessibleName(" ".join(part for part in (self._name, self._kind) if part))
        self.setToolTip(" / ".join(part for part in (self._project, self._name) if part))
        self.updateGeometry()
        self.update()

    def text(self) -> str:
        return self._name

    def _fonts(self) -> tuple[QtGui.QFont, QtGui.QFont]:
        bold = QtGui.QFont(self.font())
        bold.setWeight(QtGui.QFont.DemiBold)
        return bold, QtGui.QFont(self.font())

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        bold, plain = self._fonts()
        width = QtGui.QFontMetrics(bold).horizontalAdvance(self._name) + 40
        if self._kind:
            width += QtGui.QFontMetrics(plain).horizontalAdvance(self._kind) + 8
        width += self._project_width(plain)
        return QtCore.QSize(min(width, 520), 30)

    def _project_width(self, font: QtGui.QFont) -> int:
        return QtGui.QFontMetrics(font).horizontalAdvance(f"{self._project}  /  ") if self._project else 0

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(110, 30)

    def _open_menu(self) -> None:
        if self._menu is not None:
            open_below(self._menu, self, 3)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        colors = COLORS
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        frame = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self.underMouse():
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(colors["bg_input"]))
            painter.drawRoundedRect(frame, 5, 5)
        if self.hasFocus():
            painter.setPen(QtGui.QPen(QtGui.QColor(colors["focus"]), 1.5))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(frame, 5, 5)
        bold, plain = self._fonts()
        x, height = 9, self.height()
        room = self.width() - 9 - 24
        kind_width = QtGui.QFontMetrics(plain).horizontalAdvance(self._kind) + 8 if self._kind else 0
        metrics = QtGui.QFontMetrics(bold)
        # A narrow bar drops the project, then the kind, before it shortens the name.
        project_width = self._project_width(plain)
        if project_width + metrics.horizontalAdvance(self._name) + kind_width > room:
            project_width = 0
        if metrics.horizontalAdvance(self._name) + kind_width > room:
            kind_width = 0
        if project_width:
            painter.setFont(plain)
            painter.setPen(QtGui.QColor(colors["text_dim"]))
            project = f"/  {self._project}" if self.isRightToLeft() else f"{self._project}  /"
            draw_line(painter, mirrored(self, QtCore.QRect(x, 0, project_width, height)), project)
            x += project_width
            room -= project_width
        name = metrics.elidedText(self._name, QtCore.Qt.ElideRight, room - kind_width)
        painter.setFont(bold)
        painter.setPen(QtGui.QColor(colors["text_main"]))
        draw_line(painter, mirrored(self, QtCore.QRect(x, 0, room, height)), name)
        x += metrics.horizontalAdvance(name) + 8
        if kind_width:
            painter.setFont(plain)
            painter.setPen(QtGui.QColor(colors["text_dim"]))
            draw_line(painter, mirrored(self, QtCore.QRect(x, 0, kind_width, height)), self._kind)
            x += kind_width
        if self._menu is not None:
            painter.setPen(QtGui.QPen(QtGui.QColor(colors["text_dim"]), 1.5))
            center = QtCore.QRectF(mirrored(self, QtCore.QRect(x, 0, 12, height + 1))).center()
            painter.drawPolyline([center + QtCore.QPointF(*p) for p in ((-3.5, -1.7), (0, 1.8), (3.5, -1.7))])


class _SearchButton(QtWidgets.QPushButton):
    """Looks like a search field and opens the command palette."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SearchButton")
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setAccessibleName(tr("Find a command or setting"))
        self.setToolTip(tr("Find a command or setting (Ctrl+K)"))
        self.setMinimumWidth(40)
        self.setMaximumWidth(300)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(300, 30)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)
        colors = COLORS
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        dim = QtGui.QColor(colors["text_dim"])
        painter.setPen(QtGui.QPen(dim, 1.5))
        middle = self.height() / 2
        lens = QtCore.QPointF(self.width() - 20 if self.isRightToLeft() else 17, middle - 1)
        painter.drawEllipse(lens, 4.3, 4.3)
        painter.drawLine(lens + QtCore.QPointF(3.3, 3.3), lens + QtCore.QPointF(6.2, 6.2))
        metrics = self.fontMetrics()
        keys = metrics.horizontalAdvance(tr("Ctrl K"))
        room = self.width() - 32 - 10
        if room > keys + 90:
            painter.drawText(mirrored(self, self.rect().adjusted(0, 0, -11, 0)),
                             int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter), tr("Ctrl K"))
            room -= keys + 12
        if room > 40:
            text = metrics.elidedText(tr("Find a command or setting"), QtCore.Qt.ElideRight, room)
            painter.drawText(mirrored(self, QtCore.QRect(32, 0, room, self.height())),
                             int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter), text)


class TopBar(QtWidgets.QWidget):
    """One row that every workspace shares; the workspace fills in its actions."""

    search_requested = QtCore.Signal()
    attention_clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setFixedHeight(46)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(margins(8, 0, 12, 0))
        row.setSpacing(6)

        self.menu = QtWidgets.QMenu(self)
        self.menu.setToolTipsVisible(True)
        self.menu_button = QtWidgets.QToolButton()
        self.menu_button.setAccessibleName(tr("Main menu"))
        self.menu_button.setToolTip(tr("Main menu"))
        self.menu_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.menu_button.setMenu(self.menu)
        self.menu_button.setFocusPolicy(QtCore.Qt.TabFocus)
        self.menu_button.setIconSize(QtCore.QSize(18, 18))
        set_icon(self.menu_button, "ph.list")
        row.addWidget(self.menu_button)

        self.title = _TitleButton()
        row.addWidget(self.title)
        self.project_chip = ProjectChip()
        row.addWidget(self.project_chip)
        row.addStretch(1)

        self.search = _SearchButton()
        self.search.clicked.connect(self.search_requested)
        row.addWidget(self.search, 2)
        row.addStretch(1)

        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setObjectName("TopBarProgress")
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(110)
        self.progress_label.hide()
        self.progress_bar.hide()
        self._show_soon = QtCore.QTimer(self)
        self._show_soon.setSingleShot(True)
        self._show_soon.setInterval(_SHOW_PROGRESS_AFTER_MS)
        self._show_soon.timeout.connect(self._show_progress)
        row.addWidget(self.progress_label)
        row.addWidget(self.progress_bar)

        self.attention = QtWidgets.QPushButton()
        self.attention.setObjectName("AttentionChip")
        self.attention.setFocusPolicy(QtCore.Qt.TabFocus)
        self.attention.setCursor(QtCore.Qt.PointingHandCursor)
        self.attention.clicked.connect(self.attention_clicked)
        self.attention.hide()
        row.addWidget(self.attention)

        self.undo_button = QtWidgets.QToolButton()
        self.redo_button = QtWidgets.QToolButton()
        for button in (self.undo_button, self.redo_button):
            button.setIconSize(QtCore.QSize(17, 17))
            row.addWidget(button)
        row.addSpacing(4)

        self.stop_button = QtWidgets.QPushButton(tr("Stop"))
        self.stop_button.hide()
        row.addWidget(self.stop_button)
        self.run_button = make_primary(QtWidgets.QPushButton(tr("Run")))
        self.run_button.setObjectName("RunButton")
        row.addWidget(self.run_button)

        self._run_action: QtGui.QAction | None = None
        self._stop_action: QtGui.QAction | None = None
        self._run_menu: QtWidgets.QMenu | None = None

    def follow_project(self, project) -> None:
        """Name *project* and say whether it is saved."""
        self.project_chip.follow(project)
        project.changed.connect(lambda: self.title.set_project(project.name))
        self.title.set_project(project.name)

    def show_run(self, visible: bool) -> None:
        """Hide what only a page with something to run or to undo needs."""
        for button in (self.undo_button, self.redo_button, self.run_button):
            button.setVisible(visible)

    def set_history_actions(self, undo: QtGui.QAction, redo: QtGui.QAction) -> None:
        redo.setShortcuts([redo.shortcut(), QtGui.QKeySequence("Ctrl+Shift+Z")])
        for button, action in ((self.undo_button, undo), (self.redo_button, redo)):
            action.setToolTip(f"{action.text()} ({action.shortcut().toString(QtGui.QKeySequence.NativeText)})")
            button.setDefaultAction(action)
            button.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
            button.setAccessibleName(action.text())

    def set_run_actions(self, run: QtGui.QAction, stop: QtGui.QAction) -> None:
        """Let the Run and Stop buttons follow *run* and *stop*."""
        for old, button in ((self._run_action, self.run_button), (self._stop_action, self.stop_button)):
            if old is not None:
                old.changed.disconnect(self._sync_run)
                button.clicked.disconnect(old.trigger)
        self._run_action, self._stop_action = run, stop
        self.run_button.clicked.connect(run.trigger)
        self.stop_button.clicked.connect(stop.trigger)
        run.changed.connect(self._sync_run)
        stop.changed.connect(self._sync_run)
        self._sync_run()

    def set_run_menu(self, menu: QtWidgets.QMenu | None) -> None:
        """Mark a Run button that asks with *menu* what to run."""
        if menu is self._run_menu:
            return
        self._run_menu = menu
        # The arrow stands behind the text, as in every button that opens a list.
        behind = QtCore.Qt.LeftToRight if self.isRightToLeft() else QtCore.Qt.RightToLeft
        self.run_button.setLayoutDirection(QtCore.Qt.LayoutDirectionAuto if menu is None else behind)
        set_icon(self.run_button, "" if menu is None else "ph.caret-down", "on_primary")

    def open_run_menu(self) -> None:
        """List what can run, below the Run button."""
        menu = self._run_menu
        if menu is None:
            return
        button = self.run_button
        # It ends where the button ends, at the edge of the window.
        x = 0 if self.isRightToLeft() else button.width() - menu.sizeHint().width()
        menu.popup(button.mapToGlobal(QtCore.QPoint(x, button.height() + 4)))
        menu.setActiveAction(menu.actions()[0])

    def _sync_run(self) -> None:
        run, stop = self._run_action, self._stop_action
        if run is None or stop is None:
            return
        for button, action in ((self.run_button, run), (self.stop_button, stop)):
            button.setText(action.text())
            button.setEnabled(action.isEnabled())
            keys = action.shortcut().toString(QtGui.QKeySequence.NativeText)
            tip = action.statusTip() or action.text()
            button.setToolTip(f"{tip} ({keys})" if keys else tip)
        # Run and Stop take turns, so there is one button to look for. Work in the
        # background, during which a run can start, offers Stop once it takes long.
        in_background = run.isEnabled()
        self.stop_button.setVisible(
            stop.isEnabled() and (not in_background or not self.progress_bar.isHidden())
        )
        self.run_button.setVisible(run.isVisible() and (in_background or not stop.isEnabled()))

    def set_attention(self, count: int, detail: str = "") -> None:
        """Say how many things still keep the work from running."""
        self.attention.setVisible(count > 0)
        if count:
            self.attention.setText(tr_n("{count} thing to fix", "{count} things to fix", count))
            self.attention.setToolTip(detail)

    def set_progress(self, text: str, value: int | None = None, maximum: int | None = None) -> None:
        label = self.progress_label
        metrics = label.fontMetrics()
        shown = metrics.elidedText(text, QtCore.Qt.ElideRight, _PROGRESS_TEXT_WIDTH)
        # It only grows during a run, or the search beside it would move with every text.
        label.setMinimumWidth(max(label.minimumWidth(), metrics.horizontalAdvance(shown) + 2))
        label.setText(shown)
        label.setToolTip(text)
        if maximum is None or int(maximum) <= 0:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, int(maximum))
            self.progress_bar.setValue(max(0, min(int(value or 0), int(maximum))))
        if self.progress_bar.isHidden() and not self._show_soon.isActive():
            self._show_soon.start()

    def _show_progress(self) -> None:
        self.progress_label.show()
        self.progress_bar.show()
        self._sync_run()

    def clear_progress(self) -> None:
        self._show_soon.stop()
        self.progress_label.setMinimumWidth(0)
        self.progress_label.hide()
        self.progress_bar.hide()
        self._sync_run()
