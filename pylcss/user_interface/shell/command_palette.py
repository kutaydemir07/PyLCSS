# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Search over the commands, steps and settings of a workspace (Ctrl+K)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS

__all__ = ["Command", "CommandPalette", "add_heading", "menu_commands", "panel_commands"]


@dataclass(frozen=True)
class Command:
    """One thing the palette can do."""

    title: str
    where: str
    run: Callable[[], object]
    keys: str = ""


def add_heading(menu: QtWidgets.QMenu, title: str) -> None:
    """A line in *menu* that names the actions after it; styles draw no text for a section of Qt."""
    heading = menu.addAction(title)
    heading.setEnabled(False)
    heading.setProperty("heading", True)


def menu_commands(menu: QtWidgets.QMenu, where: str = "") -> Iterator[Command]:
    """The enabled actions of *menu* and of its submenus."""
    menu.aboutToShow.emit()  # brings what it offers up to date
    around = where
    for action in menu.actions():
        if action.isSeparator() or not action.isVisible():
            continue
        title = action.text().replace("&", "")
        if action.property("heading"):
            where = f"{around} \u203a {title}" if around else title
            continue
        submenu = action.menu()
        if submenu is not None:
            yield from menu_commands(submenu, f"{where} \u203a {title}" if where else title)
        elif action.isEnabled() and title:
            yield Command(title, where, action.trigger,
                          action.shortcut().toString(QtGui.QKeySequence.NativeText))


def panel_commands(panel: QtWidgets.QWidget, where: str, open_panel: Callable[[], object]) -> Iterator[Command]:
    """The named fields and the buttons of a settings panel or a page.

    A field is shown and takes the focus; a button is pressed.
    """
    for form in panel.findChildren(QtWidgets.QFormLayout):
        for row in range(form.rowCount()):
            label = form.itemAt(row, QtWidgets.QFormLayout.LabelRole)
            item = form.itemAt(row, QtWidgets.QFormLayout.FieldRole)
            field = item.widget() if item is not None else None
            title = label.widget() if label is not None else None
            if field is None and item is not None and item.layout() is not None:
                field = next((item.layout().itemAt(i).widget() for i in range(item.layout().count())
                              if item.layout().itemAt(i).widget() is not None), None)
            if isinstance(title, QtWidgets.QLabel) and title.text() and field is not None and not field.isHidden():
                yield Command(title.text(), where, lambda f=field: (open_panel(), reveal(f)))
    for button in panel.findChildren(QtWidgets.QAbstractButton):
        text = (button.accessibleName() or button.text()).replace("&", "").strip()
        named = isinstance(button, (QtWidgets.QPushButton, QtWidgets.QCheckBox)) and len(text) > 1
        if not named or button.isHidden() or button.objectName() == "SectionHeader":
            continue
        if isinstance(button, QtWidgets.QCheckBox):
            yield Command(text, where, lambda b=button: (open_panel(), reveal(b)))
        elif button.isEnabled() and button.menu() is None:
            yield Command(text, where, lambda b=button: (open_panel(), _open_around(b), b.click()))


def _open_around(widget: QtWidgets.QWidget) -> None:
    """Open the sections and the tabs that hide *widget*."""
    outer = widget.parentWidget()
    while outer is not None and not outer.isWindow():
        expand = getattr(outer, "set_expanded", None)
        if callable(expand):
            expand(True)
        if isinstance(outer, QtWidgets.QTabWidget):
            outer.setCurrentWidget(next(page for page in map(outer.widget, range(outer.count()))
                                        if page is widget or page.isAncestorOf(widget)))
        outer = outer.parentWidget()


def reveal(field: QtWidgets.QWidget) -> None:
    """Open what hides *field*, scroll to it and give it the focus."""
    _open_around(field)

    def show() -> None:
        area = field.parentWidget()
        while area is not None:
            if isinstance(area, QtWidgets.QScrollArea):
                area.ensureWidgetVisible(field)
            area = area.parentWidget()
        field.setFocus(QtCore.Qt.ShortcutFocusReason)

    QtCore.QTimer.singleShot(0, field, show)  # after the opened sections have their place


def rank(command: Command, words: list[str]) -> int | None:
    """Lower is better; None if a word is missing."""
    title = command.title.lower()
    everything = f"{title} {command.where.lower()}"
    if not all(word in everything for word in words):
        return None
    phrase = " ".join(words)
    if title.startswith(phrase):
        return 0
    if all(any(part.startswith(word) for part in title.split()) for word in words):
        return 1
    return 2 if all(word in title for word in words) else 3


class _CommandDelegate(QtWidgets.QStyledItemDelegate):
    def sizeHint(self, option, _index) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(200, QtGui.QFontMetrics(option.font).height() + 16)

    def paint(self, painter, option, index) -> None:
        colors = COLORS
        command: Command = index.data(QtCore.Qt.UserRole)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if option.state & QtWidgets.QStyle.State_Selected:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(colors["selected"]))
            painter.drawRoundedRect(QtCore.QRectF(option.rect).adjusted(6, 1, -6, -1), 5, 5)
        rect = option.rect.adjusted(18, 0, -18, 0)
        metrics = QtGui.QFontMetrics(option.font)
        right = command.keys or command.where
        painter.setFont(option.font)
        painter.setPen(QtGui.QColor(colors["text_dim"]))
        # The advance of the font is a little less than what eliding measures.
        right_width = min(metrics.horizontalAdvance(right) + 4, rect.width() // 2)
        painter.drawText(rect, int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter),
                         metrics.elidedText(right, QtCore.Qt.ElideLeft, right_width))
        painter.setPen(QtGui.QColor(colors["text_main"]))
        painter.drawText(rect, int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter),
                         metrics.elidedText(command.title, QtCore.Qt.ElideRight,
                                            rect.width() - right_width - 16))
        painter.restore()


class CommandPalette(QtWidgets.QDialog):
    """A field and the matching commands; Enter runs the selected one.

    The commands of the application window follow those of *parent*, which is on one of its pages.
    """

    _MOST_SHOWN = 60
    _ROWS_IN_VIEW = 12

    def __init__(self, commands: Iterable[Command], parent: QtWidgets.QWidget) -> None:
        super().__init__(parent, QtCore.Qt.Popup | QtCore.Qt.FramelessWindowHint)
        self.setObjectName("CommandPalette")
        self.setWindowTitle(tr("Find a command or setting"))
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self._commands = list(commands)
        window = parent.window()
        if window is not parent and hasattr(window, "commands"):
            self._commands += window.commands()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        self.field = QtWidgets.QLineEdit()
        self.field.setObjectName("PaletteField")
        self.field.setPlaceholderText(tr("Find a command or setting"))
        self.field.setAccessibleName(tr("Find a command or setting"))
        self.field.textChanged.connect(self._filter)
        self.field.installEventFilter(self)
        layout.addWidget(self.field)
        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("PaletteList")
        self.list.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setItemDelegate(_CommandDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.itemEntered.connect(self.list.setCurrentItem)
        self.list.itemClicked.connect(lambda _item: self._run())
        layout.addWidget(self.list, 1)
        self.empty = QtWidgets.QLabel(tr("No match. Try another word."))
        self.empty.setAlignment(QtCore.Qt.AlignCenter)
        self.empty.setObjectName("PaletteEmpty")
        layout.addWidget(self.empty, 1)
        self._filter("")

    def show_below(self, anchor: QtWidgets.QWidget) -> None:
        width = max(460, anchor.width() + 140)
        self.setFixedWidth(width)
        self._fit_height()
        center = anchor.mapToGlobal(QtCore.QPoint(anchor.width() // 2, 0))
        x, y = center.x() - width // 2, center.y()
        screen = self.screen().availableGeometry()
        self.move(max(screen.left() + 8, min(x, screen.right() - width - 8)), y)
        self.show()
        self.field.setFocus()

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        found = []
        for order, command in enumerate(self._commands):
            place = rank(command, words) if words else 0
            if place is not None:
                found.append((place, order, command))
        found.sort(key=lambda entry: entry[:2])
        self.list.clear()
        for _place, _order, command in found[: self._MOST_SHOWN]:
            item = QtWidgets.QListWidgetItem(command.title)
            item.setData(QtCore.Qt.UserRole, command)
            item.setData(QtCore.Qt.AccessibleDescriptionRole, command.where)
            self.list.addItem(item)
        if found:
            self.list.setCurrentRow(0)
        self.list.setVisible(bool(found))
        self.empty.setVisible(not found)
        self._fit_height()

    def _fit_height(self) -> None:
        """Be as tall as the matches, up to a height that fits every screen."""
        rows = min(self.list.count(), self._ROWS_IN_VIEW)
        self.list.setFixedHeight(rows * self.list.sizeHintForRow(0) + 12 if rows else 0)
        self.empty.setFixedHeight(68)
        self.layout().activate()
        self.resize(self.width(), self.layout().minimumSize().height())

    def _run(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        command = item.data(QtCore.Qt.UserRole)
        self.close()
        # The palette closes first, so that a dialog of the command gets the focus.
        QtCore.QTimer.singleShot(0, command.run)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self.field and event.type() == QtCore.QEvent.KeyPress:
            key = event.key()
            if key in (QtCore.Qt.Key_Down, QtCore.Qt.Key_Up,
                       QtCore.Qt.Key_PageDown, QtCore.Qt.Key_PageUp):
                QtWidgets.QApplication.sendEvent(self.list, event)
                return True
            if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self._run()
                return True
        return super().eventFilter(watched, event)
