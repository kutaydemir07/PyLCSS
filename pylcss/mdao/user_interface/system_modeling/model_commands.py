# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The commands of the model page: its tool row, its shortcuts and its context menu."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr

from .nodes import CustomBlockNode, InputNode, IntermediateNode, OutputNode

__all__ = ["ModelCommands"]

_KEYS = QtGui.QKeySequence


class ModelCommands(QtCore.QObject):
    """Every command as an action, which menus and buttons share."""

    def __init__(self, page: Any, canvas: QtWidgets.QWidget) -> None:
        super().__init__(page)
        self._page, self._canvas = page, canvas
        self.undo = self._action(tr("Undo"), page.undo)
        self.redo = self._action(tr("Redo"), page.redo)
        self.cut = self._action(tr("Cut"), page.cut, keys=_KEYS.Cut)
        self.copy = self._action(tr("Copy"), page.copy, keys=_KEYS.Copy)
        self.paste = self._action(tr("Paste"), page.paste, keys=_KEYS.Paste)
        self.delete = self._action(
            tr("Delete"), page.delete_current, tr("Delete the selected blocks"), keys=_KEYS.Delete)
        self.select_all = self._action(tr("Select all"), page.select_all, keys=_KEYS.SelectAll)
        self.add_input = self._action(
            tr("+ Design variable"), page.add_input_node, tr("A value to choose, with a unit and a range"),
            command=tr("Add design variable"))
        self.add_function = self._action(
            tr("+ Function"), page.add_function_node, tr("Python code or a CAE study"),
            command=tr("Add function"))
        self.add_output = self._action(
            tr("+ Quantity of interest"), page.add_output_node, tr("A result to limit, minimize or maximize"),
            command=tr("Add quantity of interest"))
        self.add_intermediate = self._action(
            tr("+ Intermediate variable"), page.add_intermediate_node, tr("Pass a value on under a name of its own"),
            command=tr("Add intermediate variable"))
        self.tidy_up = self._action(tr("Tidy up"), page.tidy_up, tr("Arrange the blocks in the order of the calculation"))
        self.fit = self._action(tr("Fit"), page.fit_to_view, tr("Show every block (F)"), keys="F")
        self.as_blocks = self._action(tr("Show model as blocks"), lambda: page.show_as_text(False))
        self.as_text = self._action(tr("Show model as text"), lambda: page.show_as_text(True))
        self.follow_view(as_text=False)

    @property
    def adding(self) -> tuple[QtGui.QAction, ...]:
        """The commands that add a block."""
        return self.add_input, self.add_function, self.add_output, self.add_intermediate

    def _action(self, text: str, slot: Callable[[], None], tip: str = "", *, keys: Any = None,
                command: str = "") -> QtGui.QAction:
        """``command`` is the text where there is no tool row around it that explains it."""
        action = QtGui.QAction(text, self)
        action.triggered.connect(lambda _checked=False: slot())
        action.setToolTip(tip or text)
        action.setProperty("command", command or text)
        if keys is not None:
            action.setShortcut(keys)
            action.setShortcutContext(QtCore.Qt.WidgetWithChildrenShortcut)
            self._canvas.addAction(action)
        return action

    def follow_view(self, *, as_text: bool) -> None:
        """Offer what the shown view can do."""
        for action in (self.tidy_up, self.fit, self.as_text):
            action.setVisible(not as_text)
        self.as_blocks.setVisible(as_text)

    def buttons(self, *actions: QtGui.QAction) -> QtWidgets.QFrame:
        """Commands side by side, as long as the shown view offers them."""
        tools = QtWidgets.QFrame()
        tools.setObjectName("ToolRow")
        inner = QtWidgets.QHBoxLayout(tools)
        inner.setContentsMargins(5, 4, 5, 4)
        inner.setSpacing(2)
        for action in actions:
            button = QtWidgets.QToolButton()
            button.setDefaultAction(action)
            inner.addWidget(button)
        actions[0].visibleChanged.connect(lambda: tools.setVisible(actions[0].isVisible()))
        return tools

    def tool_row(self) -> QtWidgets.QWidget:
        """The buttons that add a block, below the model."""
        row = QtWidgets.QWidget()
        outer = QtWidgets.QHBoxLayout(row)
        outer.setContentsMargins(10, 4, 10, 10)
        outer.addStretch(1)
        outer.addWidget(self.buttons(*self.adding))
        outer.addStretch(1)
        return row

    def fill_context_menu(self, graph: Any) -> None:
        """Offer the commands on a right click too."""
        menu = graph.context_menu()
        if getattr(menu, "_commands_added", False):
            return
        menu._commands_added = True
        menu.qmenu.setStyleSheet("")  # the menu of the library is dark in every theme
        for action in menu.qmenu.actions():
            if action.text() in ("&Undo", "&Redo"):  # the names that NodeGraphQt gives them
                menu.qmenu.removeAction(action)
        for text, node_class, keys in (
            (tr("Add design variable"), InputNode, "Shift+D"),
            (tr("Add function"), CustomBlockNode, "Shift+F"),
            (tr("Add quantity of interest"), OutputNode, "Shift+Q"),
            (tr("Add intermediate variable"), IntermediateNode, "Shift+V"),
        ):
            menu.add_command(text, lambda _graph, node_class=node_class: self._page.add_block(node_class), keys)
        menu.add_separator()
        for action in (self.cut, self.copy, self.paste, self.delete, self.select_all):
            menu.qmenu.addAction(action)
        menu.add_separator()
        menu.qmenu.addAction(self.tidy_up)
        menu.qmenu.addAction(self.fit)
