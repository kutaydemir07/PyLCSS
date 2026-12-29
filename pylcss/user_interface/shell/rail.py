# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The narrow column at the far left that switches between the pages of the window."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_message

from .icons import set_icon

__all__ = ["Rail"]

_WIDTH = 66


class Rail(QtWidgets.QWidget):
    """Pages at the top, of which one is open, and commands at the bottom."""

    page_requested = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Rail")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setAccessibleName(tr("Workspaces"))
        self.setFixedWidth(_WIDTH)
        self._pages: dict[str, QtWidgets.QToolButton] = {}
        self._group = QtWidgets.QButtonGroup(self)
        self._column = QtWidgets.QVBoxLayout(self)
        self._column.setContentsMargins(4, 6, 4, 8)
        self._column.setSpacing(4)
        self._column.addStretch(1)

    def _button(self, text: str, icon: str, tip: str) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        button.setCursor(QtCore.Qt.PointingHandCursor)
        button.setIconSize(QtCore.QSize(20, 20))
        button.setText(text)
        button.setToolTip(tip)
        button.setAccessibleName(tip or text)
        set_icon(button, icon)
        return button

    def add_page(self, name: str, text: str, icon: str, tip: str = "", keys: str = "") -> None:
        button = self._button(text, icon, tip)
        button.setCheckable(True)
        if keys:
            button.setShortcut(keys)
            button.setToolTip(f"{tip} ({keys})")
        button.clicked.connect(lambda _checked=False: self.page_requested.emit(name))
        self._group.addButton(button)
        self._column.insertWidget(len(self._pages), button)
        self._pages[name] = button

    def add_command(self, text: str, icon: str, tip: str, slot) -> QtWidgets.QToolButton:
        button = self._button(text, icon, tip)
        button.clicked.connect(lambda _checked=False: slot())
        self._column.addWidget(button)
        return button

    def add_menu(self, text: str, icon: str, tip: str) -> QtWidgets.QToolButton:
        button = self._button(text, icon, tip)
        button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        button.setMenu(QtWidgets.QMenu(button))
        self._column.addWidget(button)
        return button

    def disable_page(self, name: str, reason: str) -> None:
        self._pages[name].setEnabled(False)
        self._pages[name].setToolTip(tr_message(reason))

    def set_current(self, name: str) -> None:
        self._pages[name].setChecked(True)
