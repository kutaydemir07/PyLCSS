# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Says in the top bar whether the project is saved, and lists what is not."""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import make_primary

from .icons import shell_icon

__all__ = ["ProjectChip"]

_WORKSPACE_TITLES = {"cae": "CAE", "mdao": "MDAO"}
# State of a study or an analysis: text, icon and color.
_STATES = {
    "saved": (tr("Saved"), "ph.check-circle", "success"),
    "unsaved": (tr("Not saved"), "ph.circle-fill", "warn_text"),
}


def _state_icon(state: str) -> QtGui.QIcon:
    _text, icon, role = _STATES[state]
    return shell_icon(icon, role)


class ProjectChip(QtWidgets.QPushButton):
    """"Saved" or "Not saved"; a click lists every study and analysis of the project."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ProjectChip")
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setIconSize(QtCore.QSize(13, 13))
        self.clicked.connect(self.show_list)
        self._project = None
        self._state = ""
        # Several changes in a row, as while loading, are shown once.
        self._refresh_soon = QtCore.QTimer(self)
        self._refresh_soon.setSingleShot(True)
        self._refresh_soon.timeout.connect(self.refresh)
        self.hide()

    def follow(self, project) -> None:
        self._project = project
        project.changed.connect(self._refresh_soon.start)
        self.refresh()

    def refresh(self) -> None:
        """Show the state again; also needed after a change of the theme."""
        project = self._project
        if project is None:
            return
        self._state = "unsaved" if project.is_modified() else "saved"
        text = _STATES[self._state][0]
        self.setText(text)
        self.setIcon(_state_icon(self._state))
        self.setProperty("state", self._state)
        self.style().unpolish(self)
        self.style().polish(self)
        name = project.name or tr("This project")
        self.setToolTip(
            tr("{name} has changes or results that are not saved", name=name) if self._state == "unsaved"
            else tr("{name} is saved with its results", name=name)
        )
        self.setAccessibleName(f"{text}. {self.toolTip()}")
        self.setVisible(self._state == "unsaved" or bool(project.status()))

    def show_list(self) -> None:
        if self._project is None:
            return
        self.refresh()
        popup = _SavedList(self._project, self)
        popup.adjustSize()
        place = self.mapToGlobal(QtCore.QPoint(0, self.height() + 4))
        room = self.screen().availableGeometry()
        popup.move(max(room.left(), min(place.x(), room.right() - popup.width())), place.y())
        popup.show()


class _SavedList(QtWidgets.QFrame):
    """What the project holds, with the state of every part and the button to save.

    A result that does not exist yet is not listed.
    """

    def __init__(self, project, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent, QtCore.Qt.Popup)
        self.setObjectName("SavedList")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setMinimumWidth(300)
        column = QtWidgets.QVBoxLayout(self)
        column.setContentsMargins(14, 12, 14, 12)
        column.setSpacing(8)
        title = QtWidgets.QLabel(project.name or tr("Unnamed project"))
        title.setObjectName("PageTitle")
        column.addWidget(title)

        rows = QtWidgets.QGridLayout()
        rows.setHorizontalSpacing(18)
        rows.setVerticalSpacing(6)
        rows.setColumnStretch(0, 1)
        shown = None
        for workspace, item, state in project.status():
            if state == "none":
                continue
            row = rows.rowCount()
            if workspace != shown:
                shown = workspace
                heading = QtWidgets.QLabel(_WORKSPACE_TITLES.get(workspace, workspace))
                heading.setObjectName("FieldHint")
                rows.addWidget(heading, row, 0, 1, 3)
                row += 1
            rows.addWidget(QtWidgets.QLabel(item), row, 0)
            icon = QtWidgets.QLabel()
            icon.setPixmap(_state_icon(state).pixmap(13, 13))
            rows.addWidget(icon, row, 1)
            text = QtWidgets.QLabel(_STATES[state][0])
            text.setObjectName("FieldHint")
            rows.addWidget(text, row, 2)
        column.addLayout(rows)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        save = self._button(tr("Save project"), project.save)
        make_primary(save)
        save.setEnabled(project.is_modified())
        buttons.addWidget(save)
        buttons.addWidget(self._button(tr("Save as\u2026"), project.save_as))
        buttons.addStretch(1)
        column.addSpacing(2)
        column.addLayout(buttons)

    def _button(self, text: str, slot: Callable[[], object]) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        # The list closes first, so that it does not cover a dialog.
        button.clicked.connect(lambda _checked=False: (self.close(), slot()))
        return button
