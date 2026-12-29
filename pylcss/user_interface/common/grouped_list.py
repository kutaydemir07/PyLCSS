# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A list of entries under group titles, chosen with the arrow keys."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

__all__ = ["GroupedList"]

_KEYS = (QtCore.Qt.Key.Key_Down, QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_PageDown, QtCore.Qt.Key.Key_PageUp)
_UPWARDS = (
    QtWidgets.QAbstractItemView.CursorAction.MoveUp,
    QtWidgets.QAbstractItemView.CursorAction.MovePageUp,
)


class GroupedList(QtWidgets.QTreeWidget):
    """The titles are the top level; the keys go from entry to entry and pass over them."""

    def follow_keys_of(self, field: QtWidgets.QLineEdit) -> None:
        """Let the arrow keys move in the list while the search *field* has the focus."""
        field.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        is_key = event.type() == QtCore.QEvent.Type.KeyPress and isinstance(watched, QtWidgets.QLineEdit)
        if is_key and event.key() in _KEYS:
            self.keyPressEvent(event)
            return True
        return super().eventFilter(watched, event)

    def moveCursor(self, action, modifiers) -> QtCore.QModelIndex:  # noqa: N802 - Qt API
        index = super().moveCursor(action, modifiers)
        following = self.indexAbove if action in _UPWARDS else self.indexBelow
        while index.isValid() and not index.parent().isValid():
            index = following(index)
        return index if index.isValid() else self.currentIndex()
