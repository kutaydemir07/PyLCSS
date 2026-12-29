# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How the fields of the application answer to shortcuts, to the wheel and to little room.

A shortcut leaves the focus in the field. Qt gives Ctrl+Z to that field, even if nothing
is typed in it, and nobody tells the field that Ctrl+S needs the value it shows. The wheel
changes the field under the pointer, although the person wants to scroll the panel.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["FieldUndo", "FieldsInPanels", "enter_typed_value"]


def enter_typed_value() -> None:
    """Take over what is typed in the focused field, as leaving it does."""
    field = QtWidgets.QApplication.focusWidget()
    if field is None:
        return
    field.clearFocus()
    try:
        if field.isVisible():
            field.setFocus()
    except RuntimeError:  # the page was built again with the new value
        pass


def _line_edit(field: QtWidgets.QWidget | None) -> QtWidgets.QLineEdit | None:
    """The text line of a text, number or list field."""
    if isinstance(field, QtWidgets.QLineEdit):
        return field
    if isinstance(field, QtWidgets.QAbstractSpinBox):
        return field.findChild(QtWidgets.QLineEdit)
    if isinstance(field, QtWidgets.QComboBox):
        return field.lineEdit()
    return None


class FieldUndo(QtCore.QObject):
    """Let a field undo only what is typed but not entered yet."""

    def __init__(self, app: QtWidgets.QApplication) -> None:
        super().__init__(app)
        self._field: QtWidgets.QWidget | None = None
        self._entered = ""
        app.focusChanged.connect(self._follow)

    def _follow(self, _old: QtWidgets.QWidget | None, field: QtWidgets.QWidget | None) -> None:
        if self._field is not None:
            try:
                self._field.removeEventFilter(self)
            except RuntimeError:  # deleted with its page
                pass
        edit = _line_edit(field)
        self._field = field if edit is not None else None
        if edit is not None:
            self._entered = edit.text()
            field.installEventFilter(self)

    def _remember_entry(self) -> None:
        edit = _line_edit(self._field)
        if edit is not None:
            self._entered = edit.text()

    def eventFilter(self, field, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QtCore.QEvent.Type.KeyPress:
            if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                # The field may correct the entry first.
                QtCore.QTimer.singleShot(0, field, self._remember_entry)
        elif kind == QtCore.QEvent.Type.ShortcutOverride:
            edit = _line_edit(field)
            if edit is None or edit.isReadOnly():
                return False
            keys = QtGui.QKeySequence.StandardKey
            if event.matches(keys.Undo):
                belongs_to_field = edit.isUndoAvailable() and edit.text() != self._entered
            elif event.matches(keys.Redo):
                belongs_to_field = edit.isRedoAvailable()
            else:
                return False
            if not belongs_to_field:
                edit.setModified(False)  # nothing is waiting here, so the field may show the old value
                event.ignore()  # the shortcut of the workspace gets the keys
                return True
        return False


class FieldsInPanels(QtCore.QObject):
    """Fields that keep their value when the wheel turns and show texts that are cut."""

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QtCore.QEvent.Type.Wheel:
            if isinstance(watched, (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox)) or _is_slider_in_panel(watched):
                event.ignore()  # the panel around the field scrolls
                return True
        elif kind == QtCore.QEvent.Type.Show:
            if isinstance(watched, QtWidgets.QFrame) and isinstance(watched.parent(), QtWidgets.QComboBox):
                _fit_list(watched)
        elif kind == QtCore.QEvent.Type.ToolTip:
            if isinstance(watched, QtWidgets.QComboBox) and _is_cut(watched):
                text = "\n".join(filter(None, (watched.currentText(), watched.toolTip())))
                QtWidgets.QToolTip.showText(event.globalPos(), text, watched)
                return True
        return False


def _is_slider_in_panel(widget: QtCore.QObject) -> bool:
    if not isinstance(widget, QtWidgets.QSlider):
        return False
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QtWidgets.QScrollArea):
        parent = parent.parentWidget()
    return parent is not None


def _is_cut(combo: QtWidgets.QComboBox) -> bool:
    option = QtWidgets.QStyleOptionComboBox()
    combo.initStyleOption(option)
    room = combo.style().subControlRect(QtWidgets.QStyle.ComplexControl.CC_ComboBox, option,
                                        QtWidgets.QStyle.SubControl.SC_ComboBoxEditField, combo).width()
    return combo.fontMetrics().horizontalAdvance(combo.currentText()) > room


def _fit_list(popup: QtWidgets.QFrame) -> None:
    """Make the opened list of a field as wide as its longest entry."""
    entries = popup.findChild(QtWidgets.QAbstractItemView)
    if entries is None:
        return
    missing = entries.sizeHintForColumn(0) - entries.viewport().width()
    if missing <= 0:
        return
    screen = popup.screen().availableGeometry()
    place = popup.geometry()
    place.setWidth(min(place.width() + missing, screen.width()))
    if popup.isRightToLeft():
        place.moveRight(popup.geometry().right())
    place.moveLeft(max(screen.left(), min(place.left(), screen.right() + 1 - place.width())))
    popup.setGeometry(place)
