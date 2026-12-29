# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The mouse and the keyboard on the canvas of the blocks."""

from __future__ import annotations

from NodeGraphQt.widgets.viewer import NodeViewer
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["CanvasView"]

_ARROWS = {
    QtCore.Qt.Key_Left: (-1, 0),
    QtCore.Qt.Key_Right: (1, 0),
    QtCore.Qt.Key_Up: (0, -1),
    QtCore.Qt.Key_Down: (0, 1),
}
_STEP = 10  # pixels of the canvas
_SMALLEST, _LARGEST = 0.1, 4.0
_NOTCH = 120  # what one step of a mouse wheel reports
_VIEW_MARGINS = QtCore.QMargins(2, 2, 2, 2)  # that Qt leaves around what it fits into a view


class CanvasView(NodeViewer):
    """Ctrl or Shift and a click add a block to the selection or take it out.

    The middle button, or Space and the left one, drag the view. The arrow keys move the
    selected blocks, or the view if there are none.
    """

    moved_by_key = QtCore.Signal(int, int)

    def __init__(self, undo_stack: QtGui.QUndoStack) -> None:
        super().__init__(undo_stack=undo_stack)
        self.resetTransform()  # the library fits into the size before the window is laid out
        self._space = False

    # -- keys --------------------------------------------------------------------
    def _read_keys(self, modifiers: QtCore.Qt.KeyboardModifiers) -> None:
        """Tell the library what a drag or a click does."""
        self.ALT_state = self._space
        self.SHIFT_state = bool(modifiers & (QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier))
        self.CTRL_state = False  # would only take blocks out of the selection

    def _hold_space(self, held: bool) -> None:
        self._space = held
        self.viewport().setCursor(QtCore.Qt.OpenHandCursor if held else QtCore.Qt.ArrowCursor)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        plain = event.modifiers() in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier)
        if event.key() == QtCore.Qt.Key_Space and plain:
            if not event.isAutoRepeat():
                self._hold_space(True)
        elif event.key() in _ARROWS and plain:
            right, down = _ARROWS[event.key()]
            if any(self.selected_items()[0]):
                self.moved_by_key.emit(right * _STEP, down * _STEP)
            else:
                self._set_viewer_pan(4 * _STEP * right, 4 * _STEP * down)
        elif event.matches(QtGui.QKeySequence.ZoomIn):
            self._set_viewer_zoom(_NOTCH)
        elif event.matches(QtGui.QKeySequence.ZoomOut):
            self._set_viewer_zoom(-_NOTCH)
        else:
            QtWidgets.QGraphicsView.keyPressEvent(self, event)
        self._read_keys(event.modifiers())

    def keyReleaseEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() == QtCore.Qt.Key_Space and not event.isAutoRepeat():
            self._hold_space(False)
        QtWidgets.QGraphicsView.keyReleaseEvent(self, event)
        self._read_keys(event.modifiers())

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:  # noqa: N802 - Qt API
        self._hold_space(False)
        super().focusOutEvent(event)

    # -- mouse -------------------------------------------------------------------
    def enterEvent(self, event: QtGui.QEnterEvent) -> None:  # noqa: N802 - Qt API
        """Take the keys, unless a person is typing somewhere else."""
        focused = QtWidgets.QApplication.focusWidget()
        if self.isActiveWindow() and not (
                focused is not None and focused.testAttribute(QtCore.Qt.WA_InputMethodEnabled)):
            self.setFocus()
        super().enterEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt API
        self._read_keys(event.modifiers())
        super().mousePressEvent(event)
        if event.button() == QtCore.Qt.MiddleButton:
            self.MMB_state = True  # the library does not move the view from a block

    def _set_viewer_zoom(self, value: float, sensitivity: float | None = None, pos=None) -> None:
        """Zoom by the turn of a wheel, but not until nothing can be seen."""
        scale = min(max(1.001**value, _SMALLEST / self.transform().m11()), _LARGEST / self.transform().m11())
        self.scale(scale, scale, self.mapToScene(pos) if pos is not None else None)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        """Keep the zoom and the middle of the view."""
        zoom, middle = self.transform().m11(), self._scene_range.center()
        size = QtCore.QSizeF(self.viewport().size().shrunkBy(_VIEW_MARGINS)) / zoom
        self._scene_range = QtCore.QRectF(middle.x() - size.width() / 2, middle.y() - size.height() / 2,
                                          size.width(), size.height())
        self.setSceneRect(self._scene_range)
        QtWidgets.QGraphicsView.resizeEvent(self, event)
