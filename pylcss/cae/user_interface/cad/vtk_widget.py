# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Qt widget that VTK draws into.

It keeps VTK's graphics context within the lifetime of its native window, and reports
the mouse and the keys as clicks and drags. VTK itself gets no input, because its own
handling would turn the camera, switch to wireframe or close the window behind the
back of the viewer.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class VTKRenderWidget(QVTKRenderWindowInteractor):
    """Render on Qt's GUI thread, after placement, and clean up before HWND loss.

    The upstream widget captures winId() in its constructor. Qt can replace
    that handle when a viewer is inserted into a splitter or another window.
    Initializing VTK before that move leaves its WGL context on the old HWND.
    """

    _render_requested = QtCore.Signal()
    # Places are pixels of the VTK view, which count from the bottom left.
    clicked = QtCore.Signal(object, QtCore.QPointF, object)  # button, place, modifiers
    double_clicked = QtCore.Signal(object, QtCore.QPointF)
    drag_started = QtCore.Signal(object, QtCore.QPointF, object)
    dragged = QtCore.Signal(QtCore.QPointF, object)
    drag_finished = QtCore.Signal(QtCore.QPointF, object)
    hovered = QtCore.Signal(QtCore.QPointF)
    wheel_turned = QtCore.Signal(float, QtCore.QPointF)  # steps, forward is positive
    key_pressed = QtCore.Signal(QtGui.QKeyEvent)
    resized = QtCore.Signal()

    def __init__(self, parent=None):
        # Qt sends native-window events during the base constructor.
        self._closed = False
        self._context_active = False
        self._bound_window_id = None
        self._pressed = None  # button, position in the widget, modifiers
        self._dragging = False
        super().__init__(parent)
        self._Iren.SetInteractorStyle(None)
        self.setContextMenuPolicy(QtCore.Qt.PreventContextMenu)
        self._render_requested.connect(
            self._schedule_render, QtCore.Qt.ConnectionType.QueuedConnection
        )

    def request_render(self):
        """Queue a repaint; safe for callers outside the GUI thread."""
        if not self._closed:
            self._render_requested.emit()

    @QtCore.Slot()
    def _schedule_render(self):
        if not self._closed and self.isVisible():
            # QWidget.update coalesces requests and cannot re-enter VTK from
            # a render observer. Hidden widgets repaint when shown again.
            self.update()

    def Render(self):
        self.request_render()

    def Initialize(self):
        self.request_render()

    def Start(self):
        # Qt owns the event loop; VTK must not start a second one.
        self.request_render()

    def paintEvent(self, event):
        if (
            self._closed or not self.isVisible()
            or self.width() <= 0 or self.height() <= 0
        ):
            return
        if not self._context_active:
            # Bind only once Qt has finished parenting and showing the widget.
            self._bound_window_id = int(self.winId())
            self._RenderWindow.SetWindowInfo(str(self._bound_window_id))
            self._context_active = True
            self._Iren.Initialize()
            self._Iren.Enable()
        self._Iren.Render()

    def release_context(self):
        """Release GL resources while the old native surface still exists."""
        if not self._context_active:
            return
        self._Timer.stop()
        self._Iren.Disable()
        self._RenderWindow.Finalize()
        self._context_active = False
        self._bound_window_id = None

    def event(self, event):
        if "_RenderWindow" in self.__dict__:
            if event.type() == QtCore.QEvent.Type.ParentAboutToChange:
                self.release_context()
            elif event.type() == QtCore.QEvent.Type.PlatformSurface:
                if event.surfaceEventType() == (
                    QtGui.QPlatformSurfaceEvent.SurfaceEventType.SurfaceAboutToBeDestroyed
                ):
                    self.release_context()
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._closed:
            if self._context_active:
                self._Iren.Enable()
            self.request_render()

    def hideEvent(self, event):
        self._Timer.stop()
        self._Iren.Disable()
        super().hideEvent(event)

    def resizeEvent(self, event):
        if not self._closed:
            super().resizeEvent(event)
            self.resized.emit()

    # -- input ---------------------------------------------------------------------------
    def mousePressEvent(self, event):
        # A second button does not change a drag that is going on.
        if not self._dragging:
            self._pressed = (event.button(), event.position(), event.modifiers())

    def mouseDoubleClickEvent(self, event):
        self._pressed = None
        self.double_clicked.emit(event.button(), self._view_place(event.position()))

    def mouseMoveEvent(self, event):
        place = self._view_place(event.position())
        if self._pressed is None:
            self.hovered.emit(place)
            return
        button, start, modifiers = self._pressed
        if not self._dragging:
            if (event.position() - start).manhattanLength() < QtWidgets.QApplication.startDragDistance():
                return
            self._dragging = True
            self.drag_started.emit(button, self._view_place(start), modifiers)
        self.dragged.emit(place, event.modifiers())

    def mouseReleaseEvent(self, event):
        if self._pressed is None or event.button() != self._pressed[0]:
            return
        button, _start, _modifiers = self._pressed
        dragged, self._pressed, self._dragging = self._dragging, None, False
        place = self._view_place(event.position())
        if dragged:
            self.drag_finished.emit(place, event.modifiers())
        else:
            self.clicked.emit(button, place, event.modifiers())

    def wheelEvent(self, event):
        # Touchpads and fine wheels send parts of a step.
        self.wheel_turned.emit(event.angleDelta().y() / 120.0, self._view_place(event.position()))

    def keyPressEvent(self, event):
        self.key_pressed.emit(event)

    def keyReleaseEvent(self, event):
        event.ignore()

    def enterEvent(self, _event):
        pass

    def leaveEvent(self, _event):
        pass

    def _view_place(self, position):
        ratio = self.devicePixelRatioF()
        return QtCore.QPointF(round(position.x() * ratio), round((self.height() - position.y() - 1) * ratio))

    def widget_position(self, place):
        """The position in the widget of a place in the VTK view."""
        ratio = self.devicePixelRatioF()
        return QtCore.QPoint(round(place.x() / ratio), round(self.height() - 1 - place.y() / ratio))

    def CreateTimer(self, obj, event):
        if not self._closed and self._context_active and self.isVisible():
            super().CreateTimer(obj, event)

    def TimerEvent(self):
        if not self._closed and self._context_active and self.isVisible():
            super().TimerEvent()

    def ShowCursor(self):
        if not self._closed:
            super().ShowCursor()

    def Finalize(self):
        """Permanently shut down; parent destruction may call this again."""
        if self._closed:
            return
        self._closed = True
        self._Timer.stop()
        self._Iren.Disable()
        self.release_context()
        self.setUpdatesEnabled(False)

    def closeEvent(self, event):
        self.Finalize()
        QtWidgets.QWidget.closeEvent(self, event)
