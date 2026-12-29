# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Orientation cube in the corner of the 3D view.

VTK draws the picture of the cube in a layer of its own. A Qt widget over the VTK window could only
be cut out with a one-bit mask, which gives stepped edges.
"""

from __future__ import annotations

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from vtkmodules.util.numpy_support import numpy_to_vtk

from pylcss.translation import tr

from .cube_geometry import SCALE, SIZE, CubePose, camera_rotation, view_direction, view_up_for
from .cube_painting import ROLL_BUTTONS, paint_cube

__all__ = ["NavCubeWidget"]

_ROLL_TIPS = {-90.0: tr("Roll the view 90° counterclockwise"), 90.0: tr("Roll the view 90° clockwise")}


class NavCubeWidget(QtCore.QObject):
    """Turns with the camera. A click on a face, edge or corner selects that view, a click on a
    button rolls the view by 90°, and a drag on the cube turns the view.
    """

    view_requested = QtCore.Signal(object, object)  # camera direction and view up
    roll_requested = QtCore.Signal(float)  # degrees the picture turns clockwise
    orbit_started = QtCore.Signal()
    orbit_requested = QtCore.Signal(float, float)  # azimuth and elevation in degrees
    orbit_finished = QtCore.Signal()

    MARGIN = 8  # distance from the bottom left corner of the view
    LAYER = 2  # above the scene (0) and the condition symbols (1)

    def __init__(self, parent, vtk_widget, scene_renderer):
        super().__init__(parent)
        self._widget = vtk_widget
        self._pose = CubePose(np.eye(3))
        self._hovered = None
        self._pressed = None
        self._drag_from = None  # last pointer position of a press on the cube
        self._dragging = False
        self._light_mode = False
        self._visible = True
        self._saved_cursor = None
        self._dirty = True
        self._pixel_ratio = 0.0

        self._image = vtk.vtkImageData()
        mapper = vtk.vtkImageMapper()
        mapper.SetInputData(self._image)
        mapper.SetColorWindow(255.0)
        mapper.SetColorLevel(127.5)
        self._actor = vtk.vtkActor2D()
        self._actor.SetMapper(mapper)
        self._actor.PickableOff()
        self._renderer = vtk.vtkRenderer()
        self._renderer.SetLayer(self.LAYER)
        self._renderer.InteractiveOff()
        self._renderer.PreserveColorBufferOn()
        self._renderer.AddActor2D(self._actor)
        window = vtk_widget.GetRenderWindow()
        window.SetNumberOfLayers(max(window.GetNumberOfLayers(), self.LAYER + 1))
        window.AddRenderer(self._renderer)
        # The picture is painted before the frame is drawn, so the cube never lags behind the camera.
        scene_renderer.AddObserver("StartEvent", self._on_render_start)
        vtk_widget.installEventFilter(self)
        self._paint_image()

    def set_light_mode(self, enabled):
        if self._light_mode != bool(enabled):
            self._light_mode = bool(enabled)
            self._changed()

    def setVisible(self, visible):
        if self._visible != bool(visible):
            self._visible = bool(visible)
            if not self._visible:
                self._set_hover(None)
            self._changed()

    def isVisible(self):
        return self._visible

    def update_rotation(self, camera):
        """Turn the cube like the camera."""
        rotation = camera_rotation(camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp())
        if rotation is not None and not np.allclose(rotation, self._pose.rotation, atol=1e-9):
            self._pose = CubePose(rotation)
            self._dirty = True

    # -- picture -----------------------------------------------------------

    def _changed(self):
        self._dirty = True
        self._widget.request_render()

    def _origin(self):
        """Top left of the cube in the widget, in logical pixels."""
        return self.MARGIN, max(self.MARGIN, self._widget.height() - self.MARGIN - SIZE)

    def _on_render_start(self, renderer, _event):
        self._actor.SetVisibility(self._visible)
        if not self._visible:
            return
        self.update_rotation(renderer.GetActiveCamera())
        if self._dirty or self._widget.devicePixelRatioF() != self._pixel_ratio:
            self._paint_image()
        x, top = self._origin()
        bottom = self._widget.height() - top - SIZE
        self._actor.SetPosition(round(x * self._pixel_ratio), round(bottom * self._pixel_ratio))

    def _paint_image(self):
        self._pixel_ratio = self._widget.devicePixelRatioF()
        side = max(1, round(SIZE * self._pixel_ratio))
        image = QtGui.QImage(side, side, QtGui.QImage.Format_RGBA8888)
        image.fill(QtCore.Qt.transparent)
        image.setDevicePixelRatio(side / SIZE)
        painter = QtGui.QPainter(image)
        paint_cube(painter, self._pose, self._hovered, self._light_mode)
        painter.end()
        # Four bytes for each pixel, so the rows have no padding. VTK starts at the bottom row.
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(side, side, 4)[::-1]
        data = numpy_to_vtk(np.ascontiguousarray(pixels).reshape(-1, 4), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        self._image.SetDimensions(side, side, 1)
        self._image.GetPointData().SetScalars(data)
        self._image.Modified()
        self._dirty = False

    # -- mouse -------------------------------------------------------------

    def _item_at(self, position):
        left, top = self._origin()
        x, y = position.x() - left, position.y() - top
        if not (0 <= x < SIZE and 0 <= y < SIZE):
            return None
        for angle, place in ROLL_BUTTONS.items():
            if place.adjusted(-2, -2, 2, 2).contains(x, y):
                return "roll", angle
        return self._pose.item_at(x, y)

    def eventFilter(self, watched, event):
        if watched is not self._widget or not self._visible:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.MouseMove:
            if event.buttons() != QtCore.Qt.NoButton:
                if self._pressed is None:
                    # A camera drag that crosses the cube keeps turning the view.
                    return False
                self._drag(event.position())
                return True
            item = self._item_at(event.position())
            self._set_hover(item, event.position())
            return item is not None
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
            if event.button() != QtCore.Qt.LeftButton:
                return False
            self._pressed = self._item_at(event.position())
            self._drag_from, self._dragging = event.position(), False
            return self._pressed is not None
        if kind == QtCore.QEvent.MouseButtonRelease:
            if event.button() != QtCore.Qt.LeftButton or self._pressed is None:
                return False
            pressed, self._pressed = self._pressed, None
            if self._dragging:
                self.orbit_finished.emit()
            elif self._item_at(event.position()) == pressed:
                self._activate(*pressed)
            return True
        if kind == QtCore.QEvent.Leave:
            self._set_hover(None)
        return False

    def _drag(self, position):
        """Turn the view with the cube, once the pointer has left the spot it pressed."""
        if self._pressed[0] == "roll":
            return
        step = position - self._drag_from
        if not self._dragging:
            if step.manhattanLength() < QtWidgets.QApplication.startDragDistance():
                return
            self._dragging = True
            self._set_hover(None)
            self.orbit_started.emit()
        self._drag_from = position
        # The front of the cube moves with the pointer.
        degrees = np.degrees(1.0 / (1.25 * SCALE))
        self.orbit_requested.emit(-degrees * step.x(), degrees * step.y())

    def _set_hover(self, item, position=None):
        if item == self._hovered:
            return
        self._hovered = item
        widget = self._widget
        if item is not None and self._saved_cursor is None:
            self._saved_cursor = widget.cursor() if widget.testAttribute(QtCore.Qt.WA_SetCursor) else False
            widget.setCursor(QtCore.Qt.PointingHandCursor)
        elif item is None and self._saved_cursor is not None:
            if self._saved_cursor is False:
                widget.unsetCursor()
            else:
                widget.setCursor(self._saved_cursor)
            self._saved_cursor = None
        if item is not None and item[0] == "roll":
            QtWidgets.QToolTip.showText(widget.mapToGlobal(position.toPoint()), _ROLL_TIPS[item[1]], widget)
        else:
            QtWidgets.QToolTip.hideText()
        self._changed()

    def _activate(self, kind, index):
        if kind == "roll":
            self.roll_requested.emit(index)
        else:
            direction = view_direction(kind, index)
            self.view_requested.emit(direction, view_up_for(direction))
