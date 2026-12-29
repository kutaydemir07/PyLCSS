# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What the mouse and the keys do in the 3D view.

========================  ==============================================
Drag                      Orbit (left, or Shift + middle)
Shift + drag              Pan (or the middle button alone)
Ctrl + drag               Roll
Right drag                Zoom, as Ctrl + Shift + drag
Wheel                     Zoom in at the pointer, or back out
Middle click              Orbit about this point; beside the model: about its center
Middle double-click, F    Fit
Right click               Menu
Arrows                    Orbit by 15 degrees, with Shift by 90; with Ctrl pan
Plus, minus               Zoom
1 to 7                    Standard views (in the Views menu)
========================  ==============================================
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr

__all__ = ["NavigationMixin"]

_LEFT, _MIDDLE, _RIGHT = QtCore.Qt.LeftButton, QtCore.Qt.MiddleButton, QtCore.Qt.RightButton
_NONE, _CTRL, _SHIFT = QtCore.Qt.NoModifier, QtCore.Qt.ControlModifier, QtCore.Qt.ShiftModifier

_DRAGS = {
    (_LEFT, _NONE): "orbit",
    (_LEFT, _SHIFT): "pan",
    (_LEFT, _CTRL): "roll",
    (_LEFT, _CTRL | _SHIFT): "zoom",
    (_MIDDLE, _NONE): "pan",
    (_MIDDLE, _SHIFT): "orbit",
    (_RIGHT, _NONE): "zoom",
}
# Direction of the picture: right, up.
_ARROWS = {
    QtCore.Qt.Key_Left: (-1, 0), QtCore.Qt.Key_Right: (1, 0),
    QtCore.Qt.Key_Up: (0, 1), QtCore.Qt.Key_Down: (0, -1),
}
_ZOOM_KEYS = {QtCore.Qt.Key_Plus: 1, QtCore.Qt.Key_Equal: 1, QtCore.Qt.Key_Minus: -1}

_ZOOM_STEP = 1.12  # one step of the wheel
_KEY_STEPS = 2.0  # steps of the wheel for one press of a zoom key
_DRAG_ZOOM = 7.0  # enlargement by a drag over the height of the view
_ORBIT_DEGREES = 200.0  # a drag over the shorter side of the view
_KEY_DEGREES, _SHIFT_KEY_DEGREES = 15.0, 90.0
_KEY_PAN = 0.1  # share of the view


def _keys_held(modifiers):
    return modifiers & (_CTRL | _SHIFT)


class NavigationMixin:
    """Maps the input of the view to the camera and to the tools that use clicks."""

    def _init_navigation(self):
        self._drag = None
        self._drag_from = self._drag_last = None
        self._grabbed = None
        view = self.vtkWidget
        view.clicked.connect(self._on_click)
        view.double_clicked.connect(self._on_double_click)
        view.drag_started.connect(self._on_drag_started)
        view.dragged.connect(self._on_dragged)
        view.drag_finished.connect(self._on_drag_finished)
        view.hovered.connect(self._on_hover_move)
        view.wheel_turned.connect(self._on_wheel)
        view.key_pressed.connect(self._on_key)
        view.resized.connect(self._on_view_resized)

    # -- drags -----------------------------------------------------------------------------
    def _on_drag_started(self, button, start, modifiers):
        if button == _LEFT and self._btn_pick_box.isChecked():
            self._drag = "box"
        else:
            self._drag = _DRAGS.get((button, _keys_held(modifiers)))
        self._drag_from, self._drag_last = start, None
        self._clear_hover()
        if self._drag == "pan":
            self._stop_camera_animation()
            self._grabbed = self._point_under(start.x(), start.y())
            self._drag_last = start
            self._on_interaction_start()

    def _on_dragged(self, position, modifiers):
        if self._drag == "box":
            self._on_box_dragged(self._drag_from, position, False, modifiers)
            return
        if self._drag is None:
            return
        if self._drag_last is None:
            # The view turns from where the drag was recognized, without a jump.
            self._drag_last = position
            if self._drag in ("orbit", "roll"):
                self.begin_orbit()
            return
        last, self._drag_last = self._drag_last, position
        step = position - last
        if self._drag == "orbit":
            rate = _ORBIT_DEGREES / max(min(self.renderer.GetSize()), 1)
            self.orbit_by(-rate * step.x(), -rate * step.y())
        elif self._drag == "roll":
            self.roll_by(self._angle_about_pivot(position, last))
        elif self._drag == "pan":
            self.pan_by(step.x(), step.y(), self._grabbed)
        else:
            self.zoom_at(_DRAG_ZOOM ** (step.y() / max(self.renderer.GetSize()[1], 1)),
                         self._drag_from.x(), self._drag_from.y())

    def _on_drag_finished(self, position, modifiers):
        if self._drag == "box":
            self._on_box_dragged(self._drag_from, position, True, modifiers)
        elif self._drag in ("orbit", "roll"):
            if self._drag_last is not None:
                self.end_orbit()
        elif self._drag == "pan":
            self._on_interaction_end()
        self._drag = self._grabbed = None

    def _angle_about_pivot(self, position, last):
        """How far the pointer went clockwise around the turning point, in degrees."""
        middle = self._to_screen(self._pivot)[0]
        now, before = (np.arctan2(place.y() - middle[1], place.x() - middle[0]) for place in (position, last))
        return -np.degrees(np.angle(np.exp(1j * (now - before))))

    # -- clicks ------------------------------------------------------------------------------
    def _on_click(self, button, place, modifiers):
        if button == _LEFT and not modifiers & ~(_CTRL | _SHIFT):
            self._on_viewport_click(place.x(), place.y(), bool(modifiers & _CTRL), bool(modifiers & _SHIFT))
        elif button == _MIDDLE:
            hit = self._surface_hit(place.x(), place.y())
            self.choose_turning_point(hit[0] if hit is not None else None)
        elif button == _RIGHT:
            self._show_view_menu(place)

    def _on_double_click(self, button, _place):
        if button == _MIDDLE:
            self._fit_visible_geometry()

    def _show_view_menu(self, place):
        menu = QtWidgets.QMenu(self.window())
        hit = self._surface_hit(place.x(), place.y())
        if hit is not None:
            menu.addAction(tr("Orbit about this point"), lambda: self.choose_turning_point(hit[0]))
        if self._chosen_pivot is not None:
            menu.addAction(tr("Orbit about the center"), lambda: self.choose_turning_point(None))
        if not menu.isEmpty():
            menu.addSeparator()
        menu.addAction(self._fit_action)
        menu.addMenu(self.views_menu)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        menu.popup(self.vtkWidget.mapToGlobal(self.vtkWidget.widget_position(place)))

    # -- wheel and keys ---------------------------------------------------------------------------
    def _on_wheel(self, steps, place):
        if self._drag is None:
            self.zoom_at(_ZOOM_STEP ** steps, place.x(), place.y())

    def _on_key(self, event):
        if self._drag is not None:
            return
        held, width_height = _keys_held(event.modifiers()), np.asarray(self.renderer.GetSize())
        if event.key() in _ARROWS:
            right, up = _ARROWS[event.key()]
            if held == _CTRL:
                step = _KEY_PAN * width_height
                self.pan_by(right * step[0], up * step[1], self._scene_center())
            else:
                degrees = _SHIFT_KEY_DEGREES if held == _SHIFT else _KEY_DEGREES
                self.turn_view(-right * degrees, -up * degrees)
        elif event.key() in _ZOOM_KEYS:
            self.zoom_at(_ZOOM_STEP ** (_KEY_STEPS * _ZOOM_KEYS[event.key()]), *(0.5 * width_height))
        else:
            event.ignore()
