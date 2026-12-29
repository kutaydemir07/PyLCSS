# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Animation of the deformed shape of a result."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore
from vtkmodules.util.numpy_support import vtk_to_numpy

__all__ = ["ResultAnimationMixin", "ShapeMotion"]

# Frames per cycle; at the 33 ms timer one cycle takes about 1.3 s.
_FRAMES = 40


@dataclass(frozen=True)
class ShapeMotion:
    """The nodes (N, 3) of a result without load, and their movement as it is drawn."""

    places: np.ndarray
    drawn: np.ndarray
    # A mode shape swings between plus and minus its amplitude, a harmonic response turns through
    # its cycle, and any other result grows from the unloaded shape to the full load.
    swings: bool = False
    quarter: np.ndarray | None = None  # the movement a quarter of the cycle after the drawn one

    def at(self, turn: float) -> np.ndarray:
        """The movement at a share of the cycle; 0 is what the result shows."""
        angle = 2.0 * math.pi * turn
        if not self.swings:
            return 0.5 * (1.0 + math.cos(angle)) * self.drawn
        movement = math.cos(angle) * self.drawn
        return movement if self.quarter is None else movement + math.sin(angle) * self.quarter


class ResultAnimationMixin:
    """Moves the points of the drawn result. ``_result_anim`` is None if nothing can move.

    It holds the skin (``poly``), its actor, and the unloaded places (``base``) and drawn movements
    (``disp``) of the points of the skin.
    """

    def _init_result_animation(self) -> None:
        self._result_anim = None
        self._animation_timer = QtCore.QTimer(self)
        self._animation_timer.setInterval(33)
        self._animation_timer.timeout.connect(self._step_result_animation)

    def _keep_motion(self, motion: ShapeMotion, skin, nodes: np.ndarray, volume) -> None:
        self._motion, self._motion_volume = motion, volume
        self._motion_nodes, self._motion_turn = nodes, 0.0
        self._result_anim = {
            "poly": skin, "actor": self.current_actor, "base": motion.places[nodes], "disp": motion.drawn[nodes]}

    def result_animation_available(self) -> bool:
        return self._result_anim is not None

    def set_result_animation(self, playing: bool) -> None:
        """Play or stop the deformed-shape animation of the shown result."""
        playing = bool(playing) and self.result_animation_available()
        if playing:
            self._animation_timer.start()
        elif self._animation_timer.isActive():
            self._animation_timer.stop()
            if self.result_animation_available():
                self._motion_turn = 0.0
                self._draw_motion()
        blocker = QtCore.QSignalBlocker(self._btn_animate)
        self._btn_animate.setChecked(playing)
        del blocker

    def _step_result_animation(self) -> None:
        if self._result_anim is None or self._result_anim["actor"] is not self.current_actor:
            self.set_result_animation(False)
            return
        self._motion_turn = (self._motion_turn + 1.0 / _FRAMES) % 1.0
        self._draw_motion()

    def _draw_motion(self) -> None:
        motion = self._motion
        movement = motion.at(self._motion_turn)
        shapes = [(self._result_anim["poly"], self._motion_nodes)]
        # A section draws the volume instead of the surface.
        if self._motion_turn == 0.0 or self._section_is_cut():
            shapes.append((self._motion_volume, slice(None)))
        for shape, nodes in shapes:
            points = shape.GetPoints()
            vtk_to_numpy(points.GetData())[:] = motion.places[nodes] + movement[nodes]
            points.Modified()
            shape.Modified()
        self._move_marks(movement - motion.drawn)
        self._request_render()

    def _move_marks(self, shift: np.ndarray) -> None:
        """Let the marks follow the shape; *shift* (N, 3) is the way of the nodes from where they are drawn."""
        for layer, marks in ((self._extrema_layer, self._result_extrema_cache), (self._pin_layer, self._pin_marks)):
            for mark in marks:
                if "actors" in mark:
                    dot, label = mark["actors"]
                    way = mark["weights"] @ shift[mark["nodes"]]
                    dot.SetPosition(*way)
                    layer.move_label(label, mark["position"] + way)
