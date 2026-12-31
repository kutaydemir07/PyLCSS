# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Small pictures of designs, drawn one after the other while the window stays responsive."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import vtk
from PySide6 import QtCore, QtGui
from vtkmodules.util.numpy_support import vtk_to_numpy

from .scene import SHAPE, common_range, design_actor, look_at, new_renderer, shape_actor

logger = logging.getLogger(__name__)

PICTURE_SIZE = QtCore.QSize(244, 156)
# The shape of a running design is drawn again after this time in ms at the earliest.
_LIVE_INTERVAL = 700
_RATIO = 2  # pixels of a picture for one of the screen


class DesignPainter:
    """Draws designs into a window that is not on the screen, without a background."""

    def __init__(self) -> None:
        self._window: vtk.vtkRenderWindow | None = None
        self._renderer: vtk.vtkRenderer | None = None

    def draw(self, actor: vtk.vtkActor | None, bounds: Mapping[str, Any]) -> QtGui.QImage | None:
        if actor is None:
            return None
        if self._window is None:
            self._window = vtk.vtkRenderWindow()
            self._window.SetOffScreenRendering(True)
            self._window.SetAlphaBitPlanes(True)
            self._window.SetMultiSamples(8)
            self._window.SetSize(_RATIO * PICTURE_SIZE.width(), _RATIO * PICTURE_SIZE.height())
            self._renderer = new_renderer()
            self._window.AddRenderer(self._renderer)
        self._renderer.RemoveAllViewProps()
        self._renderer.AddActor(actor)
        look_at(self._renderer, bounds)
        self._window.Render()
        frame = vtk.vtkWindowToImageFilter()
        frame.SetInput(self._window)
        frame.SetInputBufferTypeToRGBA()
        frame.ReadFrontBufferOff()
        frame.ShouldRerenderOff()
        frame.Update()
        picture = frame.GetOutput()
        width, height, _depth = picture.GetDimensions()
        pixels = np.ascontiguousarray(
            vtk_to_numpy(picture.GetPointData().GetScalars()).reshape(height, width, 4)[::-1])
        image = QtGui.QImage(pixels.data, width, height, 4 * width, QtGui.QImage.Format.Format_RGBA8888).copy()
        image.setDevicePixelRatio(_RATIO)
        return image

    def close(self) -> None:
        if self._window is not None:
            self._window.Finalize()
            self._window = self._renderer = None


class DesignPictures(QtCore.QObject):
    """Draws the pictures of a list of designs one after the other, while the window stays usable."""

    drawn = QtCore.Signal(object)  # the design that has a new picture

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.look = SHAPE
        self._highest = 0.0
        self._waiting: list[Any] = []
        self._painter = DesignPainter()
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._draw_next)
        self._clock = QtCore.QElapsedTimer()
        self._clock.start()

    def show_look(self, look: str, designs: list[Any]) -> None:
        """Draw all designs with their shape or with a field on a common scale."""
        self.look = look
        self._highest = common_range([design.row for design in designs if design.row], look)
        for design in designs:
            design.picture_of = None
        self.request(*designs)

    def request(self, *designs: Any) -> None:
        """Draw these designs as soon as the window has time for it."""
        for design in designs:
            if design not in self._waiting:
                self._waiting.append(design)
        if self._waiting and not self._timer.isActive():
            self._timer.start(0)

    def _draw_next(self) -> None:
        late, now = [], self._clock.elapsed()
        while self._waiting:
            design = self._waiting.pop(0)
            source = design.output if design.output is not None else design.outline
            if source is None or source is design.picture_of:
                continue
            if design.output is None and design.picture_of is not None and now - design.drawn_at < _LIVE_INTERVAL:
                late.append(design)
                continue
            try:
                design.picture = self._draw(design, source)
            except Exception:  # a design without its picture is still useful
                logger.warning("The picture of %s failed.", design.name, exc_info=True)
            design.picture_of, design.drawn_at = source, now
            self.drawn.emit(design)
            break
        self._waiting += late
        if self._waiting:
            self._timer.start(0 if len(self._waiting) > len(late) else _LIVE_INTERVAL // 3)

    def _draw(self, design: Any, source: Mapping[str, Any]) -> QtGui.QImage | None:
        actor = shape_actor(source) if design.output is None else design_actor(source, self.look, self._highest)
        return self._painter.draw(actor, design.bounds)

    def stop(self) -> None:
        self._timer.stop()
        self._waiting.clear()
        self._painter.close()


__all__ = ["PICTURE_SIZE", "DesignPainter", "DesignPictures"]
