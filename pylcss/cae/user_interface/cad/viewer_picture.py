# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The 3D view as a PNG picture."""

from __future__ import annotations

import logging

import vtk
from PySide6 import QtCore, QtWidgets

__all__ = ["PictureMixin"]


class PictureMixin:
    def capture_png_bytes(self, *, plain: bool = False) -> bytes | None:
        """The current view as a PNG picture, or None if it is not on the screen.

        A plain picture shows only the model, on white and twice as sharp as the screen: a
        report draws the legend beside it, and the cube would be of no use on paper.
        """
        widget = self.vtkWidget
        if self._viewer_closed or not widget.isVisible() or widget.width() <= 0 or widget.height() <= 0:
            return None
        legend = self.legend.scale
        try:
            if plain:
                self.legend.hide()
                self._nav_cube.setVisible(False)
                self.renderer.SetBackground(1.0, 1.0, 1.0)
            picture = _frame_as_png(widget.GetRenderWindow(), 2 if plain else 1) if widget._context_active else None
            return picture or _widget_as_png(widget)
        except Exception:
            logging.getLogger(__name__).debug("The picture of the 3D view failed.", exc_info=True)
            return None
        finally:
            if plain:
                self.legend.scale = legend
                self._nav_cube.setVisible(True)
                self._apply_viewport_background(self._light_mode)


def _frame_as_png(window, sharpness: int) -> bytes | None:
    """Draw the window once, *sharpness* times as large as on the screen, and read it.

    The larger frame is drawn as a whole. ``vtkWindowToImageFilter.SetScale`` would put it
    together from tiles, and the ambient occlusion of each tile ends at its edge: seams.
    """
    size, buffers = window.GetSize(), window.GetUseOffScreenBuffers()
    if sharpness > 1:
        window.SetUseOffScreenBuffers(True)
        window.SetSize(sharpness * size[0], sharpness * size[1])
    try:
        window.Render()
        for front in (False, True):
            frame = vtk.vtkWindowToImageFilter()
            frame.SetInput(window)
            frame.SetInputBufferTypeToRGB()
            frame.SetReadFrontBuffer(front)
            frame.ShouldRerenderOff()
            frame.Update()
            colors = frame.GetOutput().GetPointData().GetScalars()
            if colors is None or (not front and colors.GetRange()[0] == colors.GetRange()[1]):
                continue  # the drivers of some cards leave the back buffer empty
            writer = vtk.vtkPNGWriter()
            writer.SetInputConnection(frame.GetOutputPort())
            writer.WriteToMemoryOn()
            writer.Write()
            return bytes(memoryview(writer.GetResult()))
        return None
    finally:
        if sharpness > 1:
            window.SetSize(*size)
            window.SetUseOffScreenBuffers(buffers)


def _widget_as_png(widget: QtWidgets.QWidget) -> bytes | None:
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    pixmap = widget.grab()
    return bytes(data.data()) if not pixmap.isNull() and pixmap.save(data, "PNG") else None
