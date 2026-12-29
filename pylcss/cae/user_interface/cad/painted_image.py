# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A picture painted by Qt inside the 3D view, with the fonts of the program."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import vtk
from PySide6 import QtCore, QtGui
from vtkmodules.util.numpy_support import numpy_to_vtk

__all__ = ["PaintedImage"]


class PaintedImage:
    """``actor`` shows the picture. Sizes are in logical pixels of the screen."""

    def __init__(self) -> None:
        self._image = vtk.vtkImageData()
        mapper = vtk.vtkImageMapper()
        mapper.SetInputData(self._image)
        mapper.SetColorWindow(255.0)
        mapper.SetColorLevel(127.5)
        self.actor = vtk.vtkActor2D()
        self.actor.SetMapper(mapper)
        self.actor.PickableOff()

    def paint(self, width: int, height: int, ratio: float, draw: Callable[[QtGui.QPainter], None]) -> None:
        """Replace the picture by what *draw* paints on a transparent ground."""
        columns, rows = max(1, round(width * ratio)), max(1, round(height * ratio))
        image = QtGui.QImage(columns, rows, QtGui.QImage.Format.Format_RGBA8888)
        image.fill(QtCore.Qt.GlobalColor.transparent)
        image.setDevicePixelRatio(ratio)
        painter = QtGui.QPainter(image)
        try:
            draw(painter)
        finally:
            painter.end()
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
        pixels = pixels.reshape(rows, image.bytesPerLine())[:, :4 * columns].reshape(rows, columns, 4)
        # The rows of a VTK image start at the bottom.
        data = numpy_to_vtk(np.ascontiguousarray(pixels[::-1]).reshape(-1, 4), deep=True,
                            array_type=vtk.VTK_UNSIGNED_CHAR)
        self._image.SetDimensions(columns, rows, 1)
        self._image.GetPointData().SetScalars(data)
        self._image.Modified()

    def place(self, left: float, bottom: float, ratio: float) -> None:
        """Put the lower left corner of the picture at a place of the view."""
        self.actor.SetPosition(round(left * ratio), round(bottom * ratio))
