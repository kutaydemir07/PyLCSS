# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Picture of the unit cell above its settings."""

from __future__ import annotations

import logging

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.cell_picture import cell_picture
from pylcss.cae.design_studio.topology_optimization.manufacturing.structures import ManufacturingStructureOptions

logger = logging.getLogger(__name__)

SIZE = 168
#: Color of the part in the 3D view
COLOR = np.array([168, 186, 206], dtype=np.float32)


class _Painter(QtCore.QRunnable):
    """Traces one picture in the background."""

    def __init__(self, view: CellView, cell: ManufacturingStructureOptions, pixels: int):
        super().__init__()
        self.view, self.cell, self.pixels = view, cell, pixels

    def run(self) -> None:
        try:
            light = cell_picture(self.cell, self.pixels)
        except ValueError as exc:
            logger.debug("No picture of the unit cell: %s", exc)
            light = None
        try:
            self.view.painted.emit(self.cell, light)
        except RuntimeError:  # the page was closed
            pass


class CellView(QtWidgets.QLabel):
    """Shows the unit cell of :meth:`show_cell`."""

    painted = QtCore.Signal(object, object)

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(SIZE)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self._cell: ManufacturingStructureOptions | None = None
        self.painted.connect(self._show)

    def show_cell(self, cell: ManufacturingStructureOptions | None) -> None:
        """Draw this cell; None hides the picture."""
        self.setVisible(cell is not None)
        if cell is None or cell == self._cell:
            return
        self._cell = cell
        QtCore.QThreadPool.globalInstance().start(_Painter(self, cell, round(2 * SIZE * self.devicePixelRatioF())))

    def _show(self, cell, light) -> None:
        if cell != self._cell:
            return  # the settings changed meanwhile
        if light is None:
            self.clear()
            return
        height, width = light.shape
        pixels = np.empty((height, width, 4), dtype=np.uint8)
        pixels[..., :3] = np.clip(light, 0.0, 1.0)[..., None] * COLOR
        pixels[..., 3] = np.where(light < 0.0, 0, 255)
        image = QtGui.QImage(pixels.data, width, height, QtGui.QImage.Format.Format_RGBA8888)
        image = image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888_Premultiplied)
        # Traced at twice the size, so that the edges are smooth.
        picture = QtGui.QPixmap.fromImage(image.scaled(
            width // 2, height // 2, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        picture.setDevicePixelRatio(self.devicePixelRatioF())
        self.setPixmap(picture)


__all__ = ["CellView"]
