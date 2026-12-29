# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""A plot of one variable."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

from .card import PlotCard, Range, limit_pen
from .view_box import ZoomBox

__all__ = ["Plot1D"]


class Plot1D(PlotCard):
    """The points lie on a strip; their height has no meaning and only keeps them apart."""

    least_height = 240

    def __init__(self, page, names: Sequence[str]) -> None:
        view = pg.PlotWidget(viewBox=ZoomBox(self._zoom_to_area, self.reset_view))
        super().__init__(page, names, view)
        self.plot_item.hideAxis("left")
        self.plot_item.showGrid(x=True, y=False, alpha=0.15)
        self._region: pg.LinearRegionItem | None = None

    def _zoom_to_area(self, area: QtCore.QRectF) -> None:
        self.zoom_to([(area.left(), area.right())])

    def _draw(self) -> None:
        self._region = None
        low, high = self.ranges[0]
        self.plot_widget.setRange(xRange=(low, high), yRange=(0.0, 1.0), padding=0)
        values = self.values(0)
        if values is not None:
            heights = np.random.default_rng(7).uniform(0.06, 0.94, size=values.size)
            self._draw_points(np.column_stack((values, heights)))
        for color, ranges in self.fixed_boxes():
            fill = QtGui.QColor(color)
            fill.setAlpha(40)
            self._add_region(ranges[0], fill, pg.mkPen(color, width=2), movable=False)
        box = self.editable_box()
        if box is not None:
            self._region = self._add_region(
                box[0], QtGui.QColor(0, 0, 0, 18), pg.mkPen(**self.page.box_pen()), movable=True
            )
            self._region.setBounds(self.whole_range(0))
            self._region.sigRegionChanged.connect(self._box_dragged)
        for limit in self.limits(0):
            line = pg.InfiniteLine(pos=limit, angle=90, pen=limit_pen(self.limit_color(0)))
            line.setZValue(2)
            self.plot_widget.addItem(line)
        self.plot_item.setLabel("bottom", self.label(0))

    def _add_region(self, ranges: Range, fill: QtGui.QColor, pen: QtGui.QPen, *, movable: bool) -> pg.LinearRegionItem:
        region = pg.LinearRegionItem(values=ranges, brush=pg.mkBrush(fill), pen=pen, movable=movable)
        region.setZValue(10 if movable else 5)
        self.plot_widget.addItem(region)
        return region

    def move_box(self) -> None:
        box = self.editable_box()
        if box is not None and self._region is not None:
            with QtCore.QSignalBlocker(self._region):
                self._region.setRegion(box[0])

    def _box_from_plot(self) -> list[Range] | None:
        if self._region is None:
            return None
        low, high = self._region.getRegion()
        return [(float(low), float(high))]
