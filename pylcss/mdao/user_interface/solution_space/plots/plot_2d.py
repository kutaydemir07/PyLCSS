# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""A plot of two variables."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.user_interface.background_shutdown import stop_detached_workers

from .areas import AreaThread
from .card import PlotCard, Range, limit_pen
from .view_box import Points, ZoomBox

__all__ = ["Plot2D"]

_LEAST_BOX = 26  # pixels; the handles of a smaller box would hide it


class Plot2D(PlotCard):
    """Points, or areas between them, and a box whose sides and corners can be dragged."""

    def __init__(self, page, names: Sequence[str]) -> None:
        view = pg.PlotWidget(viewBox=ZoomBox(self._zoom_to_area, self.reset_view))
        super().__init__(page, names, view)
        self.plot_item.showGrid(x=True, y=True, alpha=0.15)
        self._box: pg.ROI | None = None
        self._guides: list[pg.InfiniteLine] = []
        # Areas: the picture on the plot, the calculation that runs, and the last finished one
        self.image: pg.ImageItem | None = None
        self.area_thread: AreaThread | None = None
        self._area_key = None
        self._areas = (None, None)  # key, group number of each pixel

    def _zoom_to_area(self, area: QtCore.QRectF) -> None:
        self.zoom_to([(area.left(), area.right()), (area.top(), area.bottom())])

    def _draw(self) -> None:
        self.image, self._box, self._guides = None, None, []
        (x_low, x_high), (y_low, y_high) = self.ranges
        extent = QtCore.QRectF(x_low, y_low, x_high - x_low, y_high - y_low)
        self.plot_widget.setRange(extent, padding=0)
        x, y = self.values(0), self.values(1)
        if x is not None and y is not None:
            places = np.column_stack((x, y))
            if self.page.shows_areas() and self.shows_only_inputs():
                self._draw_areas(places, extent)
            else:
                self._draw_points(places)
        self._draw_optimum()
        self._draw_fixed_boxes()
        self._draw_box()
        for axis, angle in ((0, 90), (1, 0)):
            for limit in self.limits(axis):
                self._add_line(limit, angle, limit_pen(self.limit_color(axis)))
        for axis, side in enumerate(("bottom", "left")):
            self.plot_item.setLabel(side, self.label(axis))

    def _add_line(self, position: float, angle: int, pen: QtGui.QPen) -> pg.InfiniteLine:
        line = pg.InfiniteLine(pos=position, angle=angle, pen=pen)
        line.setZValue(2)
        self.plot_widget.addItem(line)
        return line

    def _draw_optimum(self) -> None:
        """Mark the best design of a run with objectives."""
        best, rows = self.page.boxes.optimum, self.box_rows()
        if best is None or rows is None:
            return
        star = Points(
            x=[best[rows[0]]], y=[best[rows[1]]], symbol="star", size=20,
            pen=pg.mkPen("k", width=1.5), brush=pg.mkBrush("#ffd700"),
        )
        star.setZValue(100)
        self.plot_widget.addItem(star)

    # -- boxes -----------------------------------------------------------------------
    def _draw_box(self) -> None:
        box = self.editable_box()
        if box is None:
            return
        (x_low, x_high), (y_low, y_high) = box
        (left, right), (bottom, top) = self.whole_range(0), self.whole_range(1)
        pen = self.page.box_pen()
        self._box = pg.ROI(
            [x_low, y_low], [x_high - x_low, y_high - y_low], pen=pg.mkPen(**pen), hoverPen=pg.mkPen("#1a62c0", width=2),
            handlePen=pg.mkPen("#1a62c0", width=1.5), handleHoverPen=pg.mkPen("#1a62c0", width=3),
            rotatable=False, maxBounds=QtCore.QRectF(left, bottom, right - left, top - bottom),
        )
        view = self.plot_item.getViewBox()
        wide = (x_high - x_low) / (self.ranges[0][1] - self.ranges[0][0]) * view.width() >= _LEAST_BOX
        tall = (y_high - y_low) / (self.ranges[1][1] - self.ranges[1][0]) * view.height() >= _LEAST_BOX
        if wide and tall:
            for x in (0.0, 0.5, 1.0):
                for y in (0.0, 0.5, 1.0):
                    if (x, y) != (0.5, 0.5):  # each handle moves its side or corner, the opposite one stays
                        self._box.addScaleHandle([x, y], [1.0 - x, 1.0 - y])
        self._box.sigRegionChanged.connect(self._box_dragged)
        self._box.sigRegionChangeFinished.connect(self._box_dragged)
        self._box.setZValue(10)
        self.plot_widget.addItem(self._box)
        guide = pg.mkPen(pen["color"], width=1, style=QtCore.Qt.DashLine)
        self._guides = [self._add_line(place, angle, guide)
                        for place, angle in ((x_low, 90), (x_high, 90), (y_low, 0), (y_high, 0))]
        self._mark_slice(box, QtGui.QColor("black"))

    def _draw_fixed_boxes(self) -> None:
        for color, ranges in self.fixed_boxes():
            (x_low, x_high), (y_low, y_high) = ranges
            item = QtWidgets.QGraphicsRectItem(x_low, y_low, x_high - x_low, y_high - y_low)
            style = QtCore.Qt.DashLine if self.page.shows_slice() else QtCore.Qt.SolidLine
            item.setPen(pg.mkPen(color, width=2.5, style=style))
            fill = QtGui.QColor(color)
            fill.setAlpha(36)
            item.setBrush(fill)
            item.setZValue(5)
            self.plot_widget.addItem(item)
            self._mark_slice(ranges, color)

    def _mark_slice(self, ranges: list[Range], color: QtGui.QColor) -> None:
        """Mark the middle of the box, at which a slice holds the other variables."""
        if self.page.shows_slice():
            middle = Points(
                x=[sum(ranges[0]) / 2.0], y=[sum(ranges[1]) / 2.0], symbol="+", size=12,
                pen=pg.mkPen(color, width=2), brush=pg.mkBrush(color),
            )
            middle.setZValue(101)
            self.plot_widget.addItem(middle)

    def move_box(self) -> None:
        box = self.editable_box()
        if box is None or self._box is None:
            return
        (x_low, x_high), (y_low, y_high) = box
        with QtCore.QSignalBlocker(self._box):
            self._box.setPos((x_low, y_low))
            self._box.setSize((x_high - x_low, y_high - y_low))
        for line, place in zip(self._guides, (x_low, x_high, y_low, y_high)):
            line.setPos(place)

    def _box_from_plot(self) -> list[Range] | None:
        if self._box is None:
            return None
        start, size = self._box.pos(), self._box.size()
        return [(start.x(), start.x() + size.x()), (start.y(), start.y() + size.y())]

    # -- areas -----------------------------------------------------------------------
    def _draw_areas(self, places: np.ndarray, extent: QtCore.QRectF) -> None:
        """Color the plane by the nearest designs; this is calculated in the background.

        The designs on a plot with an output are a cloud, not a plane that could be colored.
        """
        groups = self.visible_groups()
        kept = np.all(np.isfinite(places), axis=1)
        labels = np.zeros(kept.size, dtype=int)  # 0 is a hidden group
        colors = np.zeros((len(groups) + 1, 4), dtype=np.uint8)
        for number, group in enumerate(groups, 1):
            labels[group.mask] = number
            colors[number] = (*QtGui.QColor(group.color).getRgb()[:3], 170)
        if not kept.any():
            return
        places, labels = places[kept], labels[kept]
        key = hashlib.sha256(places.tobytes() + labels.tobytes() + repr(extent.getRect()).encode()).hexdigest()
        if self._areas[0] == key:
            self._show_areas(self._areas[1], colors, extent)
            return
        thread = AreaThread(places, labels, self.ranges)

        def show(found: np.ndarray, *, final: bool) -> None:
            if self._area_key != key:  # a late result of areas that were replaced
                return
            if final:
                self._areas = key, found
            self._show_areas(found, colors, extent)

        thread.preview_ready.connect(lambda found: show(found, final=False))
        thread.result_ready.connect(lambda found: show(found, final=True))
        self.area_thread, self._area_key = thread, key
        thread.start()

    def _show_areas(self, labels: np.ndarray, colors: np.ndarray, extent: QtCore.QRectF) -> None:
        if self.image is None:
            self.image = pg.ImageItem()
            self.image.setZValue(-1)
            self.plot_widget.addItem(self.image)
        self.image.setImage(colors[labels], levels=(0, 255))
        self.image.setRect(extent)

    def stop_background_work(self) -> None:
        thread, self.area_thread, self._area_key = self.area_thread, None, None
        if thread is not None:
            stop_detached_workers([thread])
