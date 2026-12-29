# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""A plot of three variables that can be rotated.

The cube is projected by hand into a pyqtgraph scene, so it needs no OpenGL and is exported
like every other plot.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, product

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

from pylcss.user_interface.common.theme_manager import COLORS

from ..limits import short_number
from .card import PlotCard, Range
from .view_box import Points, wheel_scrolls

__all__ = ["Plot3D"]

_CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))
_EDGE_ENDS = [end for pair in combinations(range(8), 2)
              if np.count_nonzero(_CORNERS[pair[0]] != _CORNERS[pair[1]]) == 1 for end in pair]
_FIRST_VIEW = -55.0, 22.0, 1.0  # azimuth and elevation in degrees, zoom
_HANDLE_REACH = 12.0  # pixels
_HALF_VIEW = 2.05  # what the plot shows around the center of the cube, whose sides have length 2


def _edges(low, high) -> np.ndarray:
    """Both ends of the 12 edges of a block."""
    return (np.asarray(low) + (_CORNERS + 1.0) / 2.0 * (np.asarray(high) - low))[_EDGE_ENDS]


class _TurningBox(pg.ViewBox):
    """The left button turns the cube or moves a side of the box, the wheel zooms."""

    def __init__(self, plot: Plot3D) -> None:
        super().__init__(enableMenu=False)
        self._plot = plot
        self._handle: tuple[int, int] | None = None
        self.setMouseEnabled(False, False)

    def mouseDragEvent(self, ev, axis=None) -> None:  # noqa: N802 - pyqtgraph API
        ev.accept()
        if ev.button() != QtCore.Qt.LeftButton:
            return
        if ev.isStart():
            self._handle = self._plot.handle_at(ev.buttonDownScenePos())
        if self._handle is not None:
            moved = self.mapSceneToView(ev.scenePos()) - self.mapSceneToView(ev.lastScenePos())
            self._plot.drag_handle(self._handle, moved.x(), moved.y())
        else:
            moved = ev.scenePos() - ev.lastScenePos()
            self._plot.turn(moved.x(), moved.y())
        if ev.isFinish():
            self._handle = None

    def wheelEvent(self, ev, axis=None) -> None:  # noqa: N802 - pyqtgraph API
        view = self.getViewWidget()
        if view is None or wheel_scrolls(view, ev.modifiers()):
            ev.ignore()
        else:
            ev.accept()
            self._plot.magnify(1.0015 ** ev.delta())

    def mouseClickEvent(self, ev) -> None:  # noqa: N802 - pyqtgraph API
        if ev.button() == QtCore.Qt.LeftButton and ev.double():
            ev.accept()
            self._plot.reset_view()


class Plot3D(PlotCard):
    """The designs in a cube, and the box as a block whose sides can be dragged."""

    least_height = 360

    def __init__(self, page, names: Sequence[str]) -> None:
        self._view_box = _TurningBox(self)
        super().__init__(page, names, pg.PlotWidget(viewBox=self._view_box))
        for side in ("left", "bottom"):
            self.plot_item.hideAxis(side)
        self._view_box.setAspectLocked(True)
        self._azimuth, self._elevation, self._zoom = _FIRST_VIEW
        self._box: list[Range] | None = None
        self._places: np.ndarray | None = None  # of the points, in the cube
        self._point_rows = np.zeros(0, dtype=int)
        self._drawn = False

    # -- view ------------------------------------------------------------------------
    def reset_view(self) -> None:
        self._azimuth, self._elevation, self._zoom = _FIRST_VIEW
        self.reset_axes()

    def turn(self, right: float, down: float) -> None:
        self._azimuth -= right * 0.6
        self._elevation = float(np.clip(self._elevation + down * 0.6, -89.0, 89.0))
        self._project()

    def magnify(self, factor: float) -> None:
        self._zoom = float(np.clip(self._zoom * factor, 0.4, 6.0))
        self._project()

    def _on_screen(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places on the plot, and the depth; what is further away has the larger one."""
        azimuth, elevation = np.radians(self._azimuth), np.radians(self._elevation)
        x = points[:, 0] * np.cos(azimuth) - points[:, 1] * np.sin(azimuth)
        y = points[:, 0] * np.sin(azimuth) + points[:, 1] * np.cos(azimuth)
        up = points[:, 2] * np.cos(elevation) + y * np.sin(elevation)
        return np.column_stack((x, up)) * self._zoom, y * np.cos(elevation) - points[:, 2] * np.sin(elevation)

    def _in_cube(self, values: np.ndarray) -> np.ndarray:
        low, high = np.array(self.ranges).T
        return 2.0 * (np.asarray(values, dtype=float) - low) / (high - low) - 1.0

    # -- drawing ---------------------------------------------------------------------
    def _draw(self) -> None:
        self._drawn = False
        self._view_box.setRange(xRange=(-_HALF_VIEW, _HALF_VIEW), yRange=(-_HALF_VIEW, _HALF_VIEW), padding=0)
        self._box = self.editable_box()
        self._fixed = [(self._add_lines(pg.mkPen(color, width=2.5)), ranges) for color, ranges in self.fixed_boxes()]
        self._frame = self._add_lines(pg.mkPen("#b0b0b0", width=1), layer=0)
        self._box_lines = self._add_lines(pg.mkPen(**self.page.box_pen()))
        self._handles = Points(
            symbol="s", size=9, pen=pg.mkPen("#1a62c0", width=1.5), brush=pg.mkBrush("w"))
        self._handles.setZValue(6)
        self._handles.on_screen_only = True  # pictures leave them out
        self._points = Points()
        self._points.setZValue(1)
        for item in (self._handles, self._points):
            self.plot_widget.addItem(item)
        self._labels = [self._add_label(self.label(axis)) for axis in range(3)]
        self._ticks = [[self._add_label("", small=True) for _end in range(2)] for _axis in range(3)]
        self._prepare_points()
        self._drawn = True
        self._project()

    def _add_lines(self, pen: QtGui.QPen, layer: int = 5) -> pg.PlotCurveItem:
        lines = pg.PlotCurveItem(pen=pen)
        lines.setZValue(layer)
        self.plot_widget.addItem(lines)
        return lines

    def _add_label(self, html: str, *, small: bool = False) -> pg.TextItem:
        label = pg.TextItem(anchor=(0.5, 0.5), color=COLORS["chart_fg"])
        label.setHtml(f"<span style='color: {COLORS['chart_fg']}'>{html}</span>")
        font = QtGui.QFont(self.font())
        font.setPixelSize(10 if small else 12)
        label.setFont(font)
        label.setZValue(7)
        self.plot_widget.addItem(label)
        return label

    def _prepare_points(self) -> None:
        self._places = None
        columns = [self.values(axis) for axis in range(3)]
        if any(column is None for column in columns):
            return
        places = np.column_stack(columns)
        groups = self.visible_groups()
        group_of = np.full(len(places), -1)
        for number, group in enumerate(groups):
            group_of[group.mask] = number
        low, high = np.array(self.ranges).T
        shown = np.flatnonzero((group_of >= 0) & np.all((places >= low) & (places <= high), axis=1))
        if shown.size:
            self._places, self._point_rows = self._in_cube(places[shown]), shown
            self._groups, self._group_of = groups, group_of[shown]

    def _project(self) -> None:
        """Bring everything to its place on the plot, for the present view."""
        if not self._drawn:
            return
        self._draw_edges(self._frame, -np.ones(3), np.ones(3))
        for lines, ranges in self._fixed:
            self._draw_edges(lines, *self._in_cube(np.array(ranges).T))
        self._project_box()
        self._project_points()
        self._project_labels()

    def _draw_edges(self, lines: pg.PlotCurveItem, low: np.ndarray, high: np.ndarray) -> None:
        ends, _depth = self._on_screen(_edges(low, high))
        lines.setData(x=ends[:, 0], y=ends[:, 1], connect="pairs")

    def _project_points(self) -> None:
        if self._places is None:
            return
        places, depth = self._on_screen(self._places)
        order = np.argsort(-depth)  # near points cover the far ones
        group_of = self._group_of[order]
        sizes = np.array([group.size for group in self._groups])[group_of]
        brushes = [pg.mkBrush(group.color) for group in self._groups]
        self._points.setData(
            x=places[order, 0], y=places[order, 1], pen=pg.mkPen("w", width=0.5),
            size=sizes * np.clip(1.0 - depth[order] / 5.2, 0.67, 1.33),
            brush=[brushes[number] for number in group_of],
            symbol=[self._groups[number].symbol for number in group_of],
        )
        self._marks = places[order], self._point_rows[order]

    def _project_labels(self) -> None:
        for axis in range(3):
            ends = self._lowest_edge(axis)
            places, _depth = self._on_screen(np.array([ends[0], (ends[0] + ends[1]) / 2.0, ends[1]]))
            length = float(np.linalg.norm(places[1]))
            outwards = places[1] / length if length > 1e-6 else np.array([0.0, -1.0])
            self._labels[axis].setPos(*(places[1] + 0.3 * outwards))
            for tick, place, value in zip(self._ticks[axis], (places[0], places[2]), self.ranges[axis]):
                tick.setPlainText(short_number(value))
                # Two edges meet at most corners; a little apart from it, their numbers do not overlap.
                tick.setPos(*(place + 0.12 * (places[1] - place) + 0.14 * outwards))

    def _lowest_edge(self, axis: int) -> np.ndarray:
        """The edge of the cube along an axis at which its label does not cover the points."""
        others = [other for other in range(3) if other != axis]
        edges = []
        for sides in product((-1.0, 1.0), repeat=2):
            ends = np.zeros((2, 3))
            ends[:, axis], ends[:, others] = (-1.0, 1.0), sides
            place = self._on_screen(ends.mean(axis=0)[None, :])[0][0]
            edges.append((place[0] if axis == 2 else place[1], len(edges), ends))
        return min(edges)[2]

    # -- the box ---------------------------------------------------------------------
    def move_box(self) -> None:
        self._box = self.editable_box()
        if self._drawn:
            self._project_box()

    def _box_from_plot(self) -> list[Range] | None:
        return self._box

    def _project_box(self) -> None:
        if self._box is None:
            self._sides = np.zeros((0, 2))
            return
        low, high = self._in_cube(np.array(self._box).T)
        self._draw_edges(self._box_lines, low, high)
        middles = np.tile((low + high) / 2.0, (6, 1))  # of the six sides
        for axis in range(3):
            middles[2 * axis, axis], middles[2 * axis + 1, axis] = low[axis], high[axis]
        self._sides, _depth = self._on_screen(middles)
        self._handles.setData(x=self._sides[:, 0], y=self._sides[:, 1])

    def handle_at(self, position: QtCore.QPointF) -> tuple[int, int] | None:
        """Axis and side of the handle under the mouse."""
        if self._box is None:
            return None
        distances = []
        for place in self._sides:
            offset = self._view_box.mapViewToScene(QtCore.QPointF(*place)) - position
            distances.append(np.hypot(offset.x(), offset.y()))
        nearest = int(np.argmin(distances))
        return divmod(nearest, 2) if distances[nearest] < _HANDLE_REACH else None

    def drag_handle(self, handle: tuple[int, int], right: float, up: float) -> None:
        """Move a side of the box along its axis, as far as the mouse moved in that direction."""
        axis, side = handle
        direction = self._on_screen(np.eye(3)[axis][None, :])[0][0]
        length = float(direction @ direction)
        if self._box is None or length < 1e-6:  # the axis points at the viewer
            return
        low, high = self.ranges[axis]
        step = float(direction @ (right, up)) / length * (high - low) / 2.0
        first, last = self._box[axis]
        least = 1e-3 * (high - low)
        if side == 0:
            first = min(max(first + step, low), last - least)
        else:
            last = max(min(last + step, high), first + least)
        self._box[axis] = first, last
        self._project_box()
        self._box_dragged()
