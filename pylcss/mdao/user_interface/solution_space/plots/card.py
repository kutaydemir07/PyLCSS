# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What the plots of one, two and three variables have in common."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.chart_picture import chart_picture, write_picture
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.text_utils import format_html
from pylcss.user_interface.common.theme_manager import COLORS

from .export import save_plot_vector
from .groups import PointGroup, describe_design, point_groups
from .view_box import Points

__all__ = ["PlotCard", "Range", "limit_pen"]

_REACH = 9.0  # pixels between the mouse and the point that it means
_DRAG_INTERVAL = 60  # milliseconds between two updates while the box is dragged
_NARROWEST = 1e-6  # of the whole axis

Range = tuple[float, float]


def limit_pen(color: str) -> QtGui.QPen:
    return pg.mkPen(color, width=1.5, style=QtCore.Qt.DashLine)


class PlotCard(QtWidgets.QWidget):
    """A white card with the evaluated designs, the box and the limits over its axes.

    The page owns the problem, the box and the samples; the card shows them and hands a
    box that was dragged back to ``page.edit_box``.
    """

    least_height = 320

    def __init__(self, page, names: Sequence[str], view: pg.PlotWidget) -> None:
        super().__init__()
        self.page = page
        self.axis_names = tuple(names)
        self.samples = None  # those of this plot
        self.sample_range = None  # their slice of the samples of the page
        self.zoomed: tuple[Range, ...] | None = None  # chosen with the mouse
        self.ranges: list[Range] = []  # what the axes show now
        self._marks = np.zeros((0, 2)), np.zeros(0, dtype=int)  # places and samples of the points

        self.setObjectName("PlotCard")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 8, 8)
        layout.setSpacing(4)
        self.title_text = _title(self.axis_names)
        self.title = QtWidgets.QLabel(self.title_text)
        self.title.setObjectName("GroupTitle")
        self.btn_reset = _card_button(tr("Reset view"), tr("Show the whole axes (double-click)"))
        self.btn_reset.clicked.connect(self.reset_view)
        self.btn_reset.hide()
        self.btn_save = _card_button(tr("Save\u2026"), tr("Save this plot as a picture"))
        self.btn_save.clicked.connect(self.save)
        self.btn_remove = _card_button("\u2715", tr("Remove this plot"))
        self.btn_remove.setAccessibleName(tr("Remove this plot"))
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(6)
        header.addWidget(self.title, 1)
        for button in (self.btn_reset, self.btn_save, self.btn_remove):
            header.addWidget(button)
        layout.addLayout(header)

        self.plot_widget = view
        self.plot_item = view.getPlotItem()
        self.plot_item.hideButtons()
        view.setMenuEnabled(False)
        view.setBackground(COLORS["chart_bg"])  # white in both themes, as in exported figures
        for side in ("left", "bottom"):
            axis = self.plot_item.getAxis(side)
            axis.setPen(COLORS["chart_fg"])
            axis.setTextPen(COLORS["chart_fg"])
            axis.enableAutoSIPrefix(False)
        layout.addWidget(view, 1)
        self._hover = pg.SignalProxy(view.scene().sigMouseMoved, rateLimit=30, slot=self._on_mouse_moved)

        self._add_menu()
        self._drag_timer = QtCore.QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(_DRAG_INTERVAL)
        self._drag_timer.timeout.connect(self._hand_over_box)

    def _add_menu(self) -> None:
        actions = []
        for text, slot in (
            (tr("Reset view"), self.reset_view),
            (tr("Copy the chart"), lambda: QtWidgets.QApplication.clipboard().setPixmap(chart_picture(self))),
            (tr("Save the chart\u2026"), self.save),
            (tr("Remove this plot"), self.btn_remove.click),
        ):
            action = QtGui.QAction(text, self)
            action.triggered.connect(lambda _checked=False, slot=slot: slot())
            actions.append(action)
        for widget in (self, self.plot_widget):
            widget.addActions(actions)
            widget.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)

    # -- drawing ---------------------------------------------------------------------
    def plot(self) -> None:
        """Draw everything anew."""
        self.stop_background_work()
        self.plot_widget.clear()
        self._marks = np.zeros((0, 2)), np.zeros(0, dtype=int)
        if self.page.problem is None:
            return
        self.ranges = [self._range(axis) for axis in range(len(self.axis_names))]
        self.btn_reset.setVisible(self.zoomed is not None)
        self._draw()

    def _draw(self) -> None:
        raise NotImplementedError

    def move_box(self) -> None:
        """Follow a box that was changed in another plot, without drawing the points again."""
        raise NotImplementedError

    def _box_from_plot(self) -> list[Range] | None:
        """The ranges to which the user dragged the box."""
        raise NotImplementedError

    def stop_background_work(self) -> None:
        """Drop what is still being calculated for this plot."""

    # -- axes ------------------------------------------------------------------------
    def shows_only_inputs(self) -> bool:
        return set(self.axis_names) <= set(self.page.inputs)

    def values(self, axis: int) -> np.ndarray | None:
        """Sampled values along an axis."""
        if self.samples is None:
            return None
        name, page = self.axis_names[axis], self.page
        if name in page.inputs:
            return np.asarray(self.samples["points"], dtype=float)[page.inputs.index(name)]
        return np.asarray(self.samples["qoi_values"], dtype=float)[page.outputs.index(name)]

    def label(self, axis: int) -> str:
        name = self.axis_names[axis]
        unit = self.page.units.get(name, "-")
        return format_html(name) if unit == "-" else f"{format_html(name)} ({unit})"

    def limits(self, axis: int) -> list[float]:
        """The finite limits of an output."""
        name = self.axis_names[axis]
        for item in self.page.problem.quantities_of_interest:
            if item["name"] == name:
                return [float(item[side]) for side in ("min", "max") if np.isfinite(item[side])]
        return []

    def limit_color(self, axis: int) -> str:
        """The color of the designs that violate the limit."""
        return self.page.qoi_colors.get(self.axis_names[axis], COLORS["chart_fg"])

    def whole_range(self, axis: int) -> Range:
        """The design range of an input, or the sampled values and near limits of an output."""
        name, page = self.axis_names[axis], self.page
        if name in page.inputs:
            index = page.inputs.index(name)
            low, high = float(page.dsl[index]), float(page.dsu[index])
        else:
            values = self.values(axis)
            values = values[np.isfinite(values)] if values is not None else np.zeros(0)
            limits = self.limits(axis)
            if values.size:
                low, high = float(values.min()), float(values.max())
                # A limit far away from every design would squeeze them into one line.
                near = [limit for limit in limits if low - (high - low) <= limit <= high + (high - low)]
                low, high = min([low, *near]), max([high, *near])
                margin = 0.04 * (high - low)
                low, high = low - margin, high + margin
            else:
                low, high = (min(limits), max(limits)) if limits else (0.0, 1.0)
        return (low, high) if high > low else (low - 0.5, low + 0.5)

    def _range(self, axis: int) -> Range:
        """What an axis shows: the choice of the user, the room around the box, or everything."""
        low, high = self.whole_range(axis)
        if self.zoomed is not None:
            wanted = self.zoomed[axis]
        elif self.page.axes_follow_box() and self.axis_names[axis] in self.page.inputs:
            row = self.page.inputs.index(self.axis_names[axis])
            boxes = np.array([bounds[row] for _name, _color, bounds in self.page.boxes.shown()])
            first, last = float(boxes[:, 0].min()), float(boxes[:, 1].max())
            size = last - first
            now = self.ranges[axis] if self.ranges else None
            if now and now[0] <= first and last <= now[1] and 1.5 * size <= now[1] - now[0] <= 6.0 * size:
                wanted = now  # the axes stand still while the box is dragged a little
            else:
                wanted = first - size, last + size
        else:
            return low, high
        least = _NARROWEST * (high - low)
        first, last = max(wanted[0], low), min(wanted[1], high)
        return (first, last) if last - first > least else (low, high)

    def zoom_to(self, ranges: Sequence[Range]) -> None:
        """Show these ranges; the page fills them with new samples."""
        before = self.ranges
        self.zoomed = tuple(ranges)
        self.zoomed = tuple(self._range(axis) for axis in range(len(ranges)))
        if list(self.zoomed) == [self.whole_range(axis) for axis in range(len(ranges))]:
            self.zoomed = None
        self._show_ranges(before)

    def reset_view(self) -> None:
        self.reset_axes()

    def reset_axes(self) -> None:
        """Go back to the axes that the page asks for."""
        before, self.ranges = self.ranges, []
        self.zoomed = None
        self._show_ranges(before)

    def _show_ranges(self, before: list[Range]) -> None:
        self.plot()
        if self.ranges != before:
            self.page.sample_soon()

    # -- points ----------------------------------------------------------------------
    def visible_groups(self) -> list[PointGroup]:
        """The groups of the points that the legend shows."""
        page = self.page
        return [
            group for group in point_groups(page.problem.quantities_of_interest, page.qoi_colors, self.samples)
            if group.key not in page.hidden_legend_keys
        ]

    def _draw_points(self, places: np.ndarray) -> None:
        """Draw every design at its place, a row of *places*, and remember it for the mouse."""
        finite = np.all(np.isfinite(places), axis=1)
        shown = np.zeros(finite.size, dtype=bool)
        for group in self.visible_groups():
            mask = group.mask & finite
            if not mask.any():
                continue
            shown |= mask
            points = Points(
                x=places[mask, 0], y=places[mask, 1], symbol=group.symbol, size=group.size,
                pen=pg.mkPen("w", width=0.5), brush=pg.mkBrush(group.color),
            )
            points.setZValue(1)
            self.plot_widget.addItem(points)
        self._marks = places[shown], np.flatnonzero(shown)

    def _on_mouse_moved(self, event: tuple[QtCore.QPointF]) -> None:
        """Tell the values of the design under the mouse."""
        view = self.plot_item.getViewBox()
        places, rows = self._marks
        text = ""
        if rows.size and view.sceneBoundingRect().contains(event[0]):
            mouse, area = view.mapSceneToView(event[0]), view.viewRect()
            distance = np.hypot(
                (places[:, 0] - mouse.x()) * view.width() / area.width(),
                (places[:, 1] - mouse.y()) * view.height() / area.height(),
            )
            nearest = int(np.argmin(distance))
            if distance[nearest] <= _REACH:
                text = describe_design(self.page.problem, self.samples, int(rows[nearest]), self.axis_names)
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), text, self.plot_widget)

    # -- the box ---------------------------------------------------------------------
    def box_rows(self) -> list[int] | None:
        """The rows of the axes in a box; None if an axis shows an output."""
        if not self.shows_only_inputs():
            return None
        return [self.page.inputs.index(name) for name in self.axis_names]

    def editable_box(self) -> list[Range] | None:
        """The ranges of the box that can be dragged, if it is shown alone."""
        rows = self.box_rows()
        if rows is None or self.page.boxes.several:
            return None
        return [(float(low), float(high)) for low, high in self.page.boxes.bounds[rows]]

    def fixed_boxes(self) -> list[tuple[QtGui.QColor, list[Range]]]:
        """Color and ranges of the boxes that are shown together."""
        rows = self.box_rows()
        if rows is None or not self.page.boxes.several:
            return []
        return [
            (QtGui.QColor(color), [(float(low), float(high)) for low, high in bounds[rows]])
            for _name, color, bounds in self.page.boxes.shown()
        ]

    def _box_dragged(self) -> None:
        if not self._drag_timer.isActive():
            self._drag_timer.start()

    def _hand_over_box(self) -> None:
        ranges, rows = self._box_from_plot(), self.box_rows()
        if ranges is not None and rows is not None:
            self.page.edit_box(rows, ranges, self)

    # -- files -----------------------------------------------------------------------
    def save(self) -> None:
        name = "-".join(reversed(self.axis_names))
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Save the chart"), f"{name}.png",
            tr("PNG image (*.png);;SVG image (*.svg);;PDF document (*.pdf)"),
        )
        if path:
            save_file(self, with_ending(path, ".png", ".svg", ".pdf"), self._write)

    def _write(self, path: Path) -> None:
        if path.suffix.lower() == ".png":
            write_picture(chart_picture(self), path)
        else:
            save_plot_vector(self, path)


def _title(names: Sequence[str]) -> str:
    shown = [format_html(name) for name in names]
    if len(shown) == 2:
        return tr("{output} over {input}", output=shown[1], input=shown[0])
    return listed(shown)


def _card_button(text: str, tooltip: str) -> QtWidgets.QToolButton:
    button = QtWidgets.QToolButton()
    button.setText(text)
    button.setToolTip(tooltip)
    button.setFixedHeight(20)
    button.setFocusPolicy(QtCore.Qt.TabFocus)
    button.setStyleSheet(
        "QToolButton { background: transparent; color: #555555; border: 1px solid transparent;"
        " padding: 0 6px; border-radius: 3px; font-size: 11px; }"
        " QToolButton:hover { background: #eef0f3; }"
        " QToolButton:focus { border-color: #1a62c0; }"
        " QToolButton:disabled { color: #b0b6bb; }"
    )
    return button
