# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The charts of the Optimization page.

All charts react alike: drag moves the view, the wheel zooms at the pointer, a double
click fits the data, and a right click opens the menu of the chart.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.chart_picture import picture_actions
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.theme_manager import COLORS, THEMES, series_color
from pylcss.user_interface.shell.icons import set_icon

__all__ = ["ChartCard", "Curve", "FrontChart", "HistoryChart"]

_CHOSEN_COLOR = "#d9480f"
_LINES = (QtCore.Qt.SolidLine, QtCore.Qt.DashLine, QtCore.Qt.DotLine)  # for repeated colors
_LARGEST_LEGEND = 150  # pixels
_TOGGLE_KEYS = (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)
_DOTS = 60  # designs; with more the dots would hide the curve


@dataclass(frozen=True)
class Curve:
    name: str
    values: Sequence[float]
    color: int = 0


class _CountAxis(pg.AxisItem):
    """Whole numbers, for evaluations."""

    def tickSpacing(self, low, high, size):  # noqa: N802 - pyqtgraph API
        spacings = [item for item in super().tickSpacing(low, high, size) if item[0] >= 1]
        return spacings or [(1, 0)]

    def tickStrings(self, values, _scale, _spacing):  # noqa: N802 - pyqtgraph API
        return [f"{value:,.0f}" for value in values]


class ChartCard(QtWidgets.QWidget):
    """A plot with a title, room for list boxes, and a menu."""

    def __init__(
        self, title: str, empty_text: str, axes: dict[str, pg.AxisItem] | None = None
    ) -> None:
        super().__init__()
        self.setObjectName("PlotCard")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 6)
        layout.setSpacing(4)
        self.header = QtWidgets.QHBoxLayout()
        self.header.setSpacing(6)
        self.lbl_title = QtWidgets.QLabel(title)
        self.lbl_title.setObjectName("GroupTitle")
        self.header.addWidget(self.lbl_title, 1)
        self.menu = QtWidgets.QMenu(self)
        self.menu.addAction(tr("Fit view")).triggered.connect(lambda _on=False: self.fit())
        self.act_log = self.menu.addAction(tr("Logarithmic axis"))
        self.act_log.setCheckable(True)
        self.act_log.toggled.connect(self._set_log)
        self.menu.addSeparator()
        self.menu.addActions(picture_actions(self, self.lbl_title.text))
        self.menu.aboutToShow.connect(self._refresh_menu)
        self.btn_menu = QtWidgets.QToolButton()
        self.btn_menu.setAccessibleName(tr("Chart menu"))
        self.btn_menu.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.btn_menu.setMenu(self.menu)
        self.btn_menu.setObjectName("ChartMenu")
        set_icon(self.btn_menu, "ph.dots-three", "chart_fg")
        self.header.addWidget(self.btn_menu)
        layout.addLayout(self.header)

        self.plot = pg.PlotWidget(axisItems=axes)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.plot.customContextMenuRequested.connect(
            lambda place: self.menu.exec(self.plot.mapToGlobal(place))
        )
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot_area = QtWidgets.QHBoxLayout()
        self.plot_area.setSpacing(4)
        self.plot_area.addWidget(self.plot, 1)
        layout.addLayout(self.plot_area, 1)
        self._empty = EmptyStateOverlay(self.plot, empty_text, self.is_empty)
        self.plot.setBackground(COLORS["chart_bg"])
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.setPen(COLORS["chart_fg"])
            axis.setTextPen(COLORS["chart_fg"])
            axis.enableAutoSIPrefix(False)
            axis.setStyle(maxTickLevel=1)  # the finest grid lines cost time and show nothing

    def is_empty(self) -> bool:
        raise NotImplementedError

    def set_axis_titles(self, bottom: str, left: str) -> None:
        color = COLORS["chart_fg"]
        self.plot.setLabel("bottom", bottom, color=color)
        self.plot.setLabel("left", left, color=color)

    def fit(self) -> None:
        self.plot.enableAutoRange()

    def _on_click(self, event: Any) -> None:
        if event.double() and event.button() == QtCore.Qt.LeftButton:
            self.fit()

    # -- logarithmic axis ----------------------------------------------------------
    def can_be_logarithmic(self) -> bool:
        return False

    def _refresh_menu(self) -> None:
        self.act_log.setVisible(self.can_be_logarithmic())

    def _set_log(self, on: bool) -> None:
        self.plot.setLogMode(x=False, y=on)
        self.fit()


class HistoryChart(ChartCard):
    """Curves over the evaluations of a run."""

    def __init__(self, title: str, empty_text: str) -> None:
        self._x = np.empty(0)
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._levels: Sequence[tuple[str, float]] = ()
        self._level_lines: list[pg.InfiniteLine] = []
        super().__init__(title, empty_text, {"bottom": _CountAxis("bottom")})
        danger = THEMES["light"]["danger"]
        self._marks = pg.PlotDataItem(
            pen=None, symbol="x", symbolSize=8, symbolPen=pg.mkPen(danger, width=1.5),
            symbolBrush=danger,
        )
        self.lbl_marks = QtWidgets.QLabel("\u2715 " + tr("Constraints not met"))
        self.lbl_marks.setStyleSheet(f"color: {danger};")
        self.lbl_marks.hide()
        self.header.insertWidget(1, self.lbl_marks)
        self._pointer = pg.InfiniteLine(pen=pg.mkPen("#98a1a8", width=1))
        self._pointer.hide()
        self.plot.addItem(self._pointer, ignoreBounds=True)
        self._legend = QtWidgets.QListWidget()
        self._legend.setObjectName("ChartLegend")
        self._legend.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._legend.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._legend.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self._legend.setToolTip(tr("Click a name to hide or show its curve"))
        self._legend.itemClicked.connect(self._toggle)
        self._legend.hide()
        self.plot_area.addWidget(self._legend)
        self._moves = pg.SignalProxy(
            self.plot.scene().sigMouseMoved, rateLimit=30, slot=self._on_move
        )
        self.plot.viewport().installEventFilter(self)
        self._legend.installEventFilter(self)

    def is_empty(self) -> bool:
        return not len(self._x)

    def show_curves(
        self,
        x: Sequence[float],
        curves: Sequence[Curve],
        left_title: str,
        *,
        levels: Sequence[tuple[str, float]] = (),
        marked: Sequence[bool] = (),
    ) -> None:
        """``levels`` are labeled horizontal lines. ``marked`` designs, which violate a
        constraint, get a red cross on the first curve."""
        self._x = np.asarray(x, dtype=float)
        if self.act_log.isChecked() and not self._spans_decades([item.values for item in curves]):
            self.act_log.setChecked(False)
        self.set_axis_titles(tr("Evaluations"), left_title)
        names = [curve.name for curve in curves]
        if names != list(self._curves):
            self._replace_curves(curves)
        for curve in curves:
            self._curves[curve.name].setData(
                self._x,
                np.asarray(curve.values, dtype=float),
                symbol="o" if len(self._x) <= _DOTS else None,
            )
        rows = np.flatnonzero(marked)
        self.lbl_marks.setVisible(bool(len(rows)))
        values = np.asarray(curves[0].values, dtype=float) if len(rows) else rows
        self._marks.setData(self._x[rows], values[rows])
        self._levels = levels
        self._show_levels()
        self._empty.refresh()

    def _replace_curves(self, curves: Sequence[Curve]) -> None:
        for item in (*self._curves.values(), self._marks):
            self.plot.removeItem(item)
        self._curves = {}
        self._legend.clear()
        colors: list[str] = []
        for curve in curves:
            color = series_color(curve.color)
            style = _LINES[colors.count(color) % len(_LINES)]
            colors.append(color)
            self._curves[curve.name] = self.plot.plot(
                pen=pg.mkPen(color, width=2, style=style),
                symbolSize=4,
                symbolBrush=color,
                symbolPen=None,
                antialias=True,
                useCache=False,  # copies of a small dot would look coarse in a saved chart
            )
            entry = QtWidgets.QListWidgetItem(_line_icon(color, style), curve.name)
            entry.setToolTip(curve.name)
            self._legend.addItem(entry)
        self.plot.addItem(self._marks)
        width = self._legend.sizeHintForColumn(0) + self._legend.verticalScrollBar().sizeHint().width()
        self._legend.setFixedWidth(min(width, _LARGEST_LEGEND))
        self._legend.setVisible(len(curves) > 1)
        self.fit()

    def _show_levels(self) -> None:
        for line in self._level_lines:
            self.plot.removeItem(line)
        danger, logarithmic = THEMES["light"]["danger"], self.act_log.isChecked()
        highest = max(
            (np.nanmax(curve.yData, initial=-np.inf) for curve in self._curves.values()),
            default=-np.inf,
        )
        self._level_lines = []
        for label, value in self._levels:
            if logarithmic and value <= 0:
                continue
            below = value >= highest  # above the line the text would leave the chart
            line = pg.InfiniteLine(
                pos=np.log10(value) if logarithmic else value,
                angle=0,
                pen=pg.mkPen(danger, width=1.5, style=QtCore.Qt.DashLine),
                label=label,
                labelOpts={"position": 0.02, "anchors": [(0, not below)] * 2, "color": danger},
            )
            self._level_lines.append(line)
            self.plot.addItem(line)

    def _toggle(self, entry: QtWidgets.QListWidgetItem) -> None:
        curve = self._curves[entry.text()]
        curve.setVisible(not curve.isVisible())
        color = THEMES["light"]["text_main" if curve.isVisible() else "text_disabled"]
        entry.setForeground(QtGui.QColor(color))

    # -- logarithmic axis ----------------------------------------------------------
    def _set_log(self, on: bool) -> None:
        self._show_levels()
        super()._set_log(on)

    def can_be_logarithmic(self) -> bool:
        return self._spans_decades([curve.yData for curve in self._curves.values()])

    @staticmethod
    def _spans_decades(curves: Sequence[Any]) -> bool:
        """Whether a logarithmic axis is possible and would show more."""
        values = np.concatenate([np.asarray(curve, dtype=float) for curve in curves] or [[]])
        lowest = np.nanmin(values, initial=np.inf)
        return bool(0 < lowest <= 0.1 * np.nanmax(values, initial=-np.inf))

    # -- values at the pointer -----------------------------------------------------
    def _on_move(self, arguments: tuple[Any, ...]) -> None:
        place = arguments[0]
        box = self.plot.getViewBox()
        if not len(self._x) or not box.sceneBoundingRect().contains(place):
            self._leave()
            return
        row = int(np.abs(self._x - box.mapSceneToView(place).x()).argmin())
        self._pointer.setPos(self._x[row])
        self._pointer.show()
        lines = [tr("Evaluation {number:,}", number=int(self._x[row]))]
        lines += [
            f"{name}: {curve.yData[row]:.5g}"
            for name, curve in self._curves.items()
            if curve.isVisible()
        ]
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "\n".join(lines), self.plot)

    def _leave(self) -> None:
        if self._pointer.isVisible():
            self._pointer.hide()
            QtWidgets.QToolTip.hideText()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QtCore.QEvent.Leave:
            self._leave()
        elif (
            event.type() == QtCore.QEvent.KeyPress
            and event.key() in _TOGGLE_KEYS
            and self._legend.currentItem() is not None
        ):
            self._toggle(self._legend.currentItem())
            return True
        return super().eventFilter(watched, event)


class FrontChart(ChartCard):
    """Pareto-optimal designs over two of their values. A click picks a design."""

    picked = QtCore.Signal(int)

    def __init__(self, empty_text: str) -> None:
        self._values = np.empty((0, 0))
        self._chosen: int | None = None
        super().__init__(tr("Pareto front"), empty_text)
        self.combo_x, self.combo_y = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for place, (label, combo) in enumerate((("x", self.combo_x), ("y", self.combo_y))):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
            combo.setAccessibleName(
                tr("Horizontal axis") if label == "x" else tr("Vertical axis")
            )
            combo.currentIndexChanged.connect(self._draw)
            name = QtWidgets.QLabel(label)
            name.setObjectName("GroupTitle")
            self.header.insertWidget(1 + 2 * place, name)
            self.header.insertWidget(2 + 2 * place, combo)
        self.points = pg.ScatterPlotItem(
            size=9, brush=series_color(0), pen=pg.mkPen("w"), hoverable=True, tip=self._tip
        )
        self.points.sigClicked.connect(self._pick)
        self.marker = pg.ScatterPlotItem(
            size=16, brush=None, pen=pg.mkPen(_CHOSEN_COLOR, width=2.5)
        )
        self.plot.addItem(self.points)
        self.plot.addItem(self.marker)

    def is_empty(self) -> bool:
        return not len(self._values)

    def set_columns(self, columns: Sequence[tuple[str, str]]) -> None:
        """Name and axis title of the values that the axes can show, at first those of the
        first two."""
        self._values = np.empty((0, len(columns)))
        for index, combo in enumerate((self.combo_x, self.combo_y)):
            with QtCore.QSignalBlocker(combo):
                combo.clear()
                for name, title in columns:
                    combo.addItem(name, title)
                combo.setCurrentIndex(index)
        self._draw()

    def show_designs(self, values: np.ndarray, chosen: int | None = None) -> None:
        """One design per row, one column per title."""
        self._values, self._chosen = values, chosen
        self._draw()

    def choose(self, row: int | None) -> None:
        self._chosen = row
        self._draw_marker()

    def _columns(self) -> list[int]:
        return [self.combo_x.currentIndex(), self.combo_y.currentIndex()]

    def _draw(self) -> None:
        self.set_axis_titles(self.combo_x.currentData(), self.combo_y.currentData())
        if len(self._values):
            self.points.setData(
                pos=self._values[:, self._columns()], data=np.arange(len(self._values))
            )
        else:
            self.points.clear()
        self._draw_marker()
        self._empty.refresh()

    def _draw_marker(self) -> None:
        if self._chosen is None or self._chosen >= len(self._values):
            self.marker.clear()
        else:
            self.marker.setData(pos=self._values[[self._chosen]][:, self._columns()])

    def _tip(self, x: float, y: float, data: int) -> str:
        return (
            f"{tr('Design {number}', number=data + 1)}\n"
            f"{self.combo_x.currentData()}: {x:.5g}\n{self.combo_y.currentData()}: {y:.5g}"
        )

    def _pick(self, _plot: Any, points: Sequence[Any], *_args: Any) -> None:
        if len(points):
            self.picked.emit(int(points[0].data()))


def _line_icon(color: str, style: QtCore.Qt.PenStyle) -> QtGui.QIcon:
    image = QtGui.QPixmap(16, 16)
    image.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(image)
    painter.setPen(QtGui.QPen(QtGui.QColor(color), 2, style, QtCore.Qt.FlatCap))
    painter.drawLine(0, 8, 16, 8)
    painter.end()
    return QtGui.QIcon(image)
