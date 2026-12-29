# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The charts of the Sensitivity page."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.sensitivity import SobolResult
from pylcss.translation import tr
from pylcss.user_interface.common.chart_picture import picture_actions
from pylcss.user_interface.common.theme_manager import COLORS, series_color

from .labels import STRONGEST, index_text

__all__ = ["ChartCard", "EffectChart", "InfluenceChart"]

_LEAST_ROWS = 6  # so that the bars of a few inputs are not very thick
_BAR = 0.32


class ChartCard(QtWidgets.QWidget):
    """A chart below its title. The right mouse button copies or saves both as a picture."""

    def __init__(self, chart: _ResultChart) -> None:
        super().__init__()
        self.setObjectName("PlotCard")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 6)
        layout.setSpacing(4)
        self.title = QtWidgets.QLabel()
        self.title.setObjectName("GroupTitle")
        layout.addWidget(self.title)
        layout.addWidget(chart, 1)
        actions = picture_actions(self, self.title.text)
        for widget in (self, chart):
            widget.addActions(actions)
            widget.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)


class _ResultChart(pg.PlotWidget):
    """A chart without zoom that tells the values under the mouse."""

    def __init__(self) -> None:
        super().__init__()
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.setBackground(COLORS["chart_bg"])
        for name in ("left", "bottom"):
            axis = self.getAxis(name)
            axis.enableAutoSIPrefix(False)
            axis.setPen(COLORS["chart_fg"])
            axis.setTextPen(COLORS["chart_fg"])

    def _on_mouse_moved(self, position: QtCore.QPointF) -> None:
        box = self.getViewBox()
        inside = box.sceneBoundingRect().contains(position)
        point = box.mapSceneToView(position)
        self.setToolTip(self._describe(point.x(), point.y()) if inside else "")

    def _describe(self, x: float, y: float) -> str:
        """What the chart shows at a point."""
        raise NotImplementedError


class InfluenceChart(_ResultChart):
    """ST and S1 of the strongest inputs. A click chooses an input."""

    input_chosen = QtCore.Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._result: SobolResult | None = None
        self._rows: list[int] = []  # the input of each row
        self.setLabel("bottom", tr("Share of the variance"))
        self.showGrid(x=True, y=False, alpha=0.15)
        self.invertY(True)  # the most important input is at the top
        self._mark = pg.LinearRegionItem(orientation="horizontal", movable=False, pen=pg.mkPen(None))
        self._legend = self.addLegend(offset=(-10, -10), labelTextColor=COLORS["chart_fg"])
        self.scene().sigMouseClicked.connect(self._on_clicked)

    def show_result(self, result: SobolResult) -> None:
        self.clear()
        self._legend.clear()
        self._result = result
        self._rows = [int(index) for index in result.influential[:STRONGEST]]
        self._mark.setBrush(pg.mkBrush(0, 0, 0, 18))
        self.addItem(self._mark)
        places = np.arange(len(self._rows))
        for offset, shares, spreads, color, name in (
            (-_BAR / 2, result.total, result.total_spread, 0, tr("Total order (ST)")),
            (_BAR / 2, result.first, result.first_spread, 1, tr("First order (S1)")),
        ):
            shares, spreads = np.maximum(shares[self._rows], 0.0), spreads[self._rows]
            bars = pg.BarGraphItem(
                x0=0, y=places + offset, width=shares, height=_BAR, brush=pg.mkBrush(series_color(color)),
                pen=pg.mkPen(COLORS["chart_bg"], width=2),
            )
            self.addItem(bars)
            self.addItem(pg.ErrorBarItem(
                x=shares, y=places + offset, left=np.minimum(spreads, shares), right=spreads, beam=_BAR * 0.4,
                pen=pg.mkPen(COLORS["chart_fg"], width=1),
            ))
            self._legend.addItem(bars, name)
        self.getAxis("left").setTicks([[(row, result.inputs[index]) for row, index in enumerate(self._rows)]])
        self.setYRange(-0.6, max(len(self._rows), _LEAST_ROWS) - 0.4, padding=0)
        furthest = max(np.max(result.total + result.total_spread), np.max(result.first + result.first_spread))
        self.setXRange(0.0, float(furthest), padding=0.02)

    def choose(self, index: int) -> None:
        """Mark the row of an input."""
        self._mark.setVisible(index in self._rows)
        if index in self._rows:
            row = self._rows.index(index)
            self._mark.setRegion((row - 0.45, row + 0.45))

    def _row_at(self, y: float) -> int | None:
        row = int(np.floor(y + 0.5))
        return row if 0 <= row < len(self._rows) else None

    def _on_clicked(self, event) -> None:
        row = self._row_at(self.getViewBox().mapSceneToView(event.scenePos()).y())
        if event.button() == QtCore.Qt.LeftButton and row is not None:
            self.input_chosen.emit(self._rows[row])

    def _describe(self, _x: float, y: float) -> str:
        row, result = self._row_at(y), self._result
        if row is None or result is None:
            return ""
        index = self._rows[row]
        return (f"{result.inputs[index]}\nST {index_text(result.total[index], result.total_spread[index])}\n"
                f"S1 {index_text(result.first[index], result.first_spread[index])}")


class EffectChart(_ResultChart):
    """The mean of the output over the values of one input."""

    def __init__(self) -> None:
        super().__init__()
        self._curve: tuple[np.ndarray, np.ndarray] | None = None
        self.showGrid(x=True, y=True, alpha=0.15)
        self._legend = self.addLegend(offset=(10, 10), labelTextColor=COLORS["chart_fg"])

    def show_effect(self, result: SobolResult, index: int, input_label: str, output_label: str) -> None:
        self.clear()
        self._legend.clear()
        self._curve = None
        self.setLabel("bottom", input_label)
        self.setLabel("left", output_label)
        if result.effects is None:
            return
        effects, logarithmic = result.effects, result.distributions[index] == "logunif"
        self.setLogMode(x=logarithmic, y=False)
        used = np.isfinite(effects.positions[index])
        x, mean, low, high = (values[index, used] for values in (
            effects.positions, effects.mean, effects.low, effects.high))
        places = np.log10(x) if logarithmic else x
        color = QtGui.QColor(series_color(0))
        band = QtGui.QColor(color)
        band.setAlphaF(0.18)
        lower, upper = (pg.PlotCurveItem(places, values, pen=pg.mkPen(None)) for values in (low, high))
        filled = pg.FillBetweenItem(lower, upper, brush=pg.mkBrush(band))
        line = pg.PlotCurveItem(places, mean, pen=pg.mkPen(color, width=2.5), antialias=True)
        for item in (lower, upper, filled, line):
            self.addItem(item)
        band_key = pg.PlotDataItem(pen=pg.mkPen(band, width=10))
        for item, name in ((line, tr("Mean")), (band_key, tr("80% of designs"))):
            self._legend.addItem(item, name)
        self.autoRange(padding=0.03)
        self._curve = places, mean
        self._logarithmic = logarithmic

    def _describe(self, x: float, _y: float) -> str:
        if self._curve is None or not self._curve[0][0] <= x <= self._curve[0][-1]:
            return ""
        value = 10.0**x if self._logarithmic else x
        return tr("Mean {mean:.4g} at {value:.4g}", mean=float(np.interp(x, *self._curve)), value=value)
