# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a surrogate depends on each of its inputs."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import math
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.surrogate_modeling.contracts import FloatArray, Metrics
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, series_color

from .result_views import white_card

__all__ = ["ResponseView"]

_POINTS = 61
_COLUMNS = 3
_ROW_HEIGHT = 210


class ResponseView(QtWidgets.QWidget):
    """One plot per input, each through the same design.

    Dragging the line of an input moves the design, and the other plots follow.
    """

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        row = QtWidgets.QHBoxLayout()
        self.combo_output = QtWidgets.QComboBox()
        self.combo_output.setAccessibleName(tr("Output"))
        self.combo_output.currentIndexChanged.connect(self._build)
        row.addWidget(self.combo_output)
        self.lbl_value = QtWidgets.QLabel()
        row.addWidget(self.lbl_value, 1)
        self.btn_midpoint = QtWidgets.QPushButton(tr("Midpoint of the ranges"))
        self.btn_midpoint.clicked.connect(self._to_the_midpoint)
        row.addWidget(self.btn_midpoint)
        layout.addLayout(row)

        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setToolTip(tr("Drag a line to change an input."))
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setWidget(self.plots)
        # The wheel moves the page of plots; they have nothing to zoom into.
        self.plots.wheelEvent = lambda event: event.ignore()
        card = white_card(self.scroll, self.combo_output.currentText)
        self.plots.addActions(card.actions())
        self.plots.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
        layout.addWidget(card, 1)

        self._model: Any = None
        self._inputs: list[_InputPlot] = []

    def show_result(
        self,
        model: Any,
        metrics: Metrics,
        input_names: Sequence[str],
        lower: FloatArray,
        upper: FloatArray,
    ) -> None:
        self._model, self._names = model, list(input_names)
        self._lower, self._upper = np.array(lower, dtype=float), np.array(upper, dtype=float)
        self._per_output = metrics["per_output"]
        self._design = 0.5 * (self._lower + self._upper)
        with QtCore.QSignalBlocker(self.combo_output):
            self.combo_output.clear()
            self.combo_output.addItems([str(item["name"]) for item in self._per_output])
        self._build()

    def clear(self) -> None:
        self._model = None
        self._inputs = []
        self.plots.clear()

    def _build(self) -> None:
        """Make a plot for every input that has an influence on the output."""
        self.plots.clear()
        self.plots.setBackground(COLORS["chart_bg"])
        output = self.combo_output.currentIndex()
        if self._model is None or output < 0:
            return
        used = self._per_output[output].get("inputs", self._names)
        shown = [
            index
            for index, name in enumerate(self._names)
            if name in used and self._upper[index] > self._lower[index]
        ]
        columns = min(_COLUMNS, max(len(shown), 1))
        self._inputs = []
        for number, index in enumerate(shown):
            plot = self.plots.addPlot(*divmod(number, columns))
            values = np.linspace(self._lower[index], self._upper[index], _POINTS)
            part = _InputPlot(plot, self._names[index], index, values)
            part.line.sigDragged.connect(partial(self._moved, index))
            part.line.sigPositionChangeFinished.connect(self._fit_height)
            self._inputs.append(part)
        self.plots.setMinimumHeight(_ROW_HEIGHT * math.ceil(len(shown) / columns))
        self._update()
        self._fit_height()

    def _to_the_midpoint(self) -> None:
        self._design = 0.5 * (self._lower + self._upper)
        self._update()
        self._fit_height()

    def _moved(self, index: int, line: pg.InfiniteLine) -> None:
        self._design[index] = line.value()
        self._update()

    def _fit_height(self) -> None:
        """Give all plots the same scale; it stays while a line is dragged."""
        curves = np.concatenate([part.curve.yData for part in self._inputs] or [[0.0, 1.0]])
        for part in self._inputs:
            part.plot.setYRange(curves.min(), curves.max(), padding=0.1)

    def _update(self) -> None:
        """Predict along every input and at the design itself."""
        output = self.combo_output.currentIndex()
        points = np.tile(self._design, (_POINTS * len(self._inputs) + 1, 1))
        for number, part in enumerate(self._inputs):
            rows = slice(number * _POINTS, (number + 1) * _POINTS)
            points[rows, part.index] = part.values
        mean, std = (
            np.reshape(values, (len(points), -1))[:, output]
            for values in self._model.predict(points, return_std=True)
        )
        for number, part in enumerate(self._inputs):
            rows = slice(number * _POINTS, (number + 1) * _POINTS)
            part.show(mean[rows], std[rows], self._design[part.index])
        name = self._per_output[output]["name"]
        self.lbl_value.setText(
            tr("{name} = {value:.4g}", name=name, value=mean[-1])
            if np.isnan(std[-1])
            else tr("{name} = {value:.4g} \u00b1 {spread:.2g}", name=name, value=mean[-1], spread=2 * std[-1])
        )


class _InputPlot:
    """The curve of one input with a line that can be dragged."""

    def __init__(self, plot: pg.PlotItem, name: str, index: int, values: FloatArray) -> None:
        self.plot, self.index, self.values, self._name = plot, index, values, name
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.showGrid(x=True, y=True, alpha=0.15)
        for side in ("left", "bottom"):
            axis = plot.getAxis(side)
            axis.setPen(COLORS["chart_fg"])
            axis.setTextPen(COLORS["chart_fg"])
            axis.enableAutoSIPrefix(False)
        plot.setXRange(values[0], values[-1], padding=0.02)
        band = pg.mkColor(series_color(0))
        band.setAlpha(45)
        self._edges = [pg.PlotCurveItem(), pg.PlotCurveItem()]
        plot.addItem(pg.FillBetweenItem(*self._edges, brush=band))
        self.curve = plot.plot(pen=pg.mkPen(series_color(0), width=2))
        self.line = pg.InfiniteLine(
            angle=90,
            movable=True,
            bounds=(values[0], values[-1]),
            pen=pg.mkPen(series_color(1), width=2),
            hoverPen=pg.mkPen(series_color(1), width=4),
        )
        plot.addItem(self.line)

    def show(self, mean: FloatArray, std: FloatArray, value: float) -> None:
        self.curve.setData(self.values, mean)
        if np.isfinite(std).all():
            for edge, sign in zip(self._edges, (-2, 2)):
                edge.setData(self.values, mean + sign * std)
        self.line.setValue(value)
        self.plot.setLabel("bottom", f"{self._name} = {value:.4g}")
