# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Chart of an optimization run over its iterations, also while it runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, series_color
from pylcss.user_interface.common.ui_kit import field_hint

from .histories import History, run_histories


class ConvergenceChart(QtWidgets.QWidget):
    """One curve of the run, chosen in a list if there are several."""

    def __init__(self, *, compact: bool = False, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._curves: list[History] = []
        self._compact = compact
        # A chart in the narrow column has its quantity above it, not along the axis.
        self.quantity = field_hint("")
        self.choice = QtWidgets.QComboBox()
        self.choice.setAccessibleName(tr("Quantity of the chart"))
        self.choice.currentIndexChanged.connect(self._draw)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        for side in ("left", "bottom"):
            # The units are in the labels; an automatic "(x0.001)" would contradict them.
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.quantity)
        layout.addWidget(self.choice)
        layout.addWidget(self.plot, 1)
        if compact:
            self.plot.setFixedHeight(150)
            self.plot.setMouseEnabled(False, False)
            # The wheel scrolls the page, not the chart.
            self.plot.wheelEvent = lambda event: event.ignore()

    def show_run(self, run: Mapping[str, Any]) -> None:
        """Draw the curves of *run*; the chosen one stays."""
        self._curves = run_histories(run)
        labels = [curve.label for curve in self._curves]
        if labels != [self.choice.itemText(row) for row in range(self.choice.count())]:
            with QtCore.QSignalBlocker(self.choice):
                self.choice.clear()
                self.choice.addItems(labels)
        self.choice.setVisible(len(labels) > 1)
        self.quantity.setVisible(self._compact and len(labels) == 1)
        self.setVisible(bool(labels))
        self._draw()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.StyleChange:
            self._draw()

    def _draw(self, *_args) -> None:
        plot, row = self.plot, self.choice.currentIndex()
        if not 0 <= row < len(self._curves):
            return
        curve = self._curves[row]
        plot.clear()
        plot.setBackground(COLORS["bg_panel"])
        plot.showGrid(x=False, y=True, alpha=0.12)
        for side in ("left", "bottom"):
            axis = plot.getAxis(side)
            axis.setPen(COLORS["border"])
            axis.setTextPen(COLORS["text_dim"])
        plot.setLabel("bottom", tr("Iteration"), color=COLORS["text_dim"])
        if self._compact:
            self.quantity.setText(curve.label)
        else:
            plot.setLabel("left", curve.label, color=COLORS["text_dim"])
        iterations = np.arange(1, curve.values.size + 1)
        plot.plot(iterations, curve.values, pen=pg.mkPen(series_color(0), width=2), connect="finite")
        if curve.limit:
            plot.addItem(pg.InfiniteLine(
                pos=curve.limit, angle=0, label=tr("Allowable"), labelOpts={"position": 0.12, "color": COLORS["danger"]},
                pen=pg.mkPen(COLORS["danger"], width=1, style=QtCore.Qt.PenStyle.DashLine)))
        plot.setXRange(1, max(curve.values.size, 10), padding=0.02)


__all__ = ["ConvergenceChart"]
