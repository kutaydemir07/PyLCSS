# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The monitored values and the residuals of a run while it goes on."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.study.result_tables import chart_widget
from pylcss.translation import tr
from pylcss.user_interface.report.charts import Chart

from .tables import monitor_charts, residual_chart

__all__ = ["RunCharts"]


class RunCharts(QtWidgets.QWidget):
    """Two charts below the 3D view: one kind of result, which the user chooses, and the residuals."""

    close_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ResultTables")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self._run: Mapping[str, Any] = {}
        self._drawn: dict[str, tuple[Chart, pg.PlotWidget]] = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)
        head = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel(tr("Running"))
        title.setObjectName("PageTitle")
        head.addWidget(title)
        head.addSpacing(12)
        self.choice = QtWidgets.QComboBox()
        self.choice.setAccessibleName(tr("Quantity of the chart"))
        self.choice.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.choice.currentIndexChanged.connect(lambda _index: self._draw())
        head.addWidget(self.choice)
        head.addStretch(1)
        close = QtWidgets.QPushButton(tr("Close"))
        close.setAccessibleName(tr("Close tables and charts"))
        close.clicked.connect(self.close_requested)
        head.addWidget(close)
        layout.addLayout(head)
        self._places = {name: QtWidgets.QVBoxLayout() for name in ("values", "residuals")}
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(16)
        for place in self._places.values():
            row.addLayout(place, 1)
        layout.addLayout(row, 1)
        self.choice.hide()

    def show_run(self, run: Mapping[str, Any]) -> None:
        """Draw the state that the solver has reached."""
        self._run = run
        charts = monitor_charts(run["quantities"], steady=run["steady"])
        titles = [chart.title for chart in charts]
        if titles != [self.choice.itemText(row) for row in range(self.choice.count())]:
            chosen = self.choice.currentText()
            with QtCore.QSignalBlocker(self.choice):
                self.choice.clear()
                self.choice.addItems(titles)
                self.choice.setCurrentIndex(max(titles.index(chosen) if chosen in titles else 0, 0))
        self.choice.setVisible(bool(titles))
        self._draw(charts)

    def _draw(self, charts: Sequence[Chart] | None = None) -> None:
        run = self._run
        if not run:
            return
        if charts is None:
            charts = monitor_charts(run["quantities"], steady=run["steady"])
        self._show("values", next((chart for chart in charts if chart.title == self.choice.currentText()), None))
        self._show("residuals", next(iter(residual_chart(run["residuals"], steady=run["steady"], limit=run.get("limit"))), None))

    def _show(self, place: str, chart: Chart | None) -> None:
        """Give the plot its new values; it is only built again for other curves, so a zoom stays."""
        old = self._drawn.get(place)
        if old is not None and chart is not None and self._same(old[0], chart):
            for item, curve in zip(old[1].getPlotItem().listDataItems(), chart.curves):
                item.setData(np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float))
            if chart.y_range:
                old[1].setYRange(*chart.y_range)
            self._drawn[place] = chart, old[1]
            return
        if old is not None:
            self._places[place].removeWidget(old[1])
            old[1].deleteLater()
            del self._drawn[place]
        if chart is not None:
            plot = chart_widget(chart)
            self._places[place].addWidget(plot)
            self._drawn[place] = chart, plot

    @staticmethod
    def _same(old: Chart, new: Chart) -> bool:
        return old.title == new.title and [curve.name for curve in old.curves] == [curve.name for curve in new.curves]

    def apply_theme(self, _theme: str) -> None:
        for _chart, plot in self._drawn.values():
            plot.deleteLater()
        self._drawn.clear()
        self._draw()
