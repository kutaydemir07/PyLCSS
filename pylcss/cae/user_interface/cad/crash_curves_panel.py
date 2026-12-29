# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The curves of a crash below the animation, at the same moment."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.theme_manager import COLORS, series_color

from .crash_curves import Chart, CrashHistory, Curve

__all__ = ["CrashCurvesPanel"]

_RAW_COLOR = "#9aa3ab"
_PICTURE_SCALE = 3  # of a saved picture against the screen


def _pen(curve: Curve) -> QtGui.QPen:
    if curve.is_raw:
        return pg.mkPen(_RAW_COLOR, width=1)
    return pg.mkPen(series_color(curve.color), width=2)


class _Swatch(QtWidgets.QWidget):
    """The line of a curve, beside its name."""

    def __init__(self, pen: QtGui.QPen) -> None:
        super().__init__()
        self._pen = pen
        self.setFixedSize(16, 12)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QtGui.QPainter(self)
        painter.setPen(self._pen)
        painter.drawLine(0, 6, self.width(), 6)


class _ChartPage(QtWidgets.QWidget):
    """One chart and beside it the values at the marked moment."""

    time_picked = QtCore.Signal(float)

    def __init__(self, chart: Chart) -> None:
        super().__init__()
        self.chart = chart
        self._time: float | None = None
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 8, 0, 0)
        row.setSpacing(16)
        if not chart.curves:
            empty = QtWidgets.QLabel(chart.missing)
            empty.setObjectName("EmptyState")
            empty.setAlignment(QtCore.Qt.AlignCenter)
            row.addWidget(empty)
            return
        card = QtWidgets.QWidget()
        card.setObjectName("PlotCard")
        card.setAttribute(QtCore.Qt.WA_StyledBackground)
        inside = QtWidgets.QVBoxLayout(card)
        inside.setContentsMargins(8, 8, 12, 4)
        inside.addWidget(self._build_plot())
        row.addWidget(card, 1)
        row.addWidget(self._build_values())

    # -- drawing ---------------------------------------------------------------------
    def _build_plot(self) -> QtWidgets.QWidget:
        chart, ink = self.chart, COLORS["chart_fg"]
        self.plot = pg.PlotWidget(background=COLORS["chart_bg"])
        self.plot.setMenuEnabled(False)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        for side, text in (("bottom", chart.x_label), ("left", chart.y_label)):
            axis = self.plot.getAxis(side)
            axis.enableAutoSIPrefix(False)
            axis.setPen(ink)
            axis.setTextPen(ink)
            self.plot.setLabel(side, text, color=ink)

        self.items: list[pg.PlotDataItem] = []
        self._lines: list[tuple[pg.PlotDataItem | pg.InfiniteLine, QtGui.QPen]] = []
        # The first curves matter most, so they are drawn above the others.
        for depth, curve in enumerate(chart.curves):
            item = self.plot.plot(chart.x, curve.values, pen=_pen(curve), connect="finite")
            item.setZValue(-depth)
            self.items.append(item)
            self._lines.append((item, _pen(curve)))
        if chart.fill:
            area = QtGui.QColor(series_color(chart.curves[0].color))
            area.setAlpha(28)
            self.items[0].setFillLevel(0.0)
            self.items[0].setBrush(area)
        self.level_pen = pg.mkPen(ink, width=1, style=QtCore.Qt.DashLine)
        if chart.level is not None:
            level = pg.InfiniteLine(pos=chart.level[1], angle=0, pen=self.level_pen)
            self.plot.addItem(level)
            self._lines.append((level, self.level_pen))
        self._dots = pg.ScatterPlotItem(size=8, pen=pg.mkPen(COLORS["chart_bg"], width=1.5))
        self._dots.setZValue(20)
        self.plot.addItem(self._dots, ignoreBounds=True)
        self.cursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen(ink, width=1.5),
                                      hoverPen=pg.mkPen(ink, width=3))
        self.cursor.setBounds((float(np.nanmin(chart.x)), float(np.nanmax(chart.x))))
        self.cursor.setZValue(10)
        self.cursor.hide()
        self.plot.addItem(self.cursor, ignoreBounds=True)
        self.cursor.sigDragged.connect(lambda line: self.time_picked.emit(chart.time_at(line.value())))
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.setToolTip(tr("Click, or drag the line, to move the animation"))
        return self.plot

    def _build_values(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(230)
        grid = QtWidgets.QGridLayout(panel)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        def value(text: str, row: int) -> QtWidgets.QLabel:
            label = QtWidgets.QLabel(text)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(label, row, 2, QtCore.Qt.AlignRight)
            return label

        self.moment = QtWidgets.QLabel()
        self.moment.setObjectName("GroupTitle")
        grid.addWidget(self.moment, 0, 0, 1, 3)
        self.values: list[QtWidgets.QLabel] = []
        self.switches: list[QtWidgets.QCheckBox] = []
        for curve, item in zip(self.chart.curves, self.items):
            row = grid.rowCount()
            grid.addWidget(_Swatch(_pen(curve)), row, 0)
            if len(self.chart.curves) > 1:
                name = QtWidgets.QCheckBox(curve.name)
                name.setChecked(True)
                name.setToolTip(tr("Show this curve"))
                name.toggled.connect(item.setVisible)
                name.toggled.connect(lambda _shown: self._show_moment())
                self.switches.append(name)
            else:
                name = QtWidgets.QLabel(curve.name)
            grid.addWidget(name, row, 1)
            self.values.append(value("", row))
        if self.chart.level is not None:
            row = grid.rowCount()
            pen = QtGui.QPen(self.level_pen)
            pen.setColor(self.palette().color(QtGui.QPalette.WindowText))
            grid.addWidget(_Swatch(pen), row, 0)
            level = QtWidgets.QLabel(self.chart.level[0])
            level.setWordWrap(True)
            grid.addWidget(level, row, 1)
            value(self._as_text(self.chart.level[1]), row)
        grid.setRowStretch(grid.rowCount(), 1)
        return panel

    # -- the marked moment --------------------------------------------------------------
    def _on_click(self, event) -> None:
        box = self.plot.getViewBox()
        if event.button() == QtCore.Qt.LeftButton and box.sceneBoundingRect().contains(event.scenePos()):
            self.time_picked.emit(self.chart.time_at(box.mapSceneToView(event.scenePos()).x()))

    def set_time(self, time_ms: float) -> None:
        self._time = float(time_ms)
        if self.isVisible():
            self._show_moment()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._show_moment()

    def _show_moment(self) -> None:
        """Mark the time and write down the value of every curve there."""
        chart = self.chart
        if self._time is None or not chart.curves:
            return
        time_ms = float(np.clip(self._time, chart.time[0], chart.time[-1]))
        x = chart.x_at(time_ms)
        self.moment.setText(tr("At {time} ms", time=f"{time_ms:.2f}"))
        self.cursor.setPos(x)
        self.cursor.show()
        dots = []
        for curve, item, label in zip(chart.curves, self.items, self.values):
            value = float(np.interp(time_ms, chart.time, curve.values))
            label.setText(self._as_text(value))
            if item.isVisible() and not curve.is_raw and np.isfinite(value):
                dots.append({"pos": (x, value), "brush": series_color(curve.color)})
        self._dots.setData(dots)

    def _as_text(self, value: float) -> str:
        digits = 0 if abs(value) >= 1000 else 1 if abs(value) >= 100 else 2
        # Without the sum, a tiny negative number would read "-0.00".
        return f"{round(value, digits) + 0.0:,.{digits}f} {self.chart.unit}"

    # -- pictures ------------------------------------------------------------------------
    def save_picture(self, path: str) -> None:
        """Save the chart with the names of its curves, as a picture or a PDF page.

        The marked moment belongs to the animation and stays out of it.
        """
        head = 58
        size = self.plot.size()
        page = QtCore.QSize(size.width(), size.height() + head)
        if path.lower().endswith(".pdf"):
            target: QtGui.QPagedPaintDevice | QtGui.QImage = QtGui.QPdfWriter(path)
            target.setResolution(96)  # so that a point of the screen is one of the page
            target.setPageSize(QtGui.QPageSize(QtCore.QSizeF(page) / 96.0, QtGui.QPageSize.Inch))
            target.setPageMargins(QtCore.QMarginsF())
        else:
            target = QtGui.QImage(page * _PICTURE_SCALE, QtGui.QImage.Format_RGB32)
            target.setDevicePixelRatio(_PICTURE_SCALE)
            target.fill(QtCore.Qt.white)
        painter = QtGui.QPainter()
        if not painter.begin(target):
            raise OSError(path)
        painter.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.TextAntialiasing)
        self._paint_head(painter)
        marked = self.cursor.isVisible()
        self.cursor.hide()
        self._dots.hide()
        # Lines keep their width in pixels, however large the picture is.
        self._draw_lines_wider(target.devicePixelRatio())
        self.plot.render(painter, QtCore.QRectF(QtCore.QPointF(0, head), QtCore.QSizeF(size)))
        self._draw_lines_wider(1.0)
        self.cursor.setVisible(marked)
        self._dots.setVisible(marked)
        painter.end()
        if isinstance(target, QtGui.QImage) and not target.save(path):
            raise OSError(path)

    def _draw_lines_wider(self, factor: float) -> None:
        for line, pen in self._lines:
            wider = QtGui.QPen(pen)
            wider.setWidthF(pen.widthF() * factor)
            line.setPen(wider)

    def _paint_head(self, painter: QtGui.QPainter) -> None:
        """Title and legend, which the screen shows beside the chart."""
        ink = QtGui.QColor(COLORS["chart_fg"])
        font = QtGui.QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(ink)
        painter.drawText(QtCore.QPointF(12, 22), self.chart.title)
        painter.setFont(self.font())
        lines = [(curve.name, _pen(curve)) for curve, item in zip(self.chart.curves, self.items)
                 if item.isVisible()]
        if self.chart.level is not None:
            lines.append((self.chart.level[0], self.level_pen))
        x = 12.0
        for name, pen in lines:
            pen = QtGui.QPen(pen)
            pen.setCosmetic(False)
            painter.setPen(pen)
            painter.drawLine(QtCore.QPointF(x, 42), QtCore.QPointF(x + 16, 42))
            painter.setPen(ink)
            painter.drawText(QtCore.QPointF(x + 22, 46), name)
            x += 44 + painter.fontMetrics().horizontalAdvance(name)


class CrashCurvesPanel(QtWidgets.QTabWidget):
    """Force, energy, velocity and deceleration of a crash.

    The line in every chart marks the moment that the animation shows. Moving
    it asks for another moment.
    """

    time_requested = QtCore.Signal(float)

    def __init__(self, crash_result: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("SubTabs")
        self.history = CrashHistory(crash_result)
        self.time_ms: float | None = None  # the marked moment
        self._asking = False
        self.pages = [_ChartPage(chart) for chart in self.history.charts()]
        for page in self.pages:
            page.time_picked.connect(self._pick_time)
            self.addTab(page, page.chart.title)

    # -- time -------------------------------------------------------------------------
    def set_playback_time(self, time_ms: float) -> None:
        """Follow the animation; it shows the nearest stored frame to a picked time."""
        if not self._asking:
            self._mark(time_ms)

    def _mark(self, time_ms: float) -> None:
        self.time_ms = time_ms
        for page in self.pages:
            page.set_time(time_ms)

    def _pick_time(self, time_ms: float) -> None:
        self._mark(time_ms)
        self._asking = True
        try:
            self.time_requested.emit(time_ms)
        finally:
            self._asking = False

    # -- files -------------------------------------------------------------------------
    def export_csv(self) -> None:
        """Ask for a file and save every curve as a table."""
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export CSV"), "crash_time_history.csv", tr("CSV files (*.csv)")
        )
        if path:
            save_file(self, with_ending(path, ".csv"), self._write_csv)

    def save_picture(self) -> None:
        """Ask for a file and save the chart in sight."""
        page = self.pages[self.currentIndex()]
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Save picture"), f"{page.chart.file_name}.png", tr("PNG pictures (*.png);;PDF files (*.pdf)")
        )
        if path:
            save_file(self, with_ending(path, ".png", ".pdf"), lambda path: page.save_picture(str(path)))

    def _write_csv(self, path: Path) -> None:
        heads, columns = self.history.table()
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(heads)
            for index in range(max(column.size for column in columns)):
                writer.writerow([f"{column[index]:.6g}" if index < column.size else "" for column in columns])
