# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The tables and charts of a result on the screen: the same ones that its report prints."""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.cad.fea_probe import ProbeReading
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, series_color
from pylcss.user_interface.common.ui_kit import field_hint
from pylcss.user_interface.report import Facts, Table
from pylcss.user_interface.report.charts import Chart, Curve

from .report_charts import result_charts
from .report_results import probe_line_table, result_blocks, solver_history

_LIST_WIDTH = 210
_TABLE_BESIDE_CHART = 400
_CHART_WIDTH = 480
_LEAST_CHART_WIDTH = 320


_PLAIN = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻−\u00a0", "0123456789-- ")
_VALUE = re.compile(r"(<?[+-]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?)\s*([^\d\s,;，、][^\d;,]*[²³⁴]?)?")


def number_and_unit(text: str) -> tuple[str, str]:
    """A printed value as a spreadsheet reads it: "1,648.4 MPa" gives "1648.4" and "MPa".

    Any other text comes back as it is, without a unit.
    """
    plain = re.sub(r"×10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda power: "e" + power[1].translate(_PLAIN), text)
    plain = re.sub(r"^(<?)%(.*)", r"\1\2%", plain)  # Turkish writes "%30.0"
    value = _VALUE.fullmatch(plain.replace("−", "-").replace("\u00a0", " ").strip())
    return (value[1].replace(",", ""), value[2] or "") if value else (text, "")


class ValueTable(QtWidgets.QTableWidget):
    """Rows of text that can be copied into a spreadsheet."""

    def __init__(self, block: Facts | Table) -> None:
        headers = list(getattr(block, "headers", ()))
        super().__init__(len(block.rows), max(map(len, block.rows), default=len(headers)))
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(28)
        if headers:
            self.setHorizontalHeaderLabels(headers)
        else:
            self.horizontalHeader().hide()
        for row, texts in enumerate(block.rows):
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(str(text))
                side = QtCore.Qt.AlignmentFlag.AlignRight if headers and self._is_number(block, column) else (
                    QtCore.Qt.AlignmentFlag.AlignLeft)
                item.setTextAlignment(side | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.setItem(row, column, item)
                if row == 0 and headers:
                    self.horizontalHeaderItem(column).setTextAlignment(side | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.resizeColumnsToContents()
        for column in range(self.columnCount()):
            self.setColumnWidth(column, self.columnWidth(column) + 16)

    def full_width(self) -> int:
        """The width that shows every column."""
        return self.horizontalHeader().length() + self.verticalScrollBar().sizeHint().width()

    @staticmethod
    def _is_number(block: Facts | Table, column: int) -> bool:
        texts = [str(row[column]) for row in block.rows if column < len(row) and str(row[column]) not in {"", "—"}]
        return bool(texts) and all(text.lstrip("+-−<%")[:1].isdigit() for text in texts)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.matches(QtGui.QKeySequence.StandardKey.Copy):
            self.copy_selection()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:  # noqa: N802 - Qt API
        menu = QtWidgets.QMenu(self)
        copy = menu.addAction(tr("Copy"), self.copy_selection)
        copy.setShortcut(QtGui.QKeySequence.StandardKey.Copy)
        copy.setEnabled(bool(self.selectedIndexes()))
        menu.addAction(tr("Copy table"), lambda: self._to_clipboard(self.texts()))
        menu.exec(event.globalPos())

    def copy_selection(self) -> None:
        rows = sorted({index.row() for index in self.selectedIndexes()})
        columns = sorted({index.column() for index in self.selectedIndexes()})
        self._to_clipboard([[self._text(row, column) for column in columns] for row in rows])

    def texts(self) -> list[list[str]]:
        """The headers, if there are any, and all rows."""
        head = [] if self.horizontalHeader().isHidden() else [[
            self.horizontalHeaderItem(column).text() for column in range(self.columnCount())]]
        return head + [[self._text(row, column) for column in range(self.columnCount())]
                       for row in range(self.rowCount())]

    def _text(self, row: int, column: int) -> str:
        return self.item(row, column).text() if self.item(row, column) else ""

    @staticmethod
    def _to_clipboard(rows: Sequence[Sequence[str]]) -> None:
        plain = [[" ".join(filter(None, number_and_unit(text))) for text in row] for row in rows]
        if plain:
            QtGui.QGuiApplication.clipboard().setText("\n".join("\t".join(row) for row in plain))


def chart_widget(chart: Chart) -> QtWidgets.QWidget:
    """Draw a report chart on the screen, where the mouse can zoom and move it."""
    import pyqtgraph as pg

    from pylcss.user_interface.common.plot_axes import NumberAxis

    plot = pg.PlotWidget(background=None, axisItems={side: NumberAxis(side) for side in ("bottom", "left")})
    ink = COLORS["text_dim"]
    for side, label in (("bottom", chart.x_label), ("left", chart.y_label)):
        axis = plot.getAxis(side)
        axis.setPen(ink)
        axis.setTextPen(ink)
        axis.enableAutoSIPrefix(False)  # The label names the unit already.
        plot.setLabel(side, label, color=ink)
    plot.showGrid(x=not chart.bars, y=True, alpha=0.2)
    if len(chart.curves) + len(chart.bars) > 1:  # One curve has the name of the axis.
        _legend_above(plot, ink)
    for curve in chart.curves:
        _draw_curve(plot, curve, ink)
    for index, bars in enumerate(chart.bars):
        place = np.arange(len(bars.values)) + (index - 0.5 * (len(chart.bars) - 1)) * 0.6 / len(chart.bars)
        size = dict(height=0.6 / len(chart.bars), y=place, x0=0, width=list(bars.values)) if chart.lying else dict(
            width=0.6 / len(chart.bars), x=place, height=list(bars.values))
        plot.addItem(pg.BarGraphItem(brush=series_color(bars.color), pen=None, name=bars.name, **size))
    if chart.names:
        plot.getAxis("left" if chart.lying else "bottom").setTicks([list(enumerate(chart.names))])
    if chart.log_y and chart.levels:
        plotted = [np.asarray(curve.y, dtype=float) for curve in chart.curves]
        shown = np.log10(np.concatenate([*(y[y > 0.0] for y in plotted), [value for _name, value in chart.levels]]))
        plot.setYRange(float(shown.min()) - 0.2, float(shown.max()))
    for name, value in chart.levels:
        value = float(np.log10(value)) if chart.log_y else value
        plot.addItem(pg.InfiniteLine(
            pos=value, angle=0, label=name, labelOpts={"position": 0.02, "color": ink, "anchors": [(0, 1), (0, 0)]},
            pen=pg.mkPen(ink, width=1, style=QtCore.Qt.PenStyle.DashLine)))
    if chart.whole_x and chart.curves:
        numbers = sorted({int(x) for curve in chart.curves for x in curve.x})
        step = max(1, len(numbers) // 12)
        plot.getAxis("bottom").setTicks([[(number, str(number)) for number in numbers[::step]]])
    if chart.y_range:
        plot.setYRange(*chart.y_range)
    plot.getPlotItem().setLogMode(y=chart.log_y)
    plot.getViewBox().invertX(chart.falling_x)
    return plot


def _legend_above(plot: Any, ink: str) -> None:
    """Name the curves in a line above the plot, where they cover nothing."""
    import pyqtgraph as pg

    item = plot.getPlotItem()
    item.legend = pg.LegendItem(colCount=6, horSpacing=22, labelTextColor=ink)
    item.layout.removeItem(item.titleLabel)
    item.titleLabel.hide()
    item.layout.addItem(item.legend, 0, 1, QtCore.Qt.AlignmentFlag.AlignLeft)
    item.layout.setRowFixedHeight(0, 26)


def _draw_curve(plot: Any, curve: Curve, quiet: str) -> None:
    import pyqtgraph as pg

    color = quiet if curve.style == "quiet" else series_color(curve.color)
    x, y = np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float)
    line = pg.mkPen(color, width=1 if curve.style == "quiet" else 2)
    looks = {
        "steps": {"pen": line, "stepMode": "right"},
        "marked": {"pen": line, "symbol": "o", "symbolSize": 6, "symbolBrush": color, "symbolPen": None},
        "points": {"pen": None, "symbol": "o", "symbolSize": 8, "symbolBrush": color, "symbolPen": None},
        "hollow": {"pen": None, "symbol": "o", "symbolSize": 8, "symbolBrush": None, "symbolPen": color},
        "star": {"pen": None, "symbol": "star", "symbolSize": 15, "symbolBrush": color, "symbolPen": None},
    }
    plot.plot(x, y, name=curve.name or None, connect="finite", **looks.get(curve.style, {"pen": line}))


class ResultTables(QtWidgets.QWidget):
    """A list of the tables and charts of a result, and the one that is chosen."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.names = QtWidgets.QListWidget()
        self.names.setMaximumWidth(_LIST_WIDTH)
        self.names.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.names.setStyleSheet("QListWidget::item { padding: 6px 8px; border-radius: 4px; }")
        self.pages = QtWidgets.QStackedWidget()
        self.names.currentRowChanged.connect(self.pages.setCurrentIndex)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.addWidget(self.names)
        layout.addWidget(self.pages, 1)

    def show_result(self, payload: Mapping[str, Any], probe: ProbeReading | None = None) -> None:
        """Fill the list and keep the chosen page if the result still has it."""
        chosen = self.names.currentItem().text() if self.names.currentItem() else ""
        blocker = QtCore.QSignalBlocker(self.names)
        self.names.clear()
        while self.pages.count():
            page = self.pages.widget(0)
            self.pages.removeWidget(page)
            page.deleteLater()
        blocks, charts = _all_tables(payload, probe), result_charts(payload, probe)
        for block in blocks:
            self._add_page(block.title, block, [chart for chart in charts if chart.title == block.title])
        named = {block.title for block in blocks}
        for chart in charts:
            if chart.title not in named:
                self._add_page(chart.title, None, [chart])
        del blocker
        # Wide enough for the names, also beside a table with a chart.
        self.names.setMinimumWidth(min(self.names.sizeHintForColumn(0) + 4, _LIST_WIDTH))
        row = next((row for row in range(self.names.count()) if self.names.item(row).text() == chosen), 0)
        self.names.setCurrentRow(row)
        self.pages.setCurrentIndex(row)

    def select(self, title: str) -> None:
        """Show the page of this name, if there is one."""
        for item in self.names.findItems(title, QtCore.Qt.MatchFlag.MatchExactly):
            self.names.setCurrentItem(item)

    def _add_page(self, title: str, block: Facts | Table | None, charts: Sequence[Chart]) -> None:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        if block is not None:
            split.addWidget(ValueTable(block))
        for chart in charts:
            split.addWidget(chart_widget(chart))
            split.widget(split.count() - 1).setMinimumWidth(_LEAST_CHART_WIDTH)
        if block is not None and charts:
            table = split.widget(0)
            table.setMinimumWidth(min(table.full_width(), _TABLE_BESIDE_CHART))
            split.setSizes([table.full_width(), *[_CHART_WIDTH] * len(charts)])
            split.setStretchFactor(0, 0)
        layout.addWidget(split, 1)
        note = getattr(block, "note", "")
        if note:
            layout.addWidget(field_hint(note))
        self.pages.addWidget(page)
        self.names.addItem(title)


def _all_tables(payload: Mapping[str, Any], probe: ProbeReading | None) -> list[Facts | Table]:
    return result_blocks(payload, probe=probe) + probe_line_table(probe) + solver_history(payload)


def write_result_tables(payload: Mapping[str, Any], probe: ProbeReading | None, folder: str | Path) -> int:
    """Write every table to a CSV file of its own and say how many there are."""
    blocks = _all_tables(payload, probe)
    for block in blocks:
        name = "".join(char if char.isalnum() else "_" for char in block.title.lower())
        with open(Path(folder) / f"result_{name}.csv", "w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(_rows_with_units(block))
    return len(blocks)


def _rows_with_units(block: Facts | Table) -> list[list[str]]:
    """The rows of a table, with the units of a column in a column of their own."""
    headers = list(getattr(block, "headers", ()))
    columns: list[list[str]] = []
    for index in range(max(map(len, [headers, *block.rows]))):
        cells = [number_and_unit(str(row[index]) if index < len(row) else "") for row in block.rows]
        head = headers[index : index + 1]
        columns.append([*head, *(number for number, _unit in cells)])
        if any(unit for _number, unit in cells):
            columns.append([*([tr("Unit")] if headers else []), *(unit for _number, unit in cells)])
    return [list(row) for row in zip(*columns)]
