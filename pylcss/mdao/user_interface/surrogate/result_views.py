# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The views of a trained surrogate."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.surrogate_modeling.contracts import FloatArray, Metrics
from pylcss.mdao.surrogate_modeling.metrics import weakest_output
from pylcss.translation import percentage, tr, tr_message
from pylcss.user_interface.common.chart_picture import picture_actions
from pylcss.user_interface.common.theme_manager import COLORS, series_color

__all__ = [
    "AccuracyView",
    "ComparisonView",
    "LossView",
    "SamplingView",
    "paint_like_paper",
    "white_card",
]


def _new_plot() -> pg.PlotWidget:
    plot = pg.PlotWidget()
    plot.showGrid(x=True, y=True, alpha=0.15)
    plot.setMenuEnabled(False)
    paint_like_paper(plot)
    return plot


def white_card(plots: QtWidgets.QWidget, title: Callable[[], str]) -> QtWidgets.QWidget:
    """Leave some room around plots, which reach to their edges.

    A right click copies or saves the picture; ``title`` names its file.
    """
    card = QtWidgets.QWidget()
    card.setObjectName("PlotCard")
    card.setAttribute(QtCore.Qt.WA_StyledBackground)
    layout = QtWidgets.QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 8)
    layout.addWidget(plots)
    actions = picture_actions(card, title)
    for widget in (card, plots):
        widget.addActions(actions)
        widget.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
    return card


def paint_like_paper(plot: pg.PlotWidget) -> None:
    """A white background and dark labels in both themes."""
    plot.setBackground(COLORS["chart_bg"])
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen(COLORS["chart_fg"])
        axis.setTextPen(COLORS["chart_fg"])
        axis.enableAutoSIPrefix(False)
    if plot.plotItem.legend is not None:
        plot.plotItem.legend.setLabelTextColor(COLORS["chart_fg"])


def _result_table(columns: Sequence[str], stretched: int) -> QtWidgets.QTableWidget:
    table = QtWidgets.QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(list(columns))
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    header.setSectionResizeMode(stretched, QtWidgets.QHeaderView.Stretch)
    header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
    return table


def _fill_row(table: QtWidgets.QTableWidget, row: int, texts: Sequence[str], bold: bool = False) -> None:
    for column, text in enumerate(texts):
        cell = QtWidgets.QTableWidgetItem(text)
        cell.setToolTip(text)
        if bold:
            font = cell.font()
            font.setBold(True)
            cell.setFont(font)
        table.setItem(row, column, cell)


def _with_share(error: float | None, whole: float) -> str:
    if error is None:  # a result of an earlier version
        return "\u2014"
    if not whole:
        return f"{error:.4g}"
    share = 100 * error / whole
    return f"{error:.4g}  ({percentage(f'{share:.2g}%') if share >= 0.01 else '< ' + percentage('0.01%')})"


def _model_name(item: Mapping[str, Any]) -> str:
    if "model" not in item:
        return tr("Neural network")
    name = tr_message(item["model"])
    return tr("{model}, logarithmic scales", model=name) if item.get("logarithmic") else name


class AccuracyView(QtWidgets.QWidget):
    """The errors of every output, and its predictions over the results of the function."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        self.table = _result_table(
            [tr("Output"), "R\u00b2", "RMSE", tr("Largest error"), tr("Model")], stretched=4
        )
        self.table.setToolTip(
            tr("RMSE is the root mean square error. In brackets: share of the range of the output")
        )
        self.table.currentCellChanged.connect(lambda row, *_others: self._draw(row))
        layout.addWidget(self.table)
        self.plot = _new_plot()
        self.plot.setLabel("left", tr("Surrogate"))
        self.plot.setLabel("bottom", tr("Function"))
        self.points = pg.ScatterPlotItem(
            size=8, pen=None, hoverable=True, hoverSize=11, tip=self._describe
        )
        layout.addWidget(white_card(self.plot, self._name), 1)
        self._metrics: Metrics = {}
        self._designs = np.empty((0, 0))
        self._input_names: Sequence[str] = ()

    def show_result(self, metrics: Metrics, designs: FloatArray, input_names: Sequence[str]) -> None:
        """``designs`` are the inputs of the samples that measured the accuracy."""
        self._metrics, self._designs, self._input_names = metrics, designs, input_names
        outputs = metrics["per_output"]
        self.table.clearContents()
        self.table.setRowCount(len(outputs))
        ranges = np.ptp(np.array(metrics["y_test"]), axis=0)
        for row, item in enumerate(outputs):
            _fill_row(
                self.table,
                row,
                [
                    item["name"],
                    f"{item['R2']:.4f}",
                    _with_share(item["RMSE"], ranges[row]),
                    _with_share(item.get("max_error"), ranges[row]),
                    _model_name(item),
                ],
            )
        rows = min(len(outputs), 6)
        self.table.setFixedHeight(
            self.table.horizontalHeader().sizeHint().height()
            + sum(self.table.rowHeight(row) for row in range(rows))
            + 2 * self.table.frameWidth()
        )
        weakest = outputs.index(weakest_output(metrics))
        self.table.setCurrentCell(-1, -1)
        self.table.setCurrentCell(weakest, 0)

    def _draw(self, output: int) -> None:
        self.plot.clear()
        if not 0 <= output < self.table.rowCount():
            return
        metrics = self._metrics
        actual = np.array(metrics["y_test"])[:, output]
        predicted = np.array(metrics["y_pred"])[:, output]
        limits = [float(actual.min()), float(actual.max())]
        # The points of a perfect surrogate lie on this line.
        self.plot.plot(limits, limits, pen=pg.mkPen(COLORS["chart_fg"], width=1.2))
        color = pg.mkColor(series_color(0))
        if metrics["y_std"] is not None:
            std = np.reshape(metrics["y_std"], (len(actual), -1))[:, output]
            faint = pg.mkColor(color)
            faint.setAlpha(90)
            self.plot.addItem(
                pg.ErrorBarItem(x=actual, y=predicted, height=4 * std, pen=pg.mkPen(faint))
            )
        color.setAlpha(170)
        self.points.setData(x=actual, y=predicted, brush=color, data=np.arange(len(actual)))
        self.plot.addItem(self.points)
        title = metrics["per_output"][output]["name"]
        if metrics["y_std"] is not None:
            title = tr("{name}, bars: \u00b12 standard deviations", name=title)
        self.plot.setTitle(title, color=COLORS["chart_fg"], size="10pt")
        self.plot.autoRange()

    def _name(self) -> str:
        return self.table.item(self.table.currentRow(), 0).text()

    def _describe(self, x: float, y: float, data: int) -> str:
        lines = [
            tr("Function: {value:.5g}", value=x),
            tr("Surrogate: {value:.5g}", value=y),
        ]
        if data < len(self._designs):
            values = zip(self._input_names, self._designs[data])
            lines += [f"{name} = {value:.5g}" for name, value in values]
        return "\n".join(lines)


class ComparisonView(QtWidgets.QWidget):
    """Every model that was tried for the outputs."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.table = _result_table(
            [tr("Output"), tr("Model"), tr("Inputs"), "RMSE"], stretched=2
        )
        self.table.setToolTip(
            tr("The model in use is bold. The errors here only rank the models. The ones on "
               "the Accuracy tab are measured more strictly and are a bit larger.")
        )
        layout.addWidget(self.table)

    def show_result(self, tried: Sequence[Mapping[str, Any]]) -> None:
        self.table.setRowCount(len(tried))
        for row, item in enumerate(tried):
            texts = [
                item["output"],
                _model_name(item),
                ", ".join(item["inputs"]),
                f"{item['rmse']:.4g}",
            ]
            _fill_row(self.table, row, texts, bold=item["used"])


class SamplingView(QtWidgets.QWidget):
    """How the accuracy grew with the samples that were added."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.plot = _new_plot()
        self.plot.setLabel("left", tr("R\u00b2 of the weakest output"))
        self.plot.setLabel("bottom", tr("Samples"))
        self.plot.addLegend(offset=(-10, -10))
        paint_like_paper(self.plot)
        layout.addWidget(white_card(self.plot, lambda: tr("Adaptive sampling")))

    def show_result(self, adaptive: Mapping[str, Any]) -> None:
        self.plot.clear()
        counts, scores = np.array(adaptive["history"], dtype=float).T
        self.plot.plot(
            counts,
            scores,
            pen=pg.mkPen(series_color(0), width=2),
            symbol="o",
            symbolSize=7,
            symbolPen=None,
            symbolBrush=series_color(0),
            name=tr("Surrogate"),
        )
        self.plot.plot(
            counts[[0, -1]],
            [adaptive["target_r2"]] * 2,
            pen=pg.mkPen(series_color(1), width=1.5, style=QtCore.Qt.DashLine),
            name=tr("Target"),
        )
        self.plot.autoRange()


class LossView(QtWidgets.QWidget):
    """The error of the networks while they are trained."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.plot = _new_plot()
        self.plot.setLabel("left", tr("Mean squared error of the scaled outputs"))
        self.plot.setLabel("bottom", tr("Epoch"))
        self.plot.setLogMode(y=True)
        self.plot.addLegend(offset=(-10, 10))
        paint_like_paper(self.plot)
        self._curves = [
            self.plot.plot(pen=pg.mkPen(series_color(index), width=1.5), name=name)
            for index, name in enumerate((tr("Training samples"), tr("Left-out samples")))
        ]
        layout.addWidget(white_card(self.plot, lambda: tr("Training")))
        self.clear()

    def clear(self) -> None:
        self.epochs: list[int] = []
        self.losses: tuple[list[float], list[float]] = ([], [])
        self._draw()

    def add(self, report: Mapping[str, float]) -> None:
        self.epochs.append(int(report["epoch"]))
        for losses, value in zip(self.losses, (report["train"], report["val"])):
            losses.append(float(value))
        self._draw()

    def values(self) -> tuple[list[int], list[float], list[float]]:
        return self.epochs, *self.losses

    def set_values(self, values: Sequence[Sequence[float]]) -> None:
        epochs, *losses = map(list, values)
        self.epochs, self.losses = epochs, tuple(losses)
        self._draw()

    def _draw(self) -> None:
        epochs = np.array(self.epochs, dtype=float)
        # The epochs start again with every network, where the line has to end.
        connected = np.append(np.diff(epochs) > 0, False).astype(np.int32)
        for curve, losses in zip(self._curves, self.losses):
            curve.setData(epochs, np.maximum(losses, 1e-12), connect=connected)
