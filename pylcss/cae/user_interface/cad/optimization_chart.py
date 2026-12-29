# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Chart of the designs that a shape or size optimization has tried."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.cad.optimization_run import DesignVariable, OptimizationRun, Response, trial_state
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, series_color


class TrialChart(QtWidgets.QWidget):
    """One result or design variable of every trial, over the trial number or another quantity."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, compact: bool = False) -> None:
        super().__init__(parent)
        self._compact = compact
        self._run: OptimizationRun | None = None
        self.y_choice, self.x_choice = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.y_choice.setAccessibleName(tr("Quantity of the chart"))
        self.x_choice.setAccessibleName(tr("Horizontal axis"))
        for combo in (self.y_choice, self.x_choice):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.currentIndexChanged.connect(self._draw)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        for side in ("left", "bottom"):
            # The units are in the labels; an automatic "(x0.001)" would contradict them.
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.legend = QtWidgets.QLabel()
        self.legend.setWordWrap(True)
        self.legend.setObjectName("FieldHint")
        choices = QtWidgets.QHBoxLayout()
        choices.addWidget(self.y_choice, 1)
        if not compact:
            choices.addWidget(QtWidgets.QLabel(tr("over")))
            choices.addWidget(self.x_choice, 1)
            choices.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(choices)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.legend)
        if compact:
            self.plot.setFixedHeight(170)
            self.plot.setMouseEnabled(False, False)
            # The wheel scrolls the page, not the chart.
            self.plot.wheelEvent = lambda event: event.ignore()

    def show_run(self, run: OptimizationRun) -> None:
        """Show the trials of *run*; the chosen quantities stay."""
        self._run = run
        columns = [*run.responses, *run.variables]
        for combo, entries in ((self.y_choice, columns), (self.x_choice, [None, *columns])):
            row, names = combo.currentIndex(), [tr("Trial") if entry is None else entry.name for entry in entries]
            blocker = QtCore.QSignalBlocker(combo)
            if names != [combo.itemText(i) for i in range(combo.count())]:
                combo.clear()
                combo.addItems(names)
                row = 0
            combo.setCurrentIndex(max(0, row))
            del blocker
        self._draw()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.StyleChange and self._run is not None:
            self._draw()

    def _columns(self) -> tuple[Response | DesignVariable, Response | DesignVariable | None]:
        columns = [*self._run.responses, *self._run.variables]
        over = 0 if self._compact else self.x_choice.currentIndex()
        return columns[self.y_choice.currentIndex()], None if over <= 0 else columns[over - 1]

    def _draw(self, *_args) -> None:
        if self._run is None or self.y_choice.currentIndex() < 0:
            return
        run, plot, colors = self._run, self.plot, COLORS
        quantity, over = self._columns()
        plot.clear()
        plot.setBackground(colors["bg_panel"])
        plot.showGrid(x=False, y=True, alpha=0.12)
        for side, text in (("left", "" if self._compact else quantity.label),
                           ("bottom", tr("Trial") if over is None else over.label)):
            axis = plot.getAxis(side)
            axis.setPen(colors["border"])
            axis.setTextPen(colors["text_dim"])
            plot.setLabel(side, text, color=colors["text_dim"])
        # Trials have whole numbers.
        step = next((step for step in (1, 2, 5, 10, 20, 50) if len(run.trials) <= 8 * step), 100)
        plot.getAxis("bottom").setTickSpacing(*(() if over else (step, 1)))
        points = [(trial, trial["eval"] if over is None else over.of(trial), quantity.of(trial)) for trial in run.trials]
        points = [(trial, float(x), y) for trial, x, y in points if x is not None and y is not None]
        within = [point for point in points if point[0].get("feasible")]
        others = [point for point in points if not point[0].get("feasible")]
        if over is None and getattr(quantity, "is_objective", False) and within:
            self._draw_best(within, points[-1][1], quantity)
        self._draw_points(others, None, colors["text_dim"], 7)
        self._draw_points(within, series_color(0), series_color(0), 7)
        number = run.run.get("selected_evaluation")
        self._draw_points([point for point in points if point[0]["eval"] == number], None, colors["text_main"], 13)
        self._draw_limits(quantity, colors)
        self._fit(quantity, points)
        self._describe(within, others)

    def _draw_best(self, within: list, last: float, quantity: Response) -> None:
        """The best design so far as steps."""
        numbers = np.array([x for _trial, x, _y in within])
        values = np.array([y for _trial, _x, y in within])
        best = np.maximum.accumulate(values) if quantity.key == "frequency_hz" else np.minimum.accumulate(values)
        edges = np.append(numbers, max(last, numbers[-1]) + 1e-6)
        self.plot.plot(edges, best, stepMode="center", pen=pg.mkPen(series_color(0), width=2))

    def _draw_points(self, points: list, fill: str | None, line: str, size: int) -> None:
        if not points:
            return
        item = pg.ScatterPlotItem(
            x=[x for _trial, x, _y in points], y=[y for _trial, _x, y in points], data=[trial for trial, _x, _y in points],
            size=size, symbol="o", pen=pg.mkPen(line, width=1.5 if size < 10 else 2),
            brush=pg.mkBrush(fill) if fill else pg.mkBrush(None), hoverable=True, hoverSize=size + 3,
            tip=lambda x, y, data: self._tip(data))
        self.plot.addItem(item)

    def _draw_limits(self, quantity: Response | DesignVariable, colors: Mapping[str, str]) -> None:
        if isinstance(quantity, DesignVariable):
            lines = [(quantity.low, tr("Lower bound")), (quantity.high, tr("Upper bound"))]
        else:
            lines = [(quantity.limit, tr("Limit"))] if quantity.limit else []
        for value, name in lines:
            self.plot.addItem(pg.InfiniteLine(
                pos=value, angle=0, pen=pg.mkPen(colors["danger"], width=1, style=QtCore.Qt.PenStyle.DashLine), label=name,
                labelOpts={"position": 0.96, "color": colors["text_dim"], "anchors": [(1, 1), (1, 1)]}))

    def _fit(self, quantity: Response | DesignVariable, points: list) -> None:
        """Show most of the trials; single designs far off do not press the others together."""
        self.plot.enableAutoRange(axis="x")
        values = np.array([y for _trial, _x, y in points] or [0.0])
        low, high = np.percentile(values, [25, 75])
        reach = 1.5 * (high - low)  # the usual rule for outliers (Tukey)
        shown = [value for value in values if low - reach <= value <= high + reach]
        shown += [value for value in (quantity.of(self._run.baseline), quantity.of(self._run.selected)) if value is not None]
        shown += ([quantity.low, quantity.high] if isinstance(quantity, DesignVariable)
                  else [quantity.limit] if quantity.limit else [])
        low, high = float(min(shown)), float(max(shown))
        self.plot.setYRange(low, high if high > low else low + max(abs(low), 1.0) * 0.1, padding=0.08)

    def _describe(self, within: list, others: list) -> None:
        colors = COLORS
        marks = []
        if within:
            marks.append(f"<span style='color:{series_color(0)}'>●</span> {tr('Limits met')}")
        if others:
            marks.append(f"<span style='color:{colors['text_dim']}'>○</span> {tr('Limits not met')}")
        marks.append(f"<span style='color:{colors['text_main']}'>◎</span> {tr('Selected')}")
        self.legend.setText("&nbsp;&nbsp; ".join(marks))

    def _tip(self, trial: Mapping[str, Any]) -> str:
        run = self._run
        lines = [tr("Baseline") if trial["eval"] == 0 else tr("Trial {number}", number=trial["eval"]), tr("Limits: {state}", state=trial_state(trial))]
        for column in (*run.responses, *run.variables):
            value = column.of(trial)
            if value is not None:
                lines.append(f"{column.name}: {format_number(value)} {column.unit}".rstrip())
        return "\n".join(lines)
