# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a search proceeds: charts of the designs it compared."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.choices import choose, chosen

from .charts import ChartCard, Curve, FrontChart, HistoryChart
from .result_rows import titled, value_with_unit
from .run_record import RunHistory, RunSnapshot, limits_of, name_of, size_of_limits

__all__ = ["ProgressView"]

_ALL, _SUM = "all", "sum"
_SHOWN_ROOM = 100.0  # percent; a limit farther away does not matter
_TWO_COLUMNS = 640  # pixels that two charts next to each other need
_CHART_HEIGHT = 200


class ProgressView(QtWidgets.QScrollArea):
    """The front of a Pareto search, or the history of any other one."""

    def __init__(self) -> None:
        super().__init__()
        waiting = tr("Run the optimization to see its progress here.")
        self.objective = HistoryChart(tr("Objective"), waiting)
        self.variables = HistoryChart(tr("Design variables"), waiting)
        self.constraints = HistoryChart(tr("Constraints"), waiting)
        self.front = FrontChart(waiting)
        self.combo_objective = _chooser(self.objective, self._draw_objective)
        self.combo_variable = _chooser(self.variables, self._draw_variables)
        self.combo_constraint = _chooser(self.constraints, self._draw_constraints)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(content)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.front, 0, 0, 1, 2)
        layout.addWidget(self.objective, 1, 0, 1, 2)
        for column in range(2):
            layout.setColumnStretch(column, 1)
        for chart in self.charts:
            chart.setMinimumHeight(_CHART_HEIGHT)
        self._layout = layout
        self.setWidget(content)
        self.setWidgetResizable(True)
        self.setObjectName("PlotArea")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._run: RunSnapshot | None = None
        self._limit_sizes: Mapping[str, tuple[float, float]] = {}
        self.history = RunHistory()
        self.reset()

    @property
    def charts(self) -> tuple[ChartCard, ...]:
        return self.objective, self.variables, self.constraints, self.front

    # -- content -------------------------------------------------------------------
    def reset(self) -> None:
        self._run, self.history = None, RunHistory()
        self._arrange()
        self._draw()

    def begin(self, run: RunSnapshot) -> None:
        """Prepare for the designs of a new run."""
        self._run, self.history = run, RunHistory()
        entries = [(name_of(item), item["name"]) for item in run.objectives]
        if run.weighted:
            entries.insert(0, (tr("Weighted sum of objectives"), _SUM))
        _fill(self.combo_objective, entries)
        for combo, items in (
            (self.combo_variable, run.variables),
            (self.combo_constraint, run.limited),
        ):
            entries = [(name_of(item), item["name"]) for item in items]
            _fill(combo, [(tr("All"), _ALL), *entries] if len(entries) > 1 else entries)
        if run.pareto:
            self.front.set_columns([(name_of(item), titled(item)) for item in run.objectives])
        self._arrange()
        self._draw()

    def add(self, reports: Sequence[Mapping[str, Any]]) -> None:
        """Designs of the running search, as ``OptimizationRun`` reports them."""
        for report in reports:
            self.history.add(report["evaluations"], report["design"])
        latest = reports[-1]
        self._limit_sizes = latest["limit_sizes"]
        if latest["front"]:
            self.show_front(latest["front"])
        self._draw()

    def show_history(
        self, history: RunHistory, limit_sizes: Mapping[str, tuple[float, float]]
    ) -> None:
        self.history, self._limit_sizes = history, limit_sizes
        self._draw()

    def show_front(self, front: Sequence[Mapping[str, Any]]) -> None:
        self.front.show_designs(_objective_values(self._run, front))

    def _arrange(self) -> None:
        pareto = self._run is not None and self._run.pareto
        limited = self._run is None or bool(self._run.limited)
        side_by_side = limited and self.width() >= _TWO_COLUMNS
        self._layout.addWidget(self.variables, 2, 0, 1, 1 if side_by_side else 2)
        if side_by_side:
            self._layout.addWidget(self.constraints, 2, 1)
        else:
            self._layout.addWidget(self.constraints, 3, 0, 1, 2)
        # Only now, because a chart without a place would open as a window of its own.
        self.front.setVisible(pareto)
        self.objective.setVisible(not pareto)
        self.variables.setVisible(not pareto)
        self.constraints.setVisible(not pareto and limited)
        below = not pareto and limited and not side_by_side
        for row, used in enumerate((pareto, not pareto, not pareto, below)):
            self._layout.setRowStretch(row, int(used))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._arrange()

    # -- drawing -------------------------------------------------------------------
    def _draw(self) -> None:
        if self._run is not None and self._run.pareto:
            return
        self._draw_objective()
        self._draw_variables()
        self._draw_constraints()

    def _draw_objective(self) -> None:
        history, choice = self.history, chosen(self.combo_objective)
        if not len(history):
            self.objective.show_curves([], [], "")
            return
        broken = np.array(history.violations) > self._run.settings["feasibility_tol"]
        if choice == _SUM:
            title, values = tr("Weighted sum"), history.sum
        else:
            item = _named(self._run.objectives, choice)
            title, values = titled(item), history.objectives[choice]
        self.objective.show_curves(
            history.evaluations, [Curve(title, values)], title, marked=broken
        )

    def _draw_variables(self) -> None:
        history, choice = self.history, chosen(self.combo_variable)
        if not len(history):
            self.variables.show_curves([], [], "")
            return
        x = np.asarray(history.inputs, dtype=float)
        curves, title, levels = [], tr("Position in the range (%)"), []
        for index, item in enumerate(self._run.variables):
            lower, upper = limits_of(item)
            if choice == item["name"]:
                curves, title = [Curve(name_of(item), x[:, index], index)], titled(item)
                levels = [
                    (value_with_unit(item, bound), bound) for bound in (lower, upper)
                ]
            elif choice == _ALL and lower < upper:
                share = 100.0 * (x[:, index] - lower) / (upper - lower)
                curves.append(Curve(name_of(item), share, index))
        self.variables.show_curves(history.evaluations, curves, title, levels=levels)

    def _draw_constraints(self) -> None:
        history, choice = self.history, chosen(self.combo_constraint)
        if not len(history) or not self._run.limited:
            self.constraints.show_curves([], [], "")
            return
        curves, title, levels = [], tr("Room to the limit (%)"), [("", 0.0)]
        for index, item in enumerate(self._run.limited):
            values = np.asarray(history.limited_outputs[item["name"]], dtype=float)
            if choice == item["name"]:
                curves, title = [Curve(name_of(item), values, index)], titled(item)
                levels = [
                    (value_with_unit(item, limit), limit)
                    for limit in limits_of(item)
                    if np.isfinite(limit)
                ]
            elif choice == _ALL:
                room = self._room(item, values)
                curves.append(Curve(name_of(item), np.clip(room, -_SHOWN_ROOM, _SHOWN_ROOM), index))
        self.constraints.show_curves(history.evaluations, curves, title, levels=levels)

    def _room(self, item: Mapping[str, Any], values: np.ndarray) -> np.ndarray:
        """Distance to the closer limit in percent of it; negative if it is violated."""
        lower, upper = limits_of(item)
        sizes = size_of_limits(item, self._limit_sizes)
        room = np.full(len(values), np.inf)
        if np.isfinite(lower):
            room = np.minimum(room, (values - lower) / sizes[0])
        if np.isfinite(upper):
            room = np.minimum(room, (upper - values) / sizes[1])
        return 100.0 * room


def _objective_values(run: RunSnapshot, front: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """One design of the front per row, one objective per column."""
    names = [item["name"] for item in run.objectives]
    return np.array(
        [[design["objectives"][name] for name in names] for design in front], dtype=float
    ).reshape(-1, len(names))


def _named(items: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any]:
    return next(item for item in items if item["name"] == name)


def _chooser(chart: ChartCard, draw: Any) -> QtWidgets.QComboBox:
    """A list box in the header of a chart that says what it shows."""
    combo = QtWidgets.QComboBox()
    combo.setAccessibleName(tr("{things} to show", things=chart.lbl_title.text()))
    combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
    combo.currentIndexChanged.connect(lambda _index: (draw(), chart.fit()))
    chart.header.insertWidget(1, combo)
    return combo


def _fill(combo: QtWidgets.QComboBox, entries: Sequence[tuple[str, str]]) -> None:
    """Offer other entries; the one that was chosen stays if it is still there."""
    current = chosen(combo)
    combo.blockSignals(True)
    combo.clear()
    for label, value in entries:
        combo.addItem(label, value)
    choose(combo, current)
    combo.blockSignals(False)
    combo.setVisible(len(entries) > 1)
