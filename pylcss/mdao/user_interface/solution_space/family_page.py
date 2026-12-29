# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The range of every product variant and the range that all variants share."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.solution_space import FamilyResult
from pylcss.translation import tr
from pylcss.user_interface.common.chart_picture import picture_actions
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.theme_manager import COLORS

from .colors import color_of
from .limits import range_text, with_unit

__all__ = ["FamilyPage"]

_COMMON = "#1a7f37"  # the green of good designs
_CARD_WIDTH = 400  # pixels that a card needs at least
_ROW, _AXIS = 34, 56  # pixels for a variant, and for the axis below them
_BAR = 0.42  # height of a bar, in rows
_LONGEST_NAME = 24


class FamilyPage(QtWidgets.QScrollArea):
    """One card per design variable, with one bar per variant."""

    def __init__(self) -> None:
        super().__init__()
        self.cards: list[FamilyCard] = []
        self.setWidgetResizable(True)
        self.setObjectName("PlotArea")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        content = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(content)
        self._grid.setContentsMargins(0, 8, 0, 0)
        self._grid.setSpacing(10)
        self._grid.setAlignment(QtCore.Qt.AlignTop)
        self.setWidget(content)
        self._empty = EmptyStateOverlay(
            self.viewport(), tr("No product family yet.\nAdd the variants on the right, then press Compute."),
            lambda: not self.cards,
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._arrange()

    def show_family(self, variables: Sequence[Mapping[str, Any]], result: FamilyResult) -> None:
        self.clear()
        self.cards = [FamilyCard(row, variable, result) for row, variable in enumerate(variables)]
        self._arrange()
        self._empty.refresh()

    def clear(self) -> None:
        for card in self.cards:
            self._grid.removeWidget(card)
            card.hide()
            card.deleteLater()
        self.cards = []

    def _arrange(self) -> None:
        """Place as many cards side by side as there is room for."""
        while self._grid.count():
            self._grid.takeAt(0)
        columns = max(1, min(self.viewport().width() // _CARD_WIDTH, len(self.cards)))
        for index, card in enumerate(self.cards):
            self._grid.addWidget(card, *divmod(index, columns), QtCore.Qt.AlignTop)
        for column in range(self._grid.columnCount()):
            self._grid.setColumnStretch(column, 1 if column < columns else 0)


class FamilyCard(QtWidgets.QWidget):
    def __init__(self, row: int, variable: Mapping[str, Any], result: FamilyResult) -> None:
        super().__init__()
        self.setObjectName("PlotCard")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        title = QtWidgets.QLabel(with_unit(variable["name"], variable))
        title.setObjectName("GroupTitle")
        low, high = result.common[row]
        self.answer = QtWidgets.QLabel(
            tr("Common range {range}, commonality {value:.2f}", range=range_text(low, high),
               value=result.commonality[row])
            if low <= high else tr("No common range")
        )
        self.answer.setStyleSheet(f"color: {COLORS['chart_fg']};")
        self.view = _RangeChart({name: box[row] for name, box in result.variants.items()}, (low, high))
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 8, 8)
        layout.setSpacing(2)
        for widget in (title, self.answer, self.view):
            layout.addWidget(widget)
        actions = picture_actions(self, lambda: variable["name"])
        for widget in (self, self.view):
            widget.addActions(actions)
            widget.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)


class _RangeChart(pg.PlotWidget):
    """A bar per variant with its limits beside it; the common range is a band behind them."""

    def __init__(self, ranges: Mapping[str, Sequence[float]], common: tuple[float, float]) -> None:
        super().__init__(enableMenu=False)
        self.setBackground(COLORS["chart_bg"])
        self.setMouseEnabled(False, False)
        self.setFixedHeight(_ROW * len(ranges) + _AXIS)
        plot = self.getPlotItem()
        plot.hideButtons()
        plot.showGrid(x=True, y=False, alpha=0.15)
        plot.showAxis("right")
        rows = [(len(ranges) - 1 - index, name, *sides) for index, (name, sides) in enumerate(ranges.items())]
        plot.getAxis("left").setTicks([[(y, _short(name)) for y, name, _low, _high in rows]])
        plot.getAxis("right").setTicks([[
            (y, range_text(low, high)) for y, _name, low, high in rows
        ]])
        for side in ("left", "right", "bottom"):
            axis = plot.getAxis(side)
            axis.setTextPen(COLORS["chart_fg"])
            axis.setPen(COLORS["chart_fg"] if side == "bottom" else None)
            axis.enableAutoSIPrefix(False)
            if side != "bottom":
                axis.setStyle(tickLength=0)
        if common[0] <= common[1]:
            fill = QtGui.QColor(_COMMON)
            fill.setAlpha(45)
            plot.addItem(pg.LinearRegionItem(common, movable=False, brush=fill, pen=pg.mkPen(_COMMON, width=1.5)))
        plot.addItem(pg.BarGraphItem(
            x0=[low for _y, _name, low, _high in rows], width=[high - low for _y, _name, low, high in rows],
            y=[y for y, *_rest in rows], height=_BAR, brush=color_of(0), pen=pg.mkPen(color_of(0), width=1),
        ))
        first, last = min(low for *_rest, low, _high in rows), max(high for *_rest, high in rows)
        margin = 0.06 * (last - first) or 0.5
        self.setRange(xRange=(first - margin, last + margin), yRange=(-0.6, len(rows) - 0.4), padding=0)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802 - Qt API
        event.ignore()  # the page scrolls


def _short(name: str) -> str:
    return name if len(name) <= _LONGEST_NAME else f"{name[:_LONGEST_NAME - 1]}\u2026"
