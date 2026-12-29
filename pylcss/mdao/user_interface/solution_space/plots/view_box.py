# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Zoom a plot with the mouse: drag a rectangle, turn the wheel, double-click to go back."""

from __future__ import annotations

from collections.abc import Callable

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["Points", "ZoomBox", "wheel_scrolls"]

_LEAST_DRAG = 6  # pixels; a shorter drag is a click with an unsteady hand


def wheel_scrolls(view: QtWidgets.QWidget, modifiers: QtCore.Qt.KeyboardModifier) -> bool:
    """Whether the wheel moves the page around the plot instead of zooming the plot."""
    if modifiers & QtCore.Qt.ControlModifier:
        return False
    parent = view.parentWidget()
    while parent is not None:
        if isinstance(parent, QtWidgets.QScrollArea):
            return parent.verticalScrollBar().maximum() > 0
        parent = parent.parentWidget()
    return False


class Points(pg.ScatterPlotItem):
    """Designs that leave every click to the plot, so that a double-click on one resets the view."""

    def mouseClickEvent(self, ev) -> None:  # noqa: N802 - pyqtgraph API
        ev.ignore()


class ZoomBox(pg.ViewBox):
    """Asks for new ranges with ``zoom_to`` and for the first ones with ``reset``."""

    def __init__(self, zoom_to: Callable[[QtCore.QRectF], None], reset: Callable[[], None]) -> None:
        super().__init__(enableMenu=False)
        self._zoom_to, self._reset = zoom_to, reset
        self.setMouseEnabled(False, False)
        self.rbScaleBox.setPen(pg.mkPen("#1a62c0", width=1))
        self.rbScaleBox.setBrush(pg.mkBrush(26, 98, 192, 35))

    def mouseDragEvent(self, ev, axis=None) -> None:  # noqa: N802 - pyqtgraph API
        ev.accept()
        if ev.button() == QtCore.Qt.MiddleButton:
            moved = self.mapSceneToView(ev.lastScenePos()) - self.mapSceneToView(ev.scenePos())
            self._zoom_to(self.viewRect().translated(moved))
        elif ev.button() == QtCore.Qt.LeftButton:
            if not ev.isFinish():
                self.updateScaleBox(ev.buttonDownPos(), ev.pos())
                return
            self.rbScaleBox.hide()
            area = QtCore.QRectF(ev.buttonDownPos(), ev.pos()).normalized()
            if max(area.width(), area.height()) >= _LEAST_DRAG:
                self._zoom_to(self.childGroup.mapRectFromParent(area))

    def wheelEvent(self, ev, axis=None) -> None:  # noqa: N802 - pyqtgraph API
        view = self.getViewWidget()
        if view is None or wheel_scrolls(view, ev.modifiers()):
            ev.ignore()
            return
        ev.accept()
        factor = 1.0015 ** -ev.delta()
        center, area = self.mapSceneToView(ev.scenePos()), self.viewRect()
        self._zoom_to(QtCore.QRectF(
            center.x() - (center.x() - area.left()) * factor,
            center.y() - (center.y() - area.top()) * factor,
            area.width() * factor,
            area.height() * factor,
        ))

    def mouseClickEvent(self, ev) -> None:  # noqa: N802 - pyqtgraph API
        if ev.button() == QtCore.Qt.LeftButton and ev.double():
            ev.accept()
            self._reset()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:  # noqa: N802 - Qt API
        event.ignore()  # the menu belongs to the card
