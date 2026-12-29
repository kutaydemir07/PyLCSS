# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The legend of a result: its colors and their values, at the right edge of the 3D view."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.cad.painted_image import PaintedImage
from pylcss.user_interface.report import ColorScale, typeset

__all__ = ["ColorLegend", "color_scale", "legend_labels"]

_WIDTH, _RIGHT_MARGIN = 150, 10
_STRIP = 22
_HEIGHT_SHARE, _LONGEST = 0.6, 460  # of the strip, by the height of the view
_TEXT, _TITLE_GAP = 11, 8
_LINE = 17  # least distance of two values
_ABOVE, _ABOVE_GAP = 13, 10  # height of the color of the values above the scale, and its distance


def legend_labels(low: float, high: float, count: int) -> list[str]:
    """*count* evenly spaced values, all with the decimals that their distance asks for."""
    values = np.linspace(low, high, count)
    largest = max(abs(low), abs(high))
    if not np.isfinite(largest) or largest == 0.0 or high <= low:
        return [f"{value:.3g}" for value in values]
    if largest >= 1e5 or largest < 1e-3:
        return ["0" if value == 0.0 else typeset(f"{value:.2e}") for value in values]
    decimals = int(np.clip(1 - np.floor(np.log10((high - low) / (count - 1))), 0, 4))
    return [f"{value:.{decimals}f}" for value in values]


def _label_count(colors: int) -> int:
    """With bands every border gets a value, or every second one when there are many."""
    if colors > 24:
        return 6
    return colors + 1 if colors <= 12 else colors // 2 + 1


def color_scale(title: str, low: float, high: float, lut: Any) -> ColorScale:
    """The colors of a lookup table between two values, with their labels."""
    count = lut.GetNumberOfTableValues()
    entries = np.linspace(0, count - 1, count if count <= 24 else 64).round().astype(int)

    def color(rgba) -> str:
        return QtGui.QColor.fromRgbF(*rgba[:3]).name()

    return ColorScale(
        title, [color(lut.GetTableValue(int(entry))) for entry in entries],
        legend_labels(low, high, _label_count(count)),
        above=color(lut.GetAboveRangeColor()) if lut.GetUseAboveRangeColor() else "")


class ColorLegend:
    """Paints a :class:`ColorScale` beside the model, on the layer of a renderer."""

    def __init__(self, view: QtWidgets.QWidget, renderer: Any) -> None:
        self._view = view
        self._picture = PaintedImage()
        self._picture.actor.VisibilityOff()
        self._light = False
        self._painted: tuple | None = None
        self.scale: ColorScale | None = None  # None while no legend is shown
        renderer.AddActor2D(self._picture.actor)
        # The picture follows the size of the view in the same frame.
        renderer.AddObserver("StartEvent", self._on_render_start)

    @property
    def shown(self) -> bool:
        return self.scale is not None

    def show(self, scale: ColorScale) -> None:
        self.scale = scale

    def hide(self) -> None:
        self.scale = None

    def set_light_mode(self, light: bool) -> None:
        self._light = bool(light)

    def _on_render_start(self, _renderer: Any, _event: str) -> None:
        self._picture.actor.SetVisibility(self.shown)
        if self.scale is None:
            return
        ratio = max(float(self._view.devicePixelRatioF()), 1.0)
        height = self._view.height()
        strip = int(min(_HEIGHT_SHARE * height, _LONGEST))
        title = self._title_lines(self.scale.title)
        head = title.height() + _TITLE_GAP + (_ABOVE + _ABOVE_GAP if self.scale.above else 0)
        whole = head + strip + _LINE
        wanted = (self.scale, strip, ratio, self._light)
        if wanted != self._painted:
            self._picture.paint(_WIDTH, whole, ratio, lambda painter: self._paint(painter, title, head, strip))
            self._painted = wanted
        self._picture.place(
            self._view.width() - _WIDTH - _RIGHT_MARGIN, max(0.5 * (height - strip) - _LINE, 0), ratio)

    @staticmethod
    def _font(bold: bool = False) -> QtGui.QFont:
        font = QtGui.QFont(QtWidgets.QApplication.font())
        font.setPixelSize(_TEXT + bold)
        font.setBold(bold)
        return font

    def _title_lines(self, title: str) -> QtCore.QRect:
        """The room of the title, broken into lines of the width of the legend."""
        return QtGui.QFontMetrics(self._font(bold=True)).boundingRect(
            QtCore.QRect(0, 0, _WIDTH, 1000), QtCore.Qt.TextFlag.TextWordWrap, title)

    def _paint(self, painter: QtGui.QPainter, title: QtCore.QRect, head: int, strip: int) -> None:
        scale = self.scale
        painter.setPen(QtGui.QColor("#1f242b") if self._light else QtGui.QColor("#e6ebf5"))
        painter.setFont(self._font(bold=True))
        painter.drawText(QtCore.QRect(0, 0, _WIDTH, title.height()), QtCore.Qt.TextFlag.TextWordWrap, scale.title)
        painter.setFont(self._font())
        beside = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter

        def value(y: float, text: str) -> None:
            painter.drawText(QtCore.QRectF(_STRIP + 9, y - 0.5 * _LINE, _WIDTH - _STRIP - 9, _LINE), beside, text)

        if scale.above:
            top = head - _ABOVE - _ABOVE_GAP
            painter.fillRect(QtCore.QRectF(0, top, _STRIP, _ABOVE), QtGui.QColor(scale.above))
            value(top + 0.5 * _ABOVE, f"> {scale.labels[-1]}")

        borders = np.linspace(head + strip, head, len(scale.colors) + 1).round()
        for color, bottom, top in zip(scale.colors, borders, borders[1:]):
            painter.fillRect(QtCore.QRectF(0, top, _STRIP, bottom - top), QtGui.QColor(color))
        steps = len(scale.labels) - 1
        every = next(step for step in range(1, steps + 1) if steps % step == 0
                     and (strip * step / steps >= _LINE or step == steps))
        for index in range(0, steps + 1, every):
            y = float(np.clip(round(head + strip * (1.0 - index / steps)), head + 0.5, head + strip - 0.5))
            painter.drawLine(QtCore.QPointF(_STRIP + 1, y), QtCore.QPointF(_STRIP + 5, y))
            value(y, scale.labels[index])
