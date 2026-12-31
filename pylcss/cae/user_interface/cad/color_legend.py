# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The legend of a result: its colors and their values, at the right edge of the 3D view."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.cad.painted_image import PaintedImage
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import THEMES
from pylcss.user_interface.report import ColorScale, typeset

__all__ = ["ColorLegend", "color_scale", "legend_labels"]

_WIDTH, _RIGHT_MARGIN = 150, 10
_STRIP = 22
_HEIGHT_SHARE, _LONGEST = 0.6, 460  # of the strip, by the height of the view
_TEXT, _TITLE_GAP = 11, 8
_LINE = 17  # least distance of two values
_OUTSIDE, _OUTSIDE_GAP = 13, 10  # height of the color of the values above or below the scale, and its distance
_GUTTER = 11  # room for the arrow at the left of the strip
_ARROW = "#e5484d"
_PAD = 6  # of the ground behind the legend, also its least distance from the top and the bottom of the view
_GROUND = 0.8  # opacity of that ground, which has the color of the view and is seen only on the model


def _writer(low: float, high: float, count: int) -> Callable[[float], str]:
    """Writes values with the decimals that the distance of *count* values on the scale asks for."""
    largest = max(abs(low), abs(high))
    if not np.isfinite(largest) or largest == 0.0 or high <= low:
        return lambda value: f"{value:.3g}"
    if largest >= 1e5 or largest < 1e-3:
        return lambda value: "0" if value == 0.0 else typeset(f"{value:.2e}")
    decimals = int(np.clip(1 - np.floor(np.log10((high - low) / (count - 1))), 0, 4))
    return lambda value: f"{value:.{decimals}f}"


def legend_labels(low: float, high: float, count: int) -> list[str]:
    """*count* evenly spaced values, all with the same decimals."""
    write = _writer(low, high, count)
    return [write(value) for value in np.linspace(low, high, count)]


def _label_count(colors: int) -> int:
    """With bands every border gets a value, or every second one when there are many."""
    if colors > 24:
        return 6
    return colors + 1 if colors <= 12 else colors // 2 + 1


def color_scale(title: str, low: float, high: float, lut: Any, *,
                lowest: float | None = None, highest: float | None = None, strength: float = 0.0) -> ColorScale:
    """The colors of a lookup table between two values, with their labels.

    *lowest* and *highest* are the ends of the field, which are named where the scale does not reach them.
    *strength* is the yield strength in MPa that a stress is compared with, 0 if there is none.
    """
    count = lut.GetNumberOfTableValues()

    def color(rgba) -> str:
        return QtGui.QColor.fromRgbF(*rgba[:3]).name()

    colors = [color(lut.GetTableValue(entry)) for entry in range(count)]
    labels = legend_labels(low, high, _label_count(count))
    write = _writer(low, high, len(labels))
    below = color(lut.GetBelowRangeColor()) if lut.GetUseBelowRangeColor() else ""
    below_label = "" if not below else f"< {labels[0]}" if lowest is None else tr("min {value}", value=write(lowest))
    above = color(lut.GetAboveRangeColor()) if lut.GetUseAboveRangeColor() else ""
    above_label = ""
    if above == colors[-1]:  # the last color stands for all larger values as well
        above, labels[-1] = "", f"≥ {labels[-1]}"
    elif above:
        above_label = f"> {labels[-1]}" if highest is None else tr("max {value}", value=write(highest))
    return ColorScale(
        title, colors, labels, above=above, above_label=above_label, below=below, below_label=below_label,
        mark=(strength - low) / (high - low) if strength > 0.0 and low <= strength <= high and low < high else None,
        note=tr("Yield strength {value} MPa", value=f"{strength:g}") if strength > 0.0 else "")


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
        title = self._lines(self.scale.title, bold=True)
        head = title.height() + _TITLE_GAP + (_OUTSIDE + _OUTSIDE_GAP if self.scale.above else 0)
        foot = _LINE + (_OUTSIDE + _OUTSIDE_GAP if self.scale.below else 0) + (
            self._lines(self.scale.note).height() if self.scale.note else 0)
        room = height - head - foot - 2 * _PAD
        strip = int(max(min(_HEIGHT_SHARE * height, _LONGEST, room), 2 * _LINE))
        whole = head + strip + foot
        wanted = (self.scale, strip, ratio, self._light)
        if wanted != self._painted:
            self._picture.paint(_GUTTER + _WIDTH + 2 * _PAD, whole + 2 * _PAD, ratio,
                                lambda painter: self._paint(painter, title, head, strip, whole))
            self._painted = wanted
        # The strip is in the middle of the view if the texts above and below it leave the room.
        bottom = max(min(0.5 * (height - strip) - foot, height - whole - _PAD), _PAD)
        left = self._view.width() - _GUTTER - _WIDTH - _RIGHT_MARGIN
        self._picture.place(left - _PAD, bottom - _PAD, ratio)

    @staticmethod
    def _font(bold: bool = False) -> QtGui.QFont:
        font = QtGui.QFont(QtWidgets.QApplication.font())
        font.setPixelSize(_TEXT + bold)
        font.setBold(bold)
        return font

    def _lines(self, text: str, bold: bool = False) -> QtCore.QRect:
        """The room of a text, broken into lines of the width of the legend."""
        return QtGui.QFontMetrics(self._font(bold)).boundingRect(
            QtCore.QRect(0, 0, _WIDTH, 1000), QtCore.Qt.TextFlag.TextWordWrap, text)

    @staticmethod
    def _arrow(painter: QtGui.QPainter, y: float) -> None:
        """An arrow that points at the strip from the left."""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(_ARROW))
        painter.drawPolygon(QtGui.QPolygonF([
            QtCore.QPointF(-3, y), QtCore.QPointF(-_GUTTER, y - 5), QtCore.QPointF(-_GUTTER, y + 5)]))
        painter.restore()

    def _paint(self, painter: QtGui.QPainter, title: QtCore.QRect, head: int, strip: int, whole: int) -> None:
        scale = self.scale
        # A model that is zoomed in lies behind the legend, and its colors would swallow the texts.
        ground = QtGui.QColor(THEMES["light" if self._light else "dark"]["canvas"])
        ground.setAlphaF(_GROUND)
        painter.fillRect(QtCore.QRectF(0, 0, _GUTTER + _WIDTH + 2 * _PAD, whole + 2 * _PAD), ground)
        painter.translate(_PAD + _GUTTER, _PAD)
        painter.setPen(QtGui.QColor("#1f242b") if self._light else QtGui.QColor("#e6ebf5"))
        painter.setFont(self._font(bold=True))
        painter.drawText(QtCore.QRect(0, 0, _WIDTH, title.height()), QtCore.Qt.TextFlag.TextWordWrap, scale.title)
        painter.setFont(self._font())
        beside = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter

        def value(y: float, text: str) -> None:
            painter.drawText(QtCore.QRectF(_STRIP + 9, y - 0.5 * _LINE, _WIDTH - _STRIP - 9, _LINE), beside, text)

        def outside(top: float, color: str, text: str) -> None:
            painter.fillRect(QtCore.QRectF(0, top, _STRIP, _OUTSIDE), QtGui.QColor(color))
            value(top + 0.5 * _OUTSIDE, text)

        end = head + strip
        if scale.above:
            outside(head - _OUTSIDE_GAP - _OUTSIDE, scale.above, scale.above_label)
        if scale.below:
            outside(end + _OUTSIDE_GAP, scale.below, scale.below_label)
            end += _OUTSIDE_GAP + _OUTSIDE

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

        if scale.note:
            top = end + _LINE
            painter.drawText(QtCore.QRect(0, top, _WIDTH, 1000), QtCore.Qt.TextFlag.TextWordWrap, scale.note)
            if scale.mark is not None:
                self._arrow(painter, head + strip * (1.0 - scale.mark))
                self._arrow(painter, top + 0.5 * QtGui.QFontMetrics(self._font()).height())
