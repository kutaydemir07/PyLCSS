# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The small card that stands for one block on the model canvas.

A card names the kind of the block, its variable and one fact about it.  Everything
that can be changed is in the settings column, so a card stays readable and a model
with many blocks still fits the window.
"""

from __future__ import annotations

from NodeGraphQt.constants import PortEnum
from NodeGraphQt.qgraphics.node_base import NodeItem
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr_name
from pylcss.user_interface.common.language import draw_line
from pylcss.user_interface.common.theme_manager import COLORS, FONT_FAMILIES

__all__ = ["BlockCard"]

_MIN_WIDTH, _MAX_WIDTH, _MIN_HEIGHT = 156, 250, 66
_PADDING = 12
_PORT_PITCH = 20
_LINES = (("kind", 11, "text_dim", QtGui.QFont.Normal),
          ("name", 13, "text_main", QtGui.QFont.DemiBold),
          ("detail", 12, "text_soft", QtGui.QFont.Normal))


def _font(pixels: int, weight: QtGui.QFont.Weight) -> QtGui.QFont:
    font = QtGui.QFont(FONT_FAMILIES)
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def _value_font() -> QtGui.QFont:
    return _font(12, QtGui.QFont.DemiBold)


class BlockCard(NodeItem):
    """Kind, name and one fact on a plain card; ports are spread along its sides."""

    def __init__(self, name: str = "node", parent=None) -> None:
        super().__init__(name, parent)
        self._text = {"kind": "", "detail": ""}
        self._value, self._is_kept = "", True
        self._text_item.hide()
        self._icon_item.hide()

    def set_texts(self, kind: str, detail: str) -> None:
        self._text = {"kind": kind, "detail": detail}
        if self.scene() is not None:
            self.draw_node()

    def set_value(self, value: str, is_kept: bool) -> None:
        """Show a value in the upper right corner, in red if it is outside its limits."""
        if (value, is_kept) != (self._value, self._is_kept):
            self._value, self._is_kept = value, is_kept
            if self.scene() is not None:
                self.draw_node()

    def _lines(self):
        texts = {**self._text, "name": tr_name(self.name)}
        for key, pixels, role, weight in _LINES:
            yield texts[key], _font(pixels, weight), role

    # -- size and placement ----------------------------------------------------
    def _calc_size_horizontal(self) -> tuple[float, float]:
        widths = [QtGui.QFontMetricsF(font).horizontalAdvance(text) for text, font, _role in self._lines()]
        if self._value:
            widths[0] += _PADDING + QtGui.QFontMetricsF(_value_font()).horizontalAdvance(self._value)
        widest = max(widths)
        width = min(_MAX_WIDTH, max(_MIN_WIDTH, widest + 2 * _PADDING + 4))
        ports = max(len(self.inputs), len(self.outputs))
        return width, max(_MIN_HEIGHT, ports * _PORT_PITCH + 14)

    def _draw_node_horizontal(self) -> None:
        self.prepareGeometryChange()
        self._width, self._height = self._calc_size_horizontal()
        self._align_ports_horizontal(0)
        self._x_item.setVisible(bool(self.disabled))
        self.update()

    def _align_ports_horizontal(self, _v_offset) -> None:
        for ports, x in ((self.inputs, 0.0), (self.outputs, self._width)):
            for index, port in enumerate(ports):
                box = port.boundingRect()
                y = self._height * (index + 1) / (len(ports) + 1)
                port.setPos(x - box.width() / 2, y - box.height() / 2)
        self.refresh_port_labels()

    def refresh_port_labels(self) -> None:
        """Name the ports, except those that have the name of the block at the other end."""
        color = QtGui.QColor(COLORS["text_dim"])
        for items, is_input in ((self._input_items, True), (self._output_items, False)):
            for port, label in items.items():
                label.setCacheMode(QtWidgets.QGraphicsItem.NoCache)  # a cached label can stay invisible
                wired = port.connected_ports
                label.setVisible(all(other.name != port.name for other in wired))
                label.setFont(_font(11, QtGui.QFont.Normal))
                label.setDefaultTextColor(color)
                box = label.boundingRect()
                center = port.pos() + port.boundingRect().center()
                x = center.x() - box.width() - 6 if is_input else center.x() + 6
                label.setPos(x, center.y() - box.height() / (1.2 if wired else 2))  # above its wire

    def set_proxy_mode(self, mode) -> None:
        """The card stays the same at every zoom."""

    def align_label(self, h_offset=0.0, v_offset=0.0) -> None:
        """The card paints its texts itself."""

    def _set_text_color(self, color) -> None:
        """Texts follow the theme, not a color stored with the block."""

    # -- painting --------------------------------------------------------------
    def _paint_horizontal(self, painter, option, widget) -> None:
        colors = COLORS
        painter.save()
        painter.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.TextAntialiasing)
        width = 2.0 if self.selected else 1.0
        inset = width / 2
        rect = self.boundingRect().adjusted(inset, inset, -inset, -inset)
        painter.setPen(QtGui.QPen(QtGui.QColor(colors["focus" if self.selected else "outline"]), width))
        painter.setBrush(QtGui.QColor(colors["bg_panel"]))
        painter.drawRoundedRect(rect, 5, 5)

        lines = [(text, font, role, QtGui.QFontMetricsF(font)) for text, font, role in self._lines() if text]
        spacing = 2.0
        y = top = (self._height - sum(line[3].height() for line in lines) - spacing * (len(lines) - 1)) / 2
        for text, font, role, metrics in lines:
            box = QtCore.QRectF(_PADDING, y, self._width - 2 * _PADDING, metrics.height())
            if self._value and y == top:
                box.setRight(box.right() - self._draw_value(painter, box, colors) - _PADDING)
            painter.setFont(font)
            painter.setPen(QtGui.QColor(colors[role]))
            draw_line(painter, box, metrics.elidedText(text, QtCore.Qt.ElideMiddle, box.width()))
            y += metrics.height() + spacing
        painter.restore()

    def _draw_value(self, painter: QtGui.QPainter, line: QtCore.QRectF, colors) -> float:
        """Print the value at the right end of a line and return its width."""
        font = _value_font()
        painter.setFont(font)
        painter.setPen(QtGui.QColor(colors["text_main" if self._is_kept else "danger"]))
        painter.drawText(line, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter | QtCore.Qt.TextDontClip, self._value)
        return QtGui.QFontMetricsF(font).horizontalAdvance(self._value)


# The clickable area of a port is larger than its dot; the library default hides
# close neighbors behind each other.
PortEnum.CLICK_FALLOFF._value_ = 6.0
