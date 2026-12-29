# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How the ports and wires on the canvas look. Importing this module applies it."""

from __future__ import annotations

from NodeGraphQt.constants import PortTypeEnum
from NodeGraphQt.qgraphics.node_abstract import AbstractNodeItem
from NodeGraphQt.qgraphics.pipe import PipeItem
from NodeGraphQt.qgraphics.port import PortItem
from PySide6 import QtCore, QtGui

from pylcss.user_interface.common.theme_manager import COLORS

_CLEARANCE = 24.0  # between a block and a wire that runs below it


def _paint_port(port, painter: QtGui.QPainter, _option, _widget) -> None:
    """A small dot: filled once it is connected, larger under the pointer."""
    colors = COLORS
    hovered = bool(port._hovered)
    line = QtGui.QColor(colors["focus" if hovered else "outline"])
    radius = 5.5 if hovered else 4.0
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(line, 1.4))
    painter.setBrush(line if port.connected_pipes else QtGui.QColor(colors["bg_panel"]))
    painter.drawEllipse(port.boundingRect().center(), radius, radius)
    painter.restore()


def _paint_pipe(pipe, painter: QtGui.QPainter, _option, _widget) -> None:
    """A plain curve; wires leave a block on the right, enter on the left and need no arrow."""
    path = pipe.path()
    if path.isEmpty():
        return
    colors = COLORS
    marked = pipe.isSelected() or pipe._active or pipe._highlight
    pen = QtGui.QPen(QtGui.QColor(colors["focus" if marked else "outline"]), 1.8 if marked else 1.4)
    if pipe.disabled():
        pen.setStyle(QtCore.Qt.DashLine)
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawPath(path)
    painter.restore()


def _route_pipe(pipe, start_port, start: QtCore.QPointF, end: QtCore.QPointF, path: QtGui.QPainterPath) -> None:
    """A soft S between two ports; a wire that leads back past its block runs below."""
    if pipe.input_port and pipe.output_port:
        source, target = (port.node.sceneBoundingRect() for port in (pipe.output_port, pipe.input_port))
        if target.left() < source.left():
            forward = start_port.port_type == PortTypeEnum.OUT.value
            below = _free_height(pipe.scene(), target.left(), source.right(), max(source.bottom(), target.bottom()))
            pipe.setPath(_path_back(*((start, end) if forward else (end, start)), below))
            return
    reach = max(abs(end.x() - start.x()) / 2, 36.0)
    if start_port.port_type == PortTypeEnum.IN.value:
        reach = -reach
    path.cubicTo(start + QtCore.QPointF(reach, 0), end - QtCore.QPointF(reach, 0), end)
    pipe.setPath(path)


def _free_height(scene, left: float, right: float, lowest: float) -> float:
    """A height under ``lowest`` at which a wire from ``right`` to ``left`` crosses no block."""
    height = lowest + _CLEARANCE
    rects = [item.sceneBoundingRect() for item in scene.items() if isinstance(item, AbstractNodeItem)]
    for rect in sorted(rects, key=QtCore.QRectF.bottom):
        beside = rect.right() < left or right < rect.left()
        if not beside and rect.top() - _CLEARANCE / 2 < height < rect.bottom() + _CLEARANCE / 2:
            height = rect.bottom() + _CLEARANCE
    return height


def _path_back(start: QtCore.QPointF, end: QtCore.QPointF, below: float) -> QtGui.QPainterPath:
    """Out to the right, back to the left at the height ``below``, and in again."""
    turn = 36.0
    path = QtGui.QPainterPath(start)
    path.cubicTo(start.x() + turn, start.y(), start.x() + turn, below, start.x(), below)
    path.lineTo(end.x(), below)
    path.cubicTo(end.x() - turn, below, end.x() - turn, end.y(), end.x(), end.y())
    return path


# NodeGraphQt makes the ports and wires itself, so its classes get the look.
PortItem.paint = _paint_port
PipeItem.paint = _paint_pipe
PipeItem._draw_path_horizontal = _route_pipe
PipeItem._draw_direction_pointer = lambda pipe: pipe._dir_pointer.hide()
