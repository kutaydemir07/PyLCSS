# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Picture of the orientation cube with its axes and the two buttons that roll the view."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui

from .cube_geometry import EDGES, FACE_LABELS, FACES, LABEL_AXES, SCALE, SIZE, CubePose

# Degrees the picture turns clockwise, and the place of the button.
ROLL_BUTTONS = {-90.0: QtCore.QRectF(6, 4, 26, 26), 90.0: QtCore.QRectF(SIZE - 32, 4, 26, 26)}

_ACCENT = QtGui.QColor(48, 145, 225)
_WHITE = QtGui.QColor(255, 255, 255)
_AXES = (
    ("X", (1, 0, 0), QtGui.QColor(229, 96, 84)),
    ("Y", (0, 1, 0), QtGui.QColor(104, 186, 108)),
    ("Z", (0, 0, 1), QtGui.QColor(92, 154, 240)),
)
# Muted blue, green and red for the faces across Z, Y and X.
_FACE_COLORS = ((98, 123, 154), (72, 91, 116), (91, 130, 111), (68, 102, 87), (151, 112, 95), (119, 87, 76))
# Outline of the cube; background, outline and arrow of a button.
_LIGHT = ((52, 63, 79, 230), (246, 248, 251, 235), (105, 119, 138, 150), (63, 76, 94, 255))
_DARK = ((225, 234, 247, 215), (43, 51, 64, 225), (170, 190, 217, 120), (205, 219, 238, 255))


def paint_cube(painter: QtGui.QPainter, pose: CubePose, hovered: tuple | None, light: bool) -> None:
    """Draw everything; *hovered* is the item under the pointer."""
    outline, *button = (QtGui.QColor(*color) for color in (_LIGHT if light else _DARK))
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
    _paint_faces(painter, pose, hovered, outline)
    _paint_edges(painter, pose, hovered, outline)
    if hovered is not None and hovered[0] == "corner":
        painter.setPen(QtGui.QPen(QtGui.QColor(230, 246, 255), 1.0))
        painter.setBrush(_ACCENT)
        painter.drawEllipse(QtCore.QPointF(*pose.corners[hovered[1]]), 5.5, 5.5)
    _paint_axes(painter, pose)
    for angle, place in ROLL_BUTTONS.items():
        _paint_button(painter, place, angle < 0, hovered == ("roll", angle), *button)


def _font(pixels: int, weight: QtGui.QFont.Weight) -> QtGui.QFont:
    font = QtGui.QFont("Segoe UI")
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def _paint_faces(painter, pose, hovered, outline) -> None:
    font = _font(11, QtGui.QFont.DemiBold)
    font.setLetterSpacing(QtGui.QFont.PercentageSpacing, 104)
    painter.setFont(font)
    for index in np.flatnonzero(pose.facing > 1e-6):
        facing = float(pose.facing[index])
        polygon = QtGui.QPolygonF([QtCore.QPointF(*pose.corners[corner]) for corner in FACES[index]])
        shade = (np.array(_FACE_COLORS[index]) * (0.78 + 0.22 * facing)).astype(int).tolist()
        painter.setPen(QtGui.QPen(outline, 1.15, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        painter.setBrush(_ACCENT if hovered == ("face", index) else QtGui.QColor(*shade))
        painter.drawPolygon(polygon)
        _paint_label(painter, pose, index, polygon.boundingRect().center())


def _paint_label(painter, pose, index, center) -> None:
    """The label lies on its face and fades out as the face turns away."""
    opacity = min(1.0, (float(pose.facing[index]) - 0.18) / 0.32)
    if opacity <= 0.0:
        return
    right, up = (pose.on_screen(axis) for axis in LABEL_AXES[index])
    painter.save()
    painter.setTransform(QtGui.QTransform(*right, -up[0], -up[1], center.x(), center.y()), True)
    painter.setOpacity(opacity)
    painter.setPen(_WHITE)
    painter.drawText(QtCore.QRectF(-SCALE, -SCALE, 2 * SCALE, 2 * SCALE), QtCore.Qt.AlignCenter, FACE_LABELS[index])
    painter.restore()


def _paint_edges(painter, pose, hovered, outline) -> None:
    for index, ends in enumerate(EDGES):
        if not pose.is_visible("edge", index):
            continue
        color, width = (_ACCENT, 4.0) if hovered == ("edge", index) else (outline, 1.15)
        painter.setPen(QtGui.QPen(color, width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(*(QtCore.QPointF(*pose.corners[corner]) for corner in ends))


def _paint_axes(painter, pose) -> None:
    """The global directions in the free corner at the bottom left."""
    origin = QtCore.QPointF(21.0, SIZE - 21.0)
    length, gap = 11.0, 5.5
    painter.setFont(_font(9, QtGui.QFont.Bold))
    for name, axis, color in sorted(_AXES, key=lambda entry: float(pose.rotation[2] @ entry[1])):
        direction = QtCore.QPointF(*pose.on_screen(axis))
        painter.setPen(QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.drawLine(origin, origin + direction * length)
        shown = float(np.hypot(direction.x(), direction.y()))
        # The letter of an axis along the line of sight is below the origin, clear of the other two.
        letter = origin + (QtCore.QPointF(8.0, 11.0) if shown < 0.25 else direction * (length + gap / shown))
        painter.drawText(QtCore.QRectF(letter.x() - 6, letter.y() - 6, 12, 12), QtCore.Qt.AlignCenter, name)


def _paint_button(painter, place, to_left, hovered, background, outline, arrow) -> None:
    painter.setPen(QtGui.QPen(_ACCENT if hovered else outline, 1.0))
    painter.setBrush(QtGui.QColor(42, 132, 207) if hovered else background)
    painter.drawRoundedRect(place, 6, 6)
    _paint_roll_arrow(painter, place.center(), to_left, _WHITE if hovered else arrow)


def _paint_roll_arrow(painter, center, to_left, color) -> None:
    """A curved arrow over the top."""
    painter.save()
    painter.translate(center)
    if not to_left:
        painter.scale(-1.0, 1.0)
    start, sweep = -35.0, 245.0
    circle = QtCore.QRectF(-6.0, -5.0, 12.0, 12.0)
    path = QtGui.QPainterPath()
    path.arcMoveTo(circle, start)
    path.arcTo(circle, start, sweep)
    painter.setPen(QtGui.QPen(color, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawPath(path)
    end = path.currentPosition()
    angle = np.radians(start + sweep)
    along = QtCore.QPointF(-np.sin(angle), -np.cos(angle))
    across = QtCore.QPointF(-along.y(), along.x())
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(QtGui.QPolygonF([
        end + along * 3.6, end - along * 1.2 + across * 3.2, end - along * 1.2 - across * 3.2]))
    painter.restore()
