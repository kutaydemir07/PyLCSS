# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The plies of a laminate: their layup code, their thickness and a drawing of the stack."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.layup import layup_code, ply_values, read_layup
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.number_input import (
    NumberFormatError, format_number, parse_number_list, show_entry_notice,
)
from pylcss.translation import tr, tr_n
from pylcss.user_interface.common.theme_manager import series_color

from .entries import NumberListEdit
from .form_rows import FieldGrid

_NEW_PLY = 0.125  # mm, a usual prepreg


class _LayupEdit(NumberListEdit):
    def _normalized(self, text: str) -> str:
        try:
            return layup_code(read_layup(text))
        except StudyError as exc:
            raise NumberFormatError(str(exc)) from exc


class StackDrawing(QtWidgets.QWidget):
    """A cut through the laminate: one band per ply, the first one at the bottom."""

    def __init__(self) -> None:
        super().__init__()
        self._plies: list[tuple[float, float]] = []
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)

    def show_plies(self, plies: list[tuple[float, float]]) -> None:
        self._plies = plies
        self.setFixedHeight(min(320, 20 * len(plies)))
        self.setVisible(bool(plies))
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt API
        total = sum(thickness for _angle, thickness in self._plies)
        if total <= 0.0:
            return
        painter = QtGui.QPainter(self)
        text = self.palette().color(QtGui.QPalette.ColorRole.WindowText)
        angles = sorted({abs(angle) for angle, _thickness in self._plies})
        bottom = float(self.height())
        line = painter.fontMetrics().height()
        for angle, thickness in self._plies:
            height = thickness / total * self.height()
            band = QtCore.QRectF(0.0, bottom - height, self.width(), height)
            color = QtGui.QColor(series_color(angles.index(abs(angle))))
            color.setAlpha(70)
            painter.fillRect(band.adjusted(0.0, 0.5, 0.0, -0.5), color)
            if height >= 0.8 * line:
                painter.setPen(text)
                painter.drawText(band.adjusted(8.0, 0.0, -8.0, 0.0), QtCore.Qt.AlignmentFlag.AlignVCenter, f"{angle:g}°")
            bottom -= height


def layup_text(section: Any) -> str:
    """The stack in one line for the report."""
    plies = ply_values(section.get_property("composite_plies"))
    if not plies:
        return tr("None")
    sizes = ", ".join(f"{size:g}" for size in dict.fromkeys(thickness for _angle, thickness in plies))
    return tr("{layup}, plies of {thickness} mm", layup=layup_code([angle for angle, _size in plies]), thickness=sizes)


class LayupEditor(QtWidgets.QWidget):
    """Edits the stored stack, a list of plies with ``angle`` and ``thickness``."""

    def __init__(self, block: Any, commit: Callable[..., None]) -> None:
        super().__init__()
        self._commit = commit
        self._plies: list[dict[str, Any]] = []
        self.code = _LayupEdit()
        self.code.setPlaceholderText("[0/45/-45/90]s")
        self.code.setToolTip(tr("Ply angles in degrees, the bottom ply first. 0° is direction 1 of the material, "
                                "positive angles turn about the shell normal. Empty: one homogeneous wall."))
        self.thickness = NumberListEdit()
        self.thickness.setToolTip(tr("One value for all plies, or one for each ply."))
        self.drawing = StackDrawing()
        self.total = QtWidgets.QLabel()
        self.total.setObjectName("FieldHint")
        rows = FieldGrid()
        rows.add_row(tr("Layup"), self.code)
        self._thickness_label = rows.add_row(tr("Ply thickness (mm)"), self.thickness)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(rows)
        layout.addWidget(self.drawing)
        layout.addWidget(self.total)
        self.code.committed.connect(self._set_code)
        self.thickness.committed.connect(self._set_thickness)
        self.set_value(block.get_property("composite_plies"))

    def set_value(self, value: Any) -> None:
        self._plies = [dict(ply) for ply in value or []]
        plies = ply_values(self._plies)
        thicknesses = [thickness for _angle, thickness in plies]
        one = len(set(thicknesses)) == 1
        self.code.set_value(layup_code([angle for angle, _thickness in plies]))
        self.thickness.set_value(", ".join(f"{number:g}" for number in (thicknesses[:1] if one else thicknesses)))
        for widget in (self.thickness, self._thickness_label, self.total):
            widget.setVisible(bool(plies))
        self.drawing.show_plies(plies)
        self.total.setText(tr_n("{count} ply, {thickness} mm", "{count} plies, {thickness} mm", len(plies),
                                thickness=format_number(sum(thicknesses))))

    def _set_code(self, code: str) -> None:
        angles = read_layup(code)
        old = ply_values(self._plies)
        thicknesses = [thickness for _angle, thickness in old]
        if len(old) != len(angles):
            thicknesses = [thicknesses[0] if len(set(thicknesses)) == 1 else _NEW_PLY] * len(angles)
        self._store([{"angle": angle, "thickness": thickness} for angle, thickness in zip(angles, thicknesses)])

    def _set_thickness(self, text: str) -> None:
        numbers = parse_number_list(text)
        problem = ""
        if not numbers or min(numbers) <= 0.0:
            problem = tr("Every ply needs a thickness above 0.")
        elif len(numbers) not in (1, len(self._plies)):
            problem = tr("{given} thicknesses for {plies} plies.", given=len(numbers), plies=len(self._plies))
        if problem:
            self.set_value(self._plies)
            show_entry_notice(self.thickness, problem)
            return
        if len(numbers) == 1:
            numbers *= len(self._plies)
        self._store([{**ply, "thickness": number} for ply, number in zip(self._plies, numbers)])

    def _store(self, plies: list[dict[str, Any]]) -> None:
        self.set_value(plies)
        self._commit(self._plies, membrane=False)  # A membrane has no plies.


__all__ = ["LayupEditor", "StackDrawing", "layup_text"]
