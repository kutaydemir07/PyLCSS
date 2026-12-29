# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Choose the color in which the plots show the designs that violate a limit."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.text_utils import format_html

__all__ = ["ColorDialog"]

_MOST_HEIGHT = 420


class ColorDialog(QtWidgets.QDialog):
    """One field per output; ``colors`` holds the choice."""

    def __init__(self, colors: Mapping[str, str], usual: Mapping[str, str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Colors of the limits"))
        self.colors = dict(colors)
        self._usual = dict(usual)
        self._fields: dict[str, QtWidgets.QPushButton] = {}
        rows = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(rows)
        for name in self.colors:
            field = QtWidgets.QPushButton()
            field.setFixedSize(64, 24)
            field.setAccessibleName(tr("Color of {name}", name=name))
            field.clicked.connect(lambda _checked=False, name=name: self._choose(name))
            self._fields[name] = field
            label = QtWidgets.QLabel(format_html(name))
            label.setBuddy(field)
            form.addRow(label, field)
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        area.setWidget(rows)
        area.setMinimumSize(300, min(rows.sizeHint().height(), _MOST_HEIGHT))
        box = QtWidgets.QDialogButtonBox
        buttons = box(box.Ok | box.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.addButton(tr("Reset"), box.ResetRole).clicked.connect(lambda: self._show(self._usual))
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(area, 1)
        layout.addWidget(buttons)
        self._show(self.colors)

    def _choose(self, name: str) -> None:
        color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self.colors[name]), self, tr("Color of {name}", name=name)
        )
        if color.isValid():
            self._show({name: color.name()})

    def _show(self, colors: Mapping[str, str]) -> None:
        self.colors.update(colors)
        for name, color in self.colors.items():
            self._fields[name].setStyleSheet(
                f"QPushButton {{ background: {color}; border: 1px solid #7a848d; border-radius: 3px; min-width: 0; }}"
                " QPushButton:focus { border: 2px solid palette(highlight); }"
            )
