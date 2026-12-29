# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose the result and the error of a mesh convergence check, and see what it costs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import psutil
from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.mesh_convergence import PlannedMesh
from pylcss.cae.user_interface.number_input import IntegerSpinBox
from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import set_look

from .entries import NumberEdit
from .form_rows import EntryDialog
from .mesh_convergence_view import followed_label, size_text

_MOST_REFINEMENTS = 4


class MeshConvergenceDialog(EntryDialog):
    """*plan(refinements)* gives the meshes: a coarser one, that of the study and the finer ones."""

    def __init__(self, results: list[dict[str, Any]], chosen: int, plan: Callable[[int], list[PlannedMesh]],
                 singular: bool, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(tr("Mesh convergence"), parent)
        self._plan, self._singular = plan, singular
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText(tr("Run"))
        self.result_box = QtWidgets.QComboBox()
        for entry in results:
            self.result_box.addItem(followed_label(entry), entry)
        self.result_box.setCurrentIndex(chosen)
        self.result_box.setToolTip(tr("Points that are pinned with Probe are in this list too."))
        self.target = NumberEdit(5.0, minimum=0.01, maximum=100.0)
        self.refinements = IntegerSpinBox()
        self.refinements.setRange(1, _MOST_REFINEMENTS)
        self.refinements.setValue(2)
        self.rows.add_row(tr("Result"), self.result_box)
        self.rows.add_row(tr("Allowable error (%)"), self.target)
        self.rows.add_row(tr("Maximum refinements"), self.refinements)
        self._meshes = QtWidgets.QWidget()
        self._warning = QtWidgets.QLabel(tr(
            "The maximum stress is at the edge of a support or at a sharp inner edge, where it grows with "
            "every refinement. Follow another result or a point beside it."))
        self._warning.setWordWrap(True)
        set_look(self._warning, tone="warning")
        layout = self.layout()
        for widget in (self._meshes, self._warning):
            layout.insertWidget(layout.count() - 1, widget)
        self.refinements.valueChanged.connect(self._show_plan)
        self.result_box.currentIndexChanged.connect(self._show_plan)
        self._show_plan()

    def followed(self) -> dict[str, Any]:
        return self.result_box.currentData()

    def _show_plan(self) -> None:
        free = psutil.virtual_memory().available
        meshes = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(meshes)
        grid.setContentsMargins(0, 8, 0, 4)
        grid.setHorizontalSpacing(18)
        grid.setColumnStretch(3, 1)
        right = QtCore.Qt.AlignmentFlag.AlignRight
        for column, text in enumerate((tr("Element size"), tr("Elements"), tr("Time"))):
            header = QtWidgets.QLabel(text)
            header.setEnabled(False)
            grid.addWidget(header, 0, column, right)
        for row, mesh in enumerate(self._plan(self.refinements.value()), start=1):
            own = row == 2
            texts = (size_text(mesh.size_mm), f"{mesh.elements:,}" if own else f"≈ {_round(mesh.elements):,}",
                     "" if own or not mesh.seconds else "≈ " + _time_text(mesh.seconds))
            for column, text in enumerate(texts):
                grid.addWidget(QtWidgets.QLabel(text), row, column, right)
            note = QtWidgets.QLabel(tr("Solved") if own else tr("Only if needed") if row > 3 else "")
            note.setObjectName("FieldHint")
            if mesh.memory_bytes > free:
                note.setText(tr("Can need {needed:.0f} GB of memory", needed=mesh.memory_bytes / 1e9))
                set_look(note, tone="warning")
            grid.addWidget(note, row, 3)
        self.layout().replaceWidget(self._meshes, meshes)
        self._meshes.hide()
        self._meshes.deleteLater()
        self._meshes = meshes
        self._warning.setVisible(self._singular and self.followed()["name"] == "Maximum von Mises stress")


def _round(count: int) -> int:
    """Two digits of an estimated number."""
    return int(float(f"{count:.2g}"))


def _time_text(seconds: float) -> str:
    if seconds < 90.0:
        return tr("{seconds:.0f} s", seconds=max(1.0, float(f"{seconds:.2g}")))
    minutes = seconds / 60.0
    return tr("{minutes:.0f} min", minutes=minutes) if minutes < 90.0 else tr("{hours:.1f} h", hours=minutes / 60.0)


__all__ = ["MeshConvergenceDialog"]
