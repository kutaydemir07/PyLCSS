# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The page of a coordinate system."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.studies.coordinate_systems import face_system, rename_system, set_system, system_basis
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.theme_manager import set_look

from .entries import NumberEdit
from .form_rows import FieldGrid
from .page_base import Page


class VectorEdit(QtWidgets.QWidget):
    """Three numbers in a row."""

    committed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)  # X, Y, Z in Arabic too
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._edits = [NumberEdit(0.0) for _axis in "xyz"]
        for edit in self._edits:
            edit.committed.connect(lambda _value: self.committed.emit())
            layout.addWidget(edit)

    def value(self) -> list[float]:
        return [edit.value() for edit in self._edits]

    def set_value(self, vector: Sequence[float]) -> None:
        for edit, value in zip(self._edits, vector):
            edit.set_value(float(value))


class CoordinateSystemPage(Page):
    """Name, type, origin and axes of a system, which are drawn in the 3D view."""

    def __init__(self, workbench, name: str) -> None:
        super().__init__(workbench, tr("Coordinate system"))
        self.entry: dict[str, Any] = next(
            entry for entry in self.study.coordinate_systems if entry["name"] == name)
        self.name_edit(tr_name(name), self._rename)
        self.kind = QtWidgets.QComboBox()
        for value, label in (("Cartesian", tr("Cartesian")), ("Cylindrical", tr("Cylindrical"))):
            self.kind.addItem(label, value)
        self.kind.activated.connect(self._change_kind)
        self.origin, self.x_axis, self.y_axis, self.axis = (VectorEdit() for _row in range(4))
        for edit in (self.origin, self.x_axis, self.y_axis, self.axis):
            edit.committed.connect(self._store)
        form = FieldGrid()
        form.add_row(tr("Type"), self.kind)
        form.add_row(tr("Origin (mm)"), self.origin, wide=True)
        self._cartesian = [form.add_row(tr("X axis"), self.x_axis, wide=True), self.x_axis,
                           form.add_row(tr("Y axis"), self.y_axis, wide=True), self.y_axis]
        self._cylindrical = [form.add_row(tr("Axis"), self.axis, wide=True), self.axis]
        self.body.addWidget(form)
        self.problem = QtWidgets.QLabel()
        self.problem.setWordWrap(True)
        set_look(self.problem, tone="bad")
        self.body.addWidget(self.problem)
        place = QtWidgets.QPushButton(tr("Take from a face"))
        place.setToolTip(tr("A round face gives its axis, a flat one its normal."))
        place.clicked.connect(lambda: workbench.pick_face(tr("Coordinate system"), self._take_from))
        self.body.addWidget(place)
        remove = QtWidgets.QPushButton(tr("Remove coordinate system"))
        remove.clicked.connect(lambda: workbench.remove_coordinate_system(self.entry["name"]))
        self.body.addWidget(remove)
        self._show()

    def shown(self) -> None:
        self._draw()

    def _show(self) -> None:
        entry = self.entry
        cylindrical = entry.get("kind") == "Cylindrical"
        self.kind.setCurrentIndex(self.kind.findData("Cylindrical" if cylindrical else "Cartesian"))
        for widgets, visible in ((self._cartesian, not cylindrical), (self._cylindrical, cylindrical)):
            for widget in widgets:
                widget.setVisible(visible)
        origin = np.asarray(entry["origin"], dtype=float)
        x, y = (np.asarray(entry[point], dtype=float) - origin for point in ("p1", "p2"))
        self.origin.set_value(origin)
        self.x_axis.set_value(x)
        self.y_axis.set_value(y)
        self.axis.set_value(entry.get("axis") or np.cross(x, y))
        self._draw()

    def _draw(self) -> None:
        """Draw the axes, or say why there are none."""
        try:
            basis = system_basis(self.entry)
        except SolverBackendError as exc:
            self.problem.setText(tr_message(exc))
            self.workbench.viewer.hide_axes()
        else:
            self.problem.setText("")
            self.workbench.viewer.show_axes(
                self.entry["origin"], basis, only_axis=self.entry.get("kind") == "Cylindrical")
        self.problem.setVisible(bool(self.problem.text()))

    # Edits -----------------------------------------------------------------------------------

    def _change_kind(self) -> None:
        self.entry["kind"] = self.kind.currentData()
        self._show()
        self.workbench.mark_dirty("coordinate_systems")

    def _store(self) -> None:
        cylindrical = self.entry.get("kind") == "Cylindrical"
        axes = [self.axis] if cylindrical else [self.x_axis, self.y_axis]
        set_system(self.entry, origin=self.origin.value(), axes=[axis.value() for axis in axes])
        self._draw()
        self.workbench.mark_dirty("coordinate_systems")

    def _take_from(self, face: Any) -> None:
        found = face_system(face)
        self.entry["kind"] = found["kind"]
        set_system(self.entry, origin=found["origin"], axes=found["axes"])
        self._show()
        self.workbench.mark_dirty("coordinate_systems")

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        old, wanted = self.entry["name"], edit.text().strip()
        if wanted and wanted != old:
            others = [entry["name"] for entry in self.study.coordinate_systems if entry is not self.entry]
            rename_system(self.study, old, self.study.unique_name(wanted, others))
            self.workbench.mark_dirty("coordinate_systems")
            QtCore.QTimer.singleShot(
                0, self.workbench, lambda: self.workbench._select(("coordinate_system", self.entry["name"])))
        edit.setText(tr_name(self.entry["name"]))
