# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The mesh settings and the local element sizes."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import MeshControl
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.ui_kit import field_hint

from . import layouts
from .entries import NumberEdit
from .form_rows import FieldGrid
from .page_base import Page
from .selection_editor import SelectionEditor


class MeshPage(Page):
    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Mesh"))
        form = self.form(self.study.mesh, layouts.mesh_layout(self.study))
        meshes_faces = (self.study.uses_calculix
                        and self.study.mesh.get_property("mesh_type") not in {"Beam", "Truss"})
        # The edges of a 2D model are refined by their curvature.
        if meshes_faces and not self.study.is_plane and any(not part.geometry.is_mesh_source() for part in self.study.parts):
            for control in self.study.mesh_controls:
                self.body.addWidget(self._sizing_editor(control))
            add_sizing = QtWidgets.QPushButton(tr("Add local face sizing"))
            add_sizing.clicked.connect(self._add_sizing)
            self.body.addWidget(add_sizing)

        def mesh_changed(name, _value):
            workbench.mark_dirty("mesh")
            if name == "mesh_type":
                workbench.viewer.face_plane(workbench.faced_axis())
                QtCore.QTimer.singleShot(0, self, workbench.refresh_current_page)

        form.changed.connect(mesh_changed)
        generate = QtWidgets.QPushButton(tr("Generate mesh"))
        generate.clicked.connect(workbench.generate_mesh)
        self.body.addWidget(generate)
        if meshes_faces:
            worst = QtWidgets.QPushButton(tr("Show worst elements"))
            worst.clicked.connect(lambda: workbench.generate_mesh(highlight_worst=True))
            self.body.addWidget(worst)
        self.status = field_hint(workbench.cached_mesh_summary())
        self.body.addWidget(self.status)
        workbench.mesh_status_changed.connect(self._set_mesh_status)

    def _sizing_editor(self, control: MeshControl) -> SelectionEditor:
        """The faces of a local element size, with the size above them."""
        editor = SelectionEditor(self.workbench, control.selection, title=tr_name(control.name), faces_only=True)
        editor.form.changed.connect(lambda key, value: self._sizing_scope_changed(control, key, value))
        size = NumberEdit(control.size_mm, minimum=0.0)
        size.committed.connect(lambda value: self._set_sizing_size(control, value))
        row = FieldGrid()
        row.add_row(tr("Element size (mm)"), size)
        editor.body_layout.insertWidget(0, row)
        remove = QtWidgets.QPushButton(tr("Remove sizing"))
        remove.clicked.connect(lambda: self._remove_sizing(control))
        editor.body_layout.addWidget(remove)
        return editor

    def _add_sizing(self) -> None:
        part = next(p for p in self.study.parts if not p.geometry.is_mesh_source())
        name = self.study.unique_name("Face sizing", (control.name for control in self.study.mesh_controls))
        control = MeshControl(name, part.name, 0.5 * float(self.study.mesh.get_property("element_size")))
        control.selection.set_property("part", part.name)
        self.study.mesh_controls.append(control)
        self.workbench.mark_dirty("mesh")
        self.workbench.refresh_current_page()

    def _set_sizing_size(self, control, value) -> None:
        control.size_mm = value
        self.workbench.mark_dirty("mesh")

    def _sizing_scope_changed(self, control, key, value) -> None:
        if key == "part":
            control.part = value

    def _remove_sizing(self, control) -> None:
        self.study.mesh_controls.remove(control)
        self.workbench.mark_dirty("mesh")
        self.workbench.refresh_current_page()

    def _set_mesh_status(self, text: str) -> None:
        try:
            self.status.setText(text)
        except RuntimeError:
            pass
