# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A part: its geometry, material and section."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.geometry import BUILT_SOURCES, DEFAULT_CADQUERY_PARAMETERS
from pylcss.cae.studies.model import Part
from pylcss.cae.studies.study_items import BODY_ROLES, DESIGN_SPACE, OBSTACLE, PRESERVED
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.ui_kit import field_hint

from . import layouts
from .entries import ChoiceEntry
from .form_rows import FieldGrid, SectionPanel
from .forms import SettingsForm
from .page_base import Page


_ROLE_HINTS = {
    DESIGN_SPACE: tr("The designs grow inside this body."),
    PRESERVED: tr("This body stays as it is and becomes one piece with every design. Bolt seats, bearing rings and "
                  "other faces with supports and loads belong here."),
    OBSTACLE: tr("The designs stay out of this body, for example a screw with its tool or a moving part."),
}


class PartPage(Page):
    def __init__(self, workbench, part: Part) -> None:
        kind = workbench.study.kind
        super().__init__(workbench, tr("Body") if kind == "generative"
                         else tr("Design space") if kind == "topopt" else tr("Part"))
        self.part = part
        study = self.study
        self.name_edit(tr_name(part.name), self._rename)
        if kind == "generative":
            self._add_role()
        self._add_geometry()
        if study.uses_material and part.role == DESIGN_SPACE:
            self._add_material()
        self._add_section()
        if len(study.parts) > 1:
            self._button(self.body, tr("Remove body") if kind == "generative" else tr("Remove part"),
                         lambda: workbench.remove_item(part))

    @staticmethod
    def _button(layout, text: str, action) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda _checked=False: action())
        layout.addWidget(button)
        return button

    def _add_role(self) -> None:
        """What the body is in a generative study."""
        role = ChoiceEntry(BODY_ROLES, self.part.role)
        role.setAccessibleName(tr("Role"))
        role.committed.connect(self._set_role)
        row = FieldGrid()
        row.add_row(tr("Role"), role)
        self.body.addWidget(row)
        self.body.addWidget(field_hint(_ROLE_HINTS[self.part.role]))

    def _set_role(self, role: str) -> None:
        self.part.role = role
        self.workbench.mark_dirty("parts")
        QtCore.QTimer.singleShot(0, self.workbench.refresh_outline)

    def _add_geometry(self) -> None:
        workbench, part = self.workbench, self.part
        group = SectionPanel(tr("Geometry"))
        self.geometry_form = SettingsForm(
            part.geometry, layouts.geometry_layout(self.study),
            base_dir=workbench.project_dir, code_editor=workbench.edit_code)
        self.geometry_form.changed.connect(self._geometry_changed)
        group.body_layout.addWidget(self.geometry_form)
        if part.geometry.source not in {*BUILT_SOURCES, "FreeCAD Part"}:  # a saved FreeCAD file is read at once
            self._button(group.body_layout, tr("Reload file"), lambda: workbench.reload_part_file(part))
        self.split_bodies_button = self._button(
            group.body_layout, tr("Split bodies"), lambda: workbench.split_part_into_bodies(part))
        self.split_bodies_button.setToolTip(
            tr("Make a part of every body in this CAD file, so that each has its own material and connections."))
        self.refresh_split_bodies_button()
        if part.geometry.source == "FreeCAD Part":
            self._button(group.body_layout, tr("Open in FreeCAD"), lambda: workbench.open_in_freecad(part))
        self.body.addWidget(group)

    def _add_material(self) -> None:
        group = SectionPanel(tr("Material"))
        self.material_form = SettingsForm(self.part.material, layouts.material_layout(self.study))
        self.material_form.changed.connect(lambda *_: self.workbench.mark_dirty("material"))
        group.body_layout.addWidget(self.material_form)
        self.body.addWidget(group)

    def _add_section(self) -> None:
        section = layouts.section_of(self.study, self.part)
        if section is None:
            return
        title, settings, fields = section
        group = SectionPanel(title)
        self.section_form = SettingsForm(settings, fields)
        self.material_form.changed.connect(lambda *_: self.section_form.refresh_visibility())
        self.section_form.changed.connect(lambda *_: self.workbench.mark_dirty("material"))
        group.body_layout.addWidget(self.section_form)
        self.body.addWidget(group)

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        self.workbench.rename_part(self.part, edit.text())
        edit.setText(tr_name(self.part.name))

    def _is_one_body_of_a_file(self) -> bool:
        index = self.part.geometry.get_property("solid_index")
        return index is not None and int(index) >= 0

    def refresh_split_bodies_button(self) -> None:
        count = self.workbench.cached_part_solid_count(self.part)
        splits = (count > 1 and not self.study.single_part and self.part.geometry.source == "CAD File"
                  and not self._is_one_body_of_a_file())
        if splits:
            self.split_bodies_button.setText(tr("Split bodies ({count})", count=count))
        self.split_bodies_button.setVisible(splits)

    # -- another geometry ----------------------------------------------------------------
    def _geometry_changed(self, name: str, value) -> None:
        geometry = self.part.geometry
        if name in {"source", "filepath"}:
            self._forget_picked_entities()
        if name == "source":
            parameters = str(geometry.get_property("parameters") or "").strip()
            if value == "FreeCAD Part" and parameters == DEFAULT_CADQUERY_PARAMETERS.strip():
                geometry.set_property("parameters", "")
            elif value == "CadQuery Script" and not parameters:
                geometry.set_property("parameters", DEFAULT_CADQUERY_PARAMETERS)
            # The page shows different fields and buttons for each source.
            QtCore.QTimer.singleShot(0, self.workbench.refresh_current_page)
        elif name == "filepath" and self._is_one_body_of_a_file():
            geometry.set_property("solid_index", -1, push_undo=False)
            self.geometry_form.refresh_values()
            self.geometry_form.refresh_visibility()
        if name in {"source", "filepath"} and str(geometry.get_property("filepath") or "").strip():
            self.workbench.request_multibody_split(self.part)  # does nothing for other sources
        self.workbench.mark_dirty("geometry", part=self.part)

    def _forget_picked_entities(self) -> None:
        """The numbers of picked faces mean other faces in another geometry."""
        picked = [selection for selection in self.study.selections()
                  if selection.get_property("part") == self.part.name and selection.picked_indices()]
        for selection in picked:
            selection.set_picked_entities([])
        if picked:
            self.workbench.timeline.add_event(
                tr("{name}: check the picked faces, edges and vertices, because the "
                   "geometry has changed.", name=tr_name(self.part.name)))

    def shown(self) -> None:
        self.refresh_split_bodies_button()
        self.workbench.preview_part(self.part)
