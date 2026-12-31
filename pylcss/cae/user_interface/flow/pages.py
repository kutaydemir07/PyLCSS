# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The pages of a CFD study: flow region, fluid, boundary conditions, mesh and analysis."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.solver_backends.openfoam.runtime import parallel_issue
from pylcss.cae.studies.cfd import CUSTOM_FLUID, INSIDE, apply_region
from pylcss.cae.studies.conditions import FLOW_BOUNDARY_TYPES, WALL, FlowBoundarySettings
from pylcss.cae.studies.model import MeshControl
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.cae.user_interface.study.entries import NumberEdit
from pylcss.cae.user_interface.study.form_rows import FieldGrid, SectionPanel
from pylcss.cae.user_interface.study.forms import SettingsForm
from pylcss.cae.user_interface.study.page_base import Page, show_rows, value_rows
from pylcss.cae.user_interface.study.selection_editor import SelectionEditor
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.ui_kit import Notice, TwoLineButton, field_hint

from . import layouts
from .scene import FlowScene
from .steps import boundary_text

__all__ = ["FLOW_PAGES", "BoundariesPage", "BoundaryPage", "FlowMeshPage", "FlowSolverPage", "FluidPage", "RegionPage"]


def _button(page: Page, text: str, action: Any) -> QtWidgets.QPushButton:
    button = QtWidgets.QPushButton(text)
    button.clicked.connect(lambda _checked=False: action())
    page.body.addWidget(button)
    return button


class RegionPage(Page):
    """What space the fluid fills, and the stream around a part."""

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Flow region"))
        self._inside = self.study.solver.get_property("region") == INSIDE
        self.explanation = field_hint("")
        self.body.addWidget(self.explanation)
        form = self.form(self.study.solver, layouts.region_layout(self.study))
        form.changed.connect(self._changed)
        self._explain()

    def _explain(self) -> None:
        solver = self.study.solver
        texts = {
            "The part is the fluid": tr("The part has the shape of the fluid itself, as when it was made for this study."),
            INSIDE: tr("The part is the pipe or housing. Its openings are closed with flat faces, and the space between "
                       "them is filled with fluid."),
        }
        self.explanation.setText(texts.get(solver.get_property("region"), tr(
            "The part stands in a freestream, as in a wind tunnel. All its faces are walls.")))

    def _changed(self, name: str, _value: Any) -> None:
        self._explain()
        if name == "region":
            self._region_changed()
        else:
            self.workbench.mark_dirty("solver")
        self.workbench.show_flow_region()

    def _region_changed(self) -> None:
        """The space inside a part has other faces than the part, so picked faces are no longer right."""
        study, inside = self.study, self.study.solver.get_property("region") == INSIDE
        apply_region(study)
        if inside != self._inside:
            self._inside = inside
            for selection in (*(item.selection for item in study.boundaries),
                              *(control.selection for control in study.mesh_controls)):
                selection.set_picked_entities([])
        self.workbench.mark_dirty("geometry")
        self.workbench.show_all_parts()

    def geometry_shown(self) -> None:
        self.workbench.show_flow_region()


class FluidPage(Page):
    """The fluid with its properties, heat and turbulence."""

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Fluid"))
        form = self.form(self.study.solver, layouts.fluid_layout())
        form.changed.connect(self._changed)
        self.properties = SectionPanel(tr("Properties at this temperature"))
        self._rows = value_rows(self.properties)
        self.body.addWidget(self.properties)
        self._show_properties()

    def _changed(self, name: str, _value: Any) -> None:
        self.workbench.mark_dirty("analysis" if name in {"heat_transfer", "buoyancy"} else "solver")
        self._show_properties()

    def _show_properties(self) -> None:
        solver = self.study.solver
        try:
            fluid = None if solver.get_property("fluid") == CUSTOM_FLUID else solver.fluid()
        except StudyError as exc:
            self.properties.show()
            show_rows(self._rows, [("", tr_message(exc))])
            return
        self.properties.setVisible(fluid is not None)
        if fluid is None:
            return
        rows = [(tr("Density"), f"{format_number(fluid.rho)} kg/m³"),
                (tr("Viscosity"), f"{format_number(1e3 * fluid.mu)} mPa·s"),
                (tr("Kinematic viscosity"), f"{fluid.nu:.3g} m²/s")]
        if solver.has_heat:
            rows += [(tr("Heat capacity"), f"{format_number(fluid.cp)} J/(kg·K)"),
                     (tr("Thermal conductivity"), f"{format_number(fluid.conductivity)} W/(m·K)"),
                     (tr("Prandtl number"), format_number(fluid.prandtl))]
        show_rows(self._rows, rows)


class BoundariesPage(Page):
    """All boundary conditions, and a button for each type of new one."""

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Boundary conditions"))
        external = self.study.solver.is_external
        for item in self.study.boundaries:
            button = TwoLineButton(tr_name(item.name()), boundary_text(item))
            button.clicked.connect(lambda _checked=False, key=("boundary", item): workbench._select(key))
            self.body.addWidget(button)
        self.body.addWidget(field_hint(
            tr("Faces without a condition are smooth, insulated walls at rest. The outer sides of the region are set "
               "by the stream.") if external else
            tr("Give every opening a condition. All other faces are smooth, insulated walls at rest.")))
        for kind in (WALL,) if external else FLOW_BOUNDARY_TYPES:
            _button(self, tr("Add {type}", type=shown_value(kind).lower()),
                    lambda kind=kind: workbench.add_boundary(kind))


class BoundaryPage(Page):
    """One boundary condition and its faces."""

    def __init__(self, workbench: Any, item: FlowBoundarySettings) -> None:
        super().__init__(workbench, tr("Boundary condition"))
        self.condition, self._type = item, item.type_name()
        self.name_edit(tr_name(item.name()), self._rename)
        self.settings_form = self.form(item, layouts.boundary_layout(self.study))
        self.settings_form.changed.connect(self._changed)
        self.selection_editor = SelectionEditor(workbench, item.selection, title=tr("Applies to"), faces_only=True)
        self.body.addWidget(self.selection_editor)
        _button(self, tr("Remove condition"), lambda: workbench.remove_item(item))

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        self.workbench.rename_condition(self.condition, edit.text())
        edit.setText(tr_name(self.condition.name()))

    def _changed(self, name: str, _value: Any) -> None:
        self.workbench.mark_dirty("condition")
        if name == "boundary_type":
            old, self._type = self._type, self.condition.type_name()
            if self.condition.has_default_name(old):
                QtCore.QTimer.singleShot(0, lambda: self.workbench.rename_condition(
                    self.condition, self.condition.default_name()))

    def shown(self) -> None:
        self.workbench.show_selection(self.condition.selection)


class FlowMeshPage(Page):
    """The size of the cells, and what follows from it before the run."""

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Mesh"))
        study = self.study
        form = self.form(study.solver, layouts.mesh_layout())
        form.changed.connect(lambda *_change: self._mesh_changed())
        if study.parts and not study.part().geometry.is_mesh_source():
            for control in study.mesh_controls:
                self.body.addWidget(self._size_editor(control))
            _button(self, tr("Add smaller cells on faces"), self._add_size)
        self.generate = _button(self, tr("Generate mesh"), workbench.generate_flow_mesh)
        self.generate.setToolTip(tr("Builds the mesh without solving, to look at it first. A run builds it again."))
        self._view_form: SettingsForm | None = None
        self.estimate = SectionPanel(tr("Expected"))
        self._expected = value_rows(self.estimate)
        self.built = SectionPanel(tr("Generated mesh"))
        self._built = value_rows(self.built)
        for section in (self.estimate, self.built):
            section.hide()
            self.body.addWidget(section)

    def _mesh_changed(self) -> None:
        self.workbench.mark_dirty("mesh")
        self.built.hide()
        if self._view_form is not None:
            self._view_form.deleteLater()
            self._view_form = None
        self.workbench.estimate_flow()

    def _size_editor(self, control: MeshControl) -> SelectionEditor:
        editor = SelectionEditor(self.workbench, control.selection, title=tr_name(control.name), faces_only=True)
        size = NumberEdit(control.size_mm, minimum=0.0)
        size.committed.connect(lambda value: self._set_size(control, value))
        row = FieldGrid()
        row.add_row(tr_c("mesh", "Cell size (mm)"), size)
        editor.body_layout.insertWidget(0, row)
        remove = QtWidgets.QPushButton(tr("Remove"))
        remove.clicked.connect(lambda: self._remove_size(control))
        editor.body_layout.addWidget(remove)
        return editor

    def _add_size(self) -> None:
        study, part = self.study, self.study.part()
        name = study.unique_name("Smaller cells", (control.name for control in study.mesh_controls))
        expected = self.workbench.flow_estimate()
        control = MeshControl(name, part.name, float(f"{0.5 * (expected or {}).get('wall_cell_mm', 2.0):.2g}"))
        control.selection.set_property("part", part.name)
        study.mesh_controls.append(control)
        self.workbench.mark_dirty("mesh")
        self.workbench.refresh_current_page()

    def _set_size(self, control: MeshControl, value: float) -> None:
        control.size_mm = value
        self._mesh_changed()

    def _remove_size(self, control: MeshControl) -> None:
        self.study.mesh_controls.remove(control)
        self.workbench.mark_dirty("mesh")
        self.workbench.refresh_current_page()

    def show_estimate(self, rows: list[tuple[str, str]]) -> None:
        show_rows(self._expected, rows)
        self.estimate.setVisible(bool(rows))

    def show_view(self, scene: FlowScene) -> None:
        """Offer what is drawn of the generated mesh."""
        if self._view_form is not None:
            self._view_form.deleteLater()
        self._view_form = form = SettingsForm(scene.view, layouts.view_layout(scene.flow))
        form.changed.connect(lambda name, _value: self.workbench.change_flow_view(name))
        self.body.addWidget(form)
        self.align_label_columns()

    def show_built(self, rows: list[tuple[str, str]]) -> None:
        show_rows(self._built, rows)
        self.built.setVisible(bool(rows))

    def shown(self) -> None:
        self.workbench.estimate_flow()

    def geometry_shown(self) -> None:
        self.workbench.show_flow_mesh()


class FlowSolverPage(Page):
    """Steady or transient, and how the run ends."""

    def __init__(self, workbench: Any) -> None:
        super().__init__(workbench, tr("Analysis"))
        if problem := self.study.solver_issue():
            notice = Notice()
            notice.show_lines([tr_message(problem)])
            self.body.addWidget(notice)
        form = self.form(self.study.solver, layouts.solver_layout())
        form.changed.connect(lambda *_change: workbench.mark_dirty("solver"))
        if problem := parallel_issue():
            computer = form.section(tr("Computer"))
            computer.body_layout.addWidget(field_hint(tr_message(problem)))
        _button(self, tr("Write input files…"), workbench.write_input_file).setToolTip(
            tr("Meshes and writes the OpenFOAM case into a folder without solving it."))


# The page of each step.
FLOW_PAGES = {"region": RegionPage, "fluid": FluidPage, "boundaries": BoundariesPage, "mesh": FlowMeshPage,
              "solver": FlowSolverPage}
