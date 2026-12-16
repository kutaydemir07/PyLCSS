# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Editor pages for the items of a study (one page per outline item)."""

from __future__ import annotations

import html
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.conditions import ImpactSettings, LoadSettings, SupportSettings
from pylcss.cae.studies.model import LoadCase, MeshControl, Part, Study
from pylcss.cae.studies.selection import SELECTOR_TYPES, SelectionSettings
from pylcss.cae.studies.settings import StudyError
from pylcss.user_interface.common.ui_kit import SegmentedControl

from . import layouts
from .forms import Field, FieldGrid, NumberEdit, Section, SectionPanel, SettingsForm

if TYPE_CHECKING:  # pragma: no cover
    from .workbench import StudyWorkbench

logger = logging.getLogger(__name__)


def _title(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setObjectName("StudyPageTitle")
    label.setStyleSheet("font-size: 14px; font-weight: 600; padding: 2px 0 4px 0;")
    return label


def _section_host(section: SectionPanel) -> QtWidgets.QWidget:
    """A plain widget in *section*'s body to hold a layout of its own."""
    host = QtWidgets.QWidget()
    section.body_layout.addWidget(host)
    return host


def _hint(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: #8f98a5; font-size: 11px;")
    return label


class _TopAlignedLayout(QtWidgets.QVBoxLayout):
    """A top-aligned column whose size hint counts wrapped text at its width.

    A top-aligned layout is placed in a rectangle of its size hint, and Qt
    takes the height-for-width of wrapped labels only when it is smaller than
    that hint. A status line that wraps onto more lines then squeezes the
    rows above it, moving the controls under the pointer.
    """

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        size = super().sizeHint()
        width = self.geometry().width()
        if width > 0 and self.hasHeightForWidth():
            size.setHeight(max(size.height(), self.heightForWidth(width)))
        return size


class Page(QtWidgets.QWidget):
    """Base of an editor page: a title and a vertical stack of widgets."""

    def __init__(self, workbench: "StudyWorkbench", title: str) -> None:
        super().__init__()
        self.workbench = workbench
        # Keep the page at its natural height; a taller viewport must not spread the rows apart.
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        self.body = _TopAlignedLayout(self)
        self.body.setContentsMargins(10, 8, 10, 10)
        self.body.setSpacing(8)
        self.body.setAlignment(QtCore.Qt.AlignTop)
        self.title_label = _title(title)
        self.body.addWidget(self.title_label)

    @property
    def study(self) -> Study:
        return self.workbench.study

    def form(self, block, sections) -> SettingsForm:
        form = SettingsForm(
            block, sections,
            base_dir=self.workbench.project_dir,
            code_editor=self.workbench.edit_code,
        )
        self.body.addWidget(form)
        # A changed setting can show or hide rows, and with them the widest label.
        form.changed.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self.align_label_columns))
        return form

    def align_label_columns(self) -> None:
        """Give the forms placed directly on the page one label column.

        The name row and a settings form are separate form layouts; without a
        shared label width their fields start at different heights of indent.
        Forms inside a group box keep their own column.
        """
        labels = []
        for form in self.findChildren(QtWidgets.QFormLayout):
            host = form.parentWidget()
            inside_group = False
            while host is not None and host is not self:
                if isinstance(host, (QtWidgets.QGroupBox, SectionPanel)):
                    inside_group = True
                    break
                host = host.parentWidget()
            if inside_group:
                continue
            for row in range(form.rowCount()):
                item = form.itemAt(row, QtWidgets.QFormLayout.LabelRole)
                label = item.widget() if item is not None else None
                if isinstance(label, QtWidgets.QLabel) and label.text():
                    label.ensurePolished()
                    labels.append((label, form.isRowVisible(row)))
        shown = [label.sizeHint().width() for label, visible in labels if visible]
        if shown:
            width = max(shown)
            for label, _visible in labels:
                label.setMinimumWidth(width)

    def name_edit(self, value: str, on_commit) -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit(value)
        edit.editingFinished.connect(lambda: on_commit(edit))
        row = FieldGrid()
        row.add_row("Name", edit)
        self.body.addWidget(row)
        return edit

    def shown(self) -> None:
        """Called when the page becomes the visible editor."""


# -- study --------------------------------------------------------------------

class StudyPage(Page):
    def __init__(self, workbench) -> None:
        super().__init__(workbench, workbench.study.title + " Study")
        study = self.study
        form = FieldGrid()
        name = QtWidgets.QLineEdit(study.name)
        name.editingFinished.connect(lambda: self._rename(name.text()))
        form.add_row("Name", name)
        description = QtWidgets.QPlainTextEdit(study.description)
        description.setMaximumHeight(90)

        def _description_changed() -> None:
            text = description.toPlainText()
            if study.description != text:
                study.description = text
                workbench._set_modified()

        description.textChanged.connect(_description_changed)
        form.add_row("Description", description)
        self.body.addWidget(form)
        self.body.addWidget(_hint(self._workflow_text()))
        self.checks = QtWidgets.QLabel()
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(QtCore.Qt.RichText)
        self.checks.linkActivated.connect(lambda index: workbench.open_setup_issue(self._issues[int(index)]))
        self._issues = []
        self.body.addWidget(self.checks)
        self.run_scope = _hint("")
        self.run_scope.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.body.addWidget(self.run_scope)
        verification = study.info.get("optimization_verification") or {}
        if verification.get("manual_scope_review") and verification.get("model_signature"):
            confirm = QtWidgets.QPushButton("Confirm Verification Scopes")
            confirm.setToolTip("Confirm the reselected boundaries match the optimization setup before reanalysis.")
            confirm.clicked.connect(workbench.confirm_verification_scopes)
            self.body.addWidget(confirm)
        run = QtWidgets.QPushButton("Generate Lattice" if study.kind == "lattice" else "Run Study")
        run.setObjectName("StudyRunButton")
        run.clicked.connect(workbench.run_study)
        self.body.addWidget(run)

    def _workflow_text(self) -> str:
        return {
            "fea": "Define the parts, mesh, supports and loads. A static study solves "
                   "each load case; a modal study finds natural frequencies.",
            "crash": "Define the parts, their shell or solid mesh, supports and the impact "
                     "event; spot welds on the Solver page join sheet parts. OpenCourant "
                     "solves the explicit dynamics.",
            "topopt": "Define the design space, supports and loads, then set the target "
                      "volume. The optimizer keeps the stiffest material layout.",
            "shape_opt": "Define the parts, supports, loads and contours that may reshape. "
                         "The optimizer adapts the geometry to meet your stress or mass target.",
            "size_opt": "Define the parts, supports, loads and dimensions to resize. "
                        "The optimizer tunes thicknesses, cross-sections or CAD parameters "
                        "for your target.",
            "lattice": "Choose a source body, unit cell, cell size, and target relative density.",
        }[self.study.kind]

    def _rename(self, text: str) -> None:
        new_name = text.strip() or self.study.name
        if new_name != self.study.name:
            self.study.name = new_name
            mark_mod = getattr(self.workbench, "_set_modified", None)
            if callable(mark_mod):
                mark_mod()
        self.workbench.refresh_outline()

    def shown(self) -> None:
        study = self.study
        issues = study.issues()
        if study.kind in {"fea", "shape_opt", "size_opt"}:
            scope = [
                f"Mesh · {study.mesh.get_property('mesh_type')} · "
                f"{study.mesh.get_property('element_size'):g} mm",
            ]
            supports = [item.name() for item in study.enabled_supports()]
            if supports:
                scope.append("Supports · " + ", ".join(supports))
            if not getattr(study.solver, "is_modal", False) or study.solver.get_property("prestressed_modal"):
                names = {item.name(): item for item in study.enabled_loads()}
                for case in study.load_case_list():
                    applied = [
                        f"{name} ×{case.factor_for(name):g}" if case.factor_for(name) != 1.0 else name
                        for name in case.loads if name in names and case.factor_for(name) != 0.0
                    ]
                    scope.append(f"{case.name} · " + (", ".join(applied) or "No active loads"))
            if study.kind in {"shape_opt", "size_opt"}:
                from pylcss.cae.studies.shape_optimization import variable_unit

                scope.append("Design variables")
                for variable in study.solver.enabled_variables():
                    unit = variable_unit(variable)
                    scope.append(f"  {variable['name']} · {variable['min']:g} to {variable['max']:g} {unit}".rstrip())
                protected = study.solver.get_property("protected_selection_sets") or []
                if protected:
                    scope.append("Protected selections · " + ", ".join(protected))
            self.run_scope.setText("\n".join(scope))
        else:
            self.run_scope.hide()
        if not issues and self.study.kind == "crash":
            if issue := self.workbench.cached_crash_impact_issue():
                issues.append(issue)
        if issues:
            self._issues = issues
            items = "".join(
                f'<li><a href="{i}">{html.escape(issue)}</a></li>' if self.study.kind in {"fea", "shape_opt", "size_opt"}
                else f"<li>{html.escape(issue)}</li>" for i, issue in enumerate(issues)
            )
            heading = "Before generating" if self.study.kind == "lattice" else "Before running:"
            self.checks.setText(f"<b>{heading}</b><ul style='margin-left:-20px'>{items}</ul>")
            self.checks.setStyleSheet("color: #ffb35c;")
        else:
            self.checks.setText("Ready to generate." if self.study.kind == "lattice" else "Ready to run.")
            self.checks.setStyleSheet("color: #72d38a;")


# -- parts --------------------------------------------------------------------

class PartPage(Page):
    def __init__(self, workbench, part: Part) -> None:
        super().__init__(workbench, "Design Space" if workbench.study.kind == "topopt" else "Part")
        self.part = part
        self.name_edit(part.name, self._rename)
        geometry_group = SectionPanel("Geometry")
        geometry_layout = geometry_group.body_layout
        self.geometry_form = SettingsForm(
            part.geometry, layouts.geometry_layout(self.study),
            base_dir=workbench.project_dir, code_editor=workbench.edit_code,
        )
        self.geometry_form.changed.connect(self._geometry_changed)
        geometry_layout.addWidget(self.geometry_form)
        buttons = QtWidgets.QHBoxLayout()
        show = QtWidgets.QPushButton("Show Geometry")
        show.clicked.connect(lambda: workbench.preview_part(part, force=True))
        buttons.addWidget(show)
        self.split_bodies_button = QtWidgets.QPushButton("Split Bodies")
        self.split_bodies_button.setToolTip(
            "Split each solid in this multi-body CAD file into its own Part so "
            "materials and assembly interfaces (Bonded / Contact) apply per body."
        )
        self.split_bodies_button.clicked.connect(self._split_bodies)
        self.split_bodies_button.setVisible(False)
        buttons.addWidget(self.split_bodies_button)
        if part.geometry.source == "FreeCAD Part":
            open_freecad = QtWidgets.QPushButton("Open in FreeCAD")
            open_freecad.clicked.connect(lambda: workbench.open_in_freecad(part))
            buttons.addWidget(open_freecad)
        geometry_layout.addLayout(buttons)
        self.refresh_split_bodies_button()
        self.body.addWidget(geometry_group)
        if self.study.uses_material:
            material_group = SectionPanel("Material")
            material_layout = material_group.body_layout
            self.material_form = SettingsForm(part.material, layouts.material_layout(self.study))
            self.material_form.changed.connect(lambda *_: workbench.mark_dirty("material"))
            material_layout.addWidget(self.material_form)
            if self.study.kind == "fea":
                fit_btn = QtWidgets.QPushButton("Fit Hyperelastic Curve…")
                fit_btn.setToolTip("Fit Neo-Hookean, Mooney-Rivlin, Yeoh, or Ogden constants from uniaxial test data.")
                fit_btn.clicked.connect(self._open_hyperelastic_fitter)
                material_layout.addWidget(fit_btn, alignment=QtCore.Qt.AlignLeft)
            self.body.addWidget(material_group)
        family = self.study.mesh.get_property("mesh_type")
        if family in {"Shell", "Shell2", "Beam", "Beam2", "Truss"} and self.study.kind in {"fea", "crash"}:
            is_shell = family in {"Shell", "Shell2"}
            section = part.section if is_shell else part.beam_section
            section_fields = (layouts.shell_section_layout(for_crash=self.study.kind == "crash")
                              if is_shell else layouts.beam_section_layout())
            section_group = SectionPanel(section.TITLE)
            section_layout = section_group.body_layout
            self.section_form = SettingsForm(section, section_fields)
            self.section_form.changed.connect(lambda *_: workbench.mark_dirty("material"))
            section_layout.addWidget(self.section_form)
            self.body.addWidget(section_group)
        if not self.study.single_part and len(self.study.parts) > 1:
            remove = QtWidgets.QPushButton("Remove Part")
            remove.clicked.connect(lambda: workbench.remove_item(part))
            self.body.addWidget(remove)

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        self.workbench.rename_part(self.part, edit.text())
        edit.setText(self.part.name)

    def _split_bodies(self) -> None:
        splitter = getattr(self.workbench, "split_part_into_bodies", None)
        if callable(splitter):
            splitter(self.part)

    def _open_hyperelastic_fitter(self) -> None:
        from .advanced_dialogs import HyperelasticFitDialog

        dlg = HyperelasticFitDialog(self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted and dlg.fitted_result:
            res = dlg.fitted_result
            self.part.material.update({
                "elasticity_model": "Hyperelastic",
                "hyperelastic_model": res["model"],
                "hyperelastic_coeffs": ", ".join(f"{c:.8g}" for c in res["coeffs"]),
            })
            if hasattr(self, "material_form"):
                self.material_form.refresh()
            self.workbench.mark_dirty("material")

    def refresh_split_bodies_button(self) -> None:
        count_fn = getattr(self.workbench, "cached_part_solid_count", None)
        raw_idx = self.part.geometry.get_property("solid_index") if self.part.geometry.has_property("solid_index") else -1
        solid_idx = int(-1 if raw_idx is None else raw_idx)
        count = int(count_fn(self.part)) if callable(count_fn) else 0
        can_split = (
            not self.study.single_part
            and self.part.geometry.source == "CAD File"
            and solid_idx < 0
            and count > 1
        )
        if can_split:
            self.split_bodies_button.setText(f"Split Bodies ({count})")
        self.split_bodies_button.setVisible(can_split)

    def _geometry_changed(self, name: str, value) -> None:
        if name in {"source", "filepath"}:
            cleared = False
            for selection in self.study.selections():
                if selection.get_property("part") == self.part.name and selection.picked_indices():
                    selection.set_picked_entities([])
                    cleared = True
            if cleared:
                self.workbench.timeline.add_event(
                    f"{self.part.name}: review picked faces, edges and vertices after changing the geometry source."
                )
        if name == "source":
            from pylcss.cae.studies.geometry import DEFAULT_CADQUERY_PARAMETERS

            params = str(self.part.geometry.get_property("parameters") or "")
            if value == "FreeCAD Part" and params.strip() == DEFAULT_CADQUERY_PARAMETERS.strip():
                self.part.geometry.set_property("parameters", "")
            elif value == "CadQuery Script" and not params.strip():
                self.part.geometry.set_property("parameters", DEFAULT_CADQUERY_PARAMETERS)
            elif value == "CAD File" and str(self.part.geometry.get_property("filepath") or "").strip():
                requester = getattr(self.workbench, "request_multibody_split", None)
                if callable(requester):
                    requester(self.part)
            # The page shows different fields and buttons for each source.
            QtCore.QTimer.singleShot(0, self.workbench.refresh_current_page)
        elif name == "filepath" and self.part.geometry.source == "CAD File":
            raw_idx = self.part.geometry.get_property("solid_index")
            if int(-1 if raw_idx is None else raw_idx) >= 0:
                self.part.geometry.set_property("solid_index", -1, push_undo=False)
                self.geometry_form.refresh_values()
                self.geometry_form.refresh_visibility()
            requester = getattr(self.workbench, "request_multibody_split", None)
            if callable(requester) and str(value or "").strip():
                requester(self.part)
        self.workbench.mark_dirty("geometry", part=self.part)

    def shown(self) -> None:
        self.refresh_split_bodies_button()
        self.workbench.preview_part(self.part)


# -- mesh -----------------------------------------------------------------------

class MeshPage(Page):
    def __init__(self, workbench) -> None:
        super().__init__(workbench, "Mesh")
        form = self.form(self.study.mesh, layouts.mesh_layout(self.study))
        self.refinement_editors = []
        if self.study.kind in {"fea", "shape_opt", "size_opt"} and self.study.mesh.get_property("mesh_type") != "Beam":
            for part in self.study.parts:
                if part.geometry.is_mesh_source():
                    continue
                part.refinement.set_property("part", part.name)
                editor = SelectionEditor(workbench, part.refinement, title=f"Refinement faces · {part.name}",
                                         refinement=True)
                self.body.addWidget(editor)
                self.refinement_editors.append(editor)
            if any(not part.geometry.is_mesh_source() for part in self.study.parts):
                add_sizing = QtWidgets.QPushButton("Add Local Face Sizing")
                add_sizing.clicked.connect(self._add_sizing)
                self.body.addWidget(add_sizing)
            for control in self.study.mesh_controls:
                scope = SelectionEditor(workbench, control.selection, title=control.name, refinement=True,
                                        choose_part=True)
                scope.form.changed.connect(lambda key, value, c=control: self._sizing_scope_changed(c, key, value))
                size = NumberEdit(control.size_mm, minimum=0.0)
                size.committed.connect(lambda value, c=control: self._set_sizing_size(c, value))
                remove = QtWidgets.QPushButton("Remove Sizing")
                remove.clicked.connect(lambda _checked=False, c=control: self._remove_sizing(c))
                row = FieldGrid()
                row.add_row("Element size (mm)", size)
                scope.body_layout.insertWidget(0, row)
                scope.body_layout.addWidget(remove)
                self.body.addWidget(scope)

        def update_refinement():
            active = bool(self.study.mesh.get_property("refinement_size"))
            for editor in self.refinement_editors:
                editor.setVisible(active)
        update_refinement()

        def mesh_changed(name, _value):
            if name == "refinement_size":
                workbench.cancel_pick()
                update_refinement()
            workbench.mark_dirty("mesh")
            if name == "mesh_type":
                QtCore.QTimer.singleShot(0, self, workbench.refresh_current_page)

        form.changed.connect(mesh_changed)
        generate = QtWidgets.QPushButton("Generate Mesh")
        generate.clicked.connect(workbench.generate_mesh)
        self.body.addWidget(generate)
        if self.study.kind in {"fea", "shape_opt", "size_opt"} and self.study.mesh.get_property("mesh_type") != "Beam":
            worst = QtWidgets.QPushButton("Show Lowest-Quality Elements")
            worst.clicked.connect(lambda: workbench.generate_mesh(highlight_worst=True))
            self.body.addWidget(worst)
        self.status = _hint(workbench.cached_mesh_summary())
        self.body.addWidget(self.status)
        workbench.mesh_status_changed.connect(self._set_mesh_status)

    def _add_sizing(self) -> None:
        part = next(p for p in self.study.parts if not p.geometry.is_mesh_source())
        name = self.study.unique_name("Face Sizing", (control.name for control in self.study.mesh_controls))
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


# -- selections -------------------------------------------------------------------

_RULES = tuple(name for name in SELECTOR_TYPES if name != "Picked")
_PLURAL = {"face": "faces", "edge": "edges", "vertex": "vertices", "mesh node": "mesh nodes"}
_OK_STYLE = "font-weight: 600;"
_WARN_STYLE = "color: #d29922; font-weight: 600;"
_ERROR_STYLE = "color: #e5534b;"


def _count_text(count: int, entity: str) -> str:
    return f"{count} {entity if count == 1 else _PLURAL.get(entity, entity + 's')}"


def _selection_fields(study: Study, refinement: bool = False, *, choose_part: bool = False) -> list:
    method = lambda *values: (lambda block: str(block.get_property("selector_type")) in values)  # noqa: E731
    names = [part.name for part in study.parts]
    fields = []
    if (not refinement or choose_part) and len(names) > 1:
        fields.append(Field("part", "Part", options={"items": ["", *names], "labels": {"": "Choose part"}}))
    if not refinement:
        fields.append(Field("entity_type", "Entity"))
    hide_mesh_condition = refinement or study.kind == "topopt"
    # A face index changes whenever the CAD model is rebuilt, so new selections
    # use a geometric rule; a saved Index rule still shows as the current value.
    rules = [rule for rule in _RULES
             if rule != "Index" and (not hide_mesh_condition or rule != "Mesh Condition")]
    fields += [
        Field("selector_type", "Rule", lambda block: str(block.get_property("selector_type")) != "Picked",
              options={"items": rules, "labels": {"NearestToPoint": "Nearest to Point"}},
              tooltip="A rule follows the geometry when dimensions change. Direction/Box/Point/"
                      "Range/Largest Area select by position; Tag uses faces named in a "
                      "CadQuery part; Mesh Condition is a solver-side node expression such as x < 0.001."),
        Field("direction", "Direction", method("Direction"),
              tooltip="CadQuery selector: >Z top, <Z bottom, >X, <X, >Y, <Y, |Z parallel to Z."),
        Field("near_x", "Point X (mm)", method("NearestToPoint")),
        Field("near_y", "Point Y (mm)", method("NearestToPoint")),
        Field("near_z", "Point Z (mm)", method("NearestToPoint")),
        Field("box_min_x", "Box min X (mm)", method("Box")),
        Field("box_max_x", "Box max X (mm)", method("Box")),
        Field("box_min_y", "Box min Y (mm)", method("Box")),
        Field("box_max_y", "Box max Y (mm)", method("Box")),
        Field("box_min_z", "Box min Z (mm)", method("Box")),
        Field("box_max_z", "Box max Z (mm)", method("Box")),
        Field("range_expr", "Range", method("Coordinate Range"),
              tooltip="Expression on the entity centre, e.g. (x > 0) & (y < 20)."),
        Field("tag", "Tag", method("Tag")),
        Field("face_index", "Index", method("Index"), minimum=0),
        Field("condition", "Node condition", method("Mesh Condition"),
              tooltip="Expression on mesh node coordinates in mm, e.g. x < 0.001."),
    ]
    return fields


class SelectionEditor(SectionPanel):
    """Where a condition applies: entities picked in the viewer or a selection rule."""

    def __init__(self, workbench, selection: SelectionSettings, *, title: str = "Applies To",
                 optional_text: str | None = None, refinement: bool = False,
                 choose_part: bool = False) -> None:
        super().__init__(title)
        self.workbench = workbench
        self.selection = selection
        self.refinement_only = refinement
        self.allow_change_part = not refinement or choose_part
        self._picking = False
        current = str(selection.get_property("selector_type") or "Picked")
        self._last_rule = current if current in _RULES else "Direction"
        study = workbench.study
        if not selection.get_property("part") and len(study.parts) == 1:
            selection.set_property("part", study.parts[0].name)
        layout = self.body_layout
        if optional_text:
            layout.addWidget(_hint(optional_text))
        # Picked entities that a rule now overrides; they come back with Picked.
        self._replaced_picks = 0
        self.scope = SegmentedControl(["Picked", "Rule"])
        self.scope.setToolTip("Picked: entities clicked in the 3D view.\n"
                              "Rule: select by direction, position, tag or a mesh expression.")
        self.scope.index_changed.connect(self._scope_changed)
        layout.addWidget(self.scope)
        self.form = SettingsForm(selection, _selection_fields(study, refinement, choose_part=choose_part))
        rule_box = self.form.widgets.get("selector_type")
        if isinstance(rule_box, QtWidgets.QComboBox) and rule_box.findData("Picked") >= 0:
            blocker = QtCore.QSignalBlocker(rule_box)
            rule_box.removeItem(rule_box.findData("Picked"))
            del blocker
        self.form.changed.connect(self._changed)
        layout.addWidget(self.form)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.pick_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.pick_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.pick_button = QtWidgets.QPushButton()
        self.pick_button.clicked.connect(self._pick_clicked)
        self.clear_button = QtWidgets.QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        row.addWidget(self.pick_button, 1)
        row.addWidget(self.clear_button)
        layout.addWidget(self.pick_row)
        # The selection count below the buttons: its text changes as the
        # selection resolves and must not move the buttons.
        layout.addWidget(self.status)
        sets = QtWidgets.QToolButton()
        sets.setText("Selection Sets")
        sets.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(sets)
        sets.setMenu(menu)
        menu.aboutToShow.connect(lambda: self._selection_set_menu(menu))
        layout.addWidget(sets, alignment=QtCore.Qt.AlignLeft)
        workbench.selection_resolved.connect(self._resolved)
        self.set_picking(False)
        self.refresh()

    def _selection_set_menu(self, menu) -> None:
        menu.clear()
        save = menu.addAction("Save Current Selection…")
        save.triggered.connect(self._save_selection_set)
        for name, selection in self.workbench.study.selection_sets.items():
            if self.refinement_only and (selection.is_condition() or selection.get_property("entity_type") != "Face"):
                continue
            if not self.allow_change_part and selection.get_property("part") != self.selection.get_property("part"):
                continue
            action = menu.addAction(f"Use {name}")
            action.triggered.connect(lambda _checked=False, scope=selection: self._apply_selection_set(scope))

    def _save_selection_set(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "Save Selection Set", "Name")
        name = name.strip()
        if not ok or not name:
            return
        study = self.workbench.study
        name = study.unique_name(name, study.selection_sets)
        study.selection_sets[name] = self.selection.copy()
        self.workbench.mark_dirty("selection_sets")

    def _apply_selection_set(self, scope) -> None:
        self.workbench.cancel_pick()
        for item, value in scope.execution_properties().items():
            if self.selection.has_property(item):
                self.selection.set_property(item, value)
        for control in self.workbench.study.mesh_controls:
            if control.selection is self.selection:
                control.part = str(self.selection.get_property("part") or "")
        self.form.refresh_values()
        self.form.refresh_visibility()
        self.refresh()
        self.workbench.mark_dirty("selection")
        self.workbench.show_selection(self.selection)

    # -- state ---------------------------------------------------------------------
    def is_pick_mode(self) -> bool:
        return str(self.selection.get_property("selector_type")) == "Picked"

    def _entity(self) -> str:
        return str(self.selection.get_property("entity_type") or "Face").lower()

    def _set_status(self, text: str, style: str = "") -> None:
        self.status.setText(text)
        self.status.setStyleSheet(style)

    # -- user actions ----------------------------------------------------------------
    def _scope_changed(self, index: int) -> None:
        target = "Picked" if index == 0 else self._last_rule
        if str(self.selection.get_property("selector_type")) == target:
            return
        self.workbench.cancel_pick()
        self._replaced_picks = 0
        if index == 1 and self.selection.picked_indices():
            # Start the rule from the picked faces when one direction selects
            # exactly them; otherwise say that the rule replaces the pick.
            direction = self.workbench.rule_from_picked(self.selection)
            if direction is not None:
                target = "Direction"
                self.selection.set_property("direction", direction)
            else:
                self._replaced_picks = len(self.selection.picked_indices())
        self.selection.set_property("selector_type", target)
        self.form.refresh_values()
        self.form.refresh_visibility()
        self._changed("selector_type", target)

    def _pick_clicked(self) -> None:
        if self._picking:
            self.workbench.finish_pick()
        else:
            self.workbench.start_pick(self)

    def _changed(self, name: str, value) -> None:
        if name == "selector_type" and str(value) in _RULES:
            self._last_rule = str(value)
        if name in {"part", "entity_type"}:
            self.workbench.cancel_pick()
            if self.selection.picked_indices():
                # Indices of another part or entity type would select the wrong entities.
                self.selection.set_picked_entities([])
        self.refresh()
        self.workbench.mark_dirty("selection")
        if not self._picking:
            self.workbench.show_selection(self.selection, focus_part=name == "part")

    def select_part(self, name: str) -> None:
        if self.selection.get_property("part") != name:
            self.selection.set_property("part", name)
            self.form.refresh_values()
            self._changed("part", name)
        else:
            self.workbench.show_selection(self.selection)

    def clear(self) -> None:
        self.workbench.cancel_pick()
        self.selection.set_picked_entities([])
        self.refresh()
        self.workbench.mark_dirty("selection")
        self.workbench.show_selection(self.selection)

    # -- called by the workbench -------------------------------------------------
    def set_picked(self, indices, *, part_name: str | None = None) -> None:
        if part_name is not None and part_name != self.selection.get_property("part"):
            self.selection.set_property("part", part_name)
            self.form.refresh_values()
        self.selection.set_picked_entities(sorted(set(int(i) for i in indices)))
        self.refresh()
        self.workbench.mark_dirty("selection")

    def set_picking(self, active: bool) -> None:
        self._picking = bool(active)
        # While picking, the bar above the 3D view holds Done and Cancel.
        self.pick_button.setVisible(not active)
        if not active:
            self.pick_button.setText("Select in Viewer")
            self.refresh()

    def show_live_count(self, indices) -> None:
        count = len(indices)
        self._set_status(
            f"{_count_text(count, self._entity())} selected. Click selects, Ctrl+click adds or "
            "removes, Shift+click removes.",
            _OK_STYLE if count else _WARN_STYLE,
        )

    def _resolved(self, selection, count: int, noun: str, problem: str) -> None:
        if selection is not self.selection or self.is_pick_mode():
            return
        noun = noun or self._entity()
        try:
            if problem:
                self._set_status(problem, _ERROR_STYLE)
            elif self.selection.is_condition():
                self._set_status("Applied by the solver to the mesh nodes where "
                                 f"{self.selection.get_property('condition')}.")
            elif count == 0:
                self._set_status(f"The rule matches no {noun}.", _ERROR_STYLE)
            elif self._replaced_picks:
                self._set_status(
                    f"Rule matches {_count_text(count, noun)}. It replaces the "
                    f"{_count_text(self._replaced_picks, self._entity())} picked before; "
                    "Picked restores them.", _WARN_STYLE)
            else:
                self._set_status(f"Rule matches {_count_text(count, noun)}.", _OK_STYLE)
        except RuntimeError:
            pass  # the page was closed while the selection was resolved

    def refresh(self) -> None:
        picked = self.is_pick_mode()
        self.scope.set_index(0 if picked else 1)
        self.pick_row.setVisible(picked)
        if self._picking:
            return
        if picked:
            count = len(self.selection.picked_indices())
            entity = self._entity()
            if count:
                self._set_status(f"{_count_text(count, entity)} selected.", _OK_STYLE)
            else:
                self._set_status(f"No {entity} selected yet. Click Select in Viewer.", _WARN_STYLE)
        elif self.selection.is_condition():
            self._set_status("Applied by the solver to the mesh nodes where "
                             f"{self.selection.get_property('condition')}.")
        else:
            self._set_status("")


class SelectionSetPage(Page):
    def __init__(self, workbench, name: str) -> None:
        super().__init__(workbench, name)
        self.selection_editor = SelectionEditor(
            workbench, workbench.study.selection_sets[name], title="Geometry",
        )
        if len(self.study.parts) > 1:
            choose_part = QtWidgets.QPushButton("Choose Part in Viewer")
            choose_part.clicked.connect(lambda: workbench.pick_selection_part(self.selection_editor))
            self.body.addWidget(choose_part)
        self.body.addWidget(self.selection_editor)
        actions = QtWidgets.QHBoxLayout()
        for label, callback in (
            ("Rename…", workbench.rename_selection_set),
            ("Delete", workbench.remove_selection_set),
        ):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _checked=False, action=callback: action(name))
            actions.addWidget(button)
        self.body.addLayout(actions)

    def shown(self) -> None:
        self.workbench.show_selection(self.selection_editor.selection)


class ConditionPage(Page):
    """A support, load or the impact event, with its selection."""

    def __init__(self, workbench, condition) -> None:
        kind = {SupportSettings: "Support", LoadSettings: "Load", ImpactSettings: "Impact"}[type(condition)]
        super().__init__(workbench, kind)
        self.condition = condition
        self._type_name = condition.type_name() if hasattr(condition, "type_name") else ""
        if not isinstance(condition, ImpactSettings):
            self.name_edit(condition.name(), self._rename)
        study = self.study
        if isinstance(condition, SupportSettings):
            sections = layouts.support_layout(study)
        elif isinstance(condition, LoadSettings):
            sections = layouts.load_layout(study)
        else:
            sections = layouts.impact_layout()
        self.settings_form = self.form(condition, sections)
        self.settings_form.changed.connect(self._settings_changed)
        # The scenario summary goes below every control: it turns into a
        # longer warning as values are edited, and above the Impact Face
        # controls it would move them under the pointer.
        self._impact_summary = _hint("") if isinstance(condition, ImpactSettings) else None
        self.selection_editor = SelectionEditor(
            workbench, condition.selection,
            title="Impact Face" if isinstance(condition, ImpactSettings) else "Applies To",
        )
        self.selection_editor.form.changed.connect(lambda *_: self._update_impact_summary())
        workbench.selection_resolved.connect(self._selection_resolved)
        self.body.addWidget(self.selection_editor)
        if len(study.parts) > 1 and study.kind in {"fea", "shape_opt", "size_opt"}:
            overview = QtWidgets.QPushButton("Show Assembly and Conditions")
            overview.clicked.connect(lambda: workbench.show_all_parts(include_conditions=True))
            self.body.addWidget(overview)
        self._face_only_hint = _hint("This load type applies to CAD faces only.")
        self._face_only_hint.setVisible(False)
        self.body.addWidget(self._face_only_hint)
        if self._impact_summary is not None:
            self.body.addWidget(self._impact_summary)
        self._update_selection_visibility()
        if not isinstance(condition, ImpactSettings):
            remove = QtWidgets.QPushButton(f"Remove {kind}")
            remove.clicked.connect(lambda: workbench.remove_item(condition))
            self.body.addWidget(remove)

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        self.workbench.rename_condition(self.condition, edit.text())
        edit.setText(self.condition.name())

    def _settings_changed(self, name, _value) -> None:
        self._update_selection_visibility()
        self.workbench.mark_dirty("condition")
        if name in {"support_type", "load_type"}:
            old, self._type_name = self._type_name, self.condition.type_name()
            # "Force 2" becomes "Pressure" when its type changes; a name the
            # user typed is kept.
            if old and old != self._type_name and self.condition.has_default_name(old):
                QtCore.QTimer.singleShot(0, lambda: self.workbench.rename_condition(
                    self.condition, self.condition.default_name()))

    def _selection_resolved(self, selection, _count, _noun, _problem) -> None:
        if selection is self.condition.selection:
            self._update_impact_summary()

    def _update_impact_summary(self) -> None:
        if self._impact_summary is None:
            return
        condition = self.condition
        scope = condition.get_property("application_scope")
        try:
            mass = float(condition.get_property("impactor_mass_kg"))
            velocity = tuple(float(condition.get_property(f"velocity_{axis}")) for axis in "xyz")
        except (TypeError, ValueError):
            self._impact_summary.setText("Enter numeric impact velocity and mass values.")
            return
        pole = condition.get_property("impactor_shape") == "Rigid pole"
        if scope == "Moving body + fixed wall":
            text = (
                ("The body starts with the specified velocity and strikes a fixed rigid pole."
                 if pole else "The body starts with the specified velocity.")
                + " Optional ballast is applied at its trailing end."
            )
        elif pole and scope == "Fixed specimen + moving impactor" and mass > 0:
            text = "A rigid pole has no mass: set Impactor mass to 0 to press it at constant speed."
        elif scope == "Prescribed moving wall" or (
            scope == "Fixed specimen + moving impactor" and mass == 0
        ) or pole:
            text = (
                "The rigid pole moves at the specified constant velocity throughout the event."
                if pole else
                "The rigid wall moves at the specified constant velocity throughout the event."
            )
        else:
            text = "The rigid impactor starts with the specified velocity and decelerates on contact."
        issue = condition.direction_issue(velocity) or self.workbench.cached_crash_impact_issue()
        self._impact_summary.setText(issue or text)
        self._impact_summary.setToolTip(text if issue else "")

    def _update_selection_visibility(self) -> None:
        needs = getattr(self.condition, "needs_selection", lambda: True)()
        if not needs:
            self.workbench.cancel_pick()
        self.selection_editor.setVisible(needs)
        from pylcss.cae.studies.conditions import FACE_ONLY_LOAD_TYPES

        face_only_load = (
            needs
            and isinstance(self.condition, LoadSettings)
            and self.condition.load_type in FACE_ONLY_LOAD_TYPES
        )
        face_only = face_only_load or isinstance(self.condition, ImpactSettings)
        entity_box = self.selection_editor.form.widgets.get("entity_type")
        if isinstance(entity_box, QtWidgets.QComboBox):
            model = entity_box.model()
            for idx in range(entity_box.count()):
                item_data = str(entity_box.itemData(idx) or entity_box.itemText(idx)).title()
                item = model.item(idx) if hasattr(model, "item") else None
                if item is not None:
                    item.setEnabled(not face_only or item_data == "Face")
            if face_only and str(self.condition.selection.get_property("entity_type") or "Face").title() != "Face":
                self.workbench.cancel_pick()
                self.condition.selection.set_property("entity_type", "Face")
                face_idx = entity_box.findData("Face")
                if face_idx < 0:
                    face_idx = entity_box.findText("Face")
                if face_idx >= 0:
                    blocker = QtCore.QSignalBlocker(entity_box)
                    entity_box.setCurrentIndex(face_idx)
                    del blocker
                self.selection_editor.refresh()
        self._face_only_hint.setVisible(face_only_load)
        self._update_impact_summary()

    def shown(self) -> None:
        if self.selection_editor.isVisible():
            self.workbench.show_selection(self.condition.selection)


# -- load cases ---------------------------------------------------------------------

class LoadCasesPage(Page):
    """Which loads act together; supports apply to every load case.

    The cases are listed on top and the loads of the selected case below it,
    so the page stays readable in a narrow column however many loads there
    are (a case-by-load grid needs a column per load).
    """

    def __init__(self, workbench) -> None:
        super().__init__(workbench, "Load Cases")
        self.body.addWidget(_hint(
            "Each load case is solved on its own with all supports. Without load cases "
            "every load acts in one case."
        ))
        self.cases = QtWidgets.QListWidget()
        self.cases.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked
                                   | QtWidgets.QAbstractItemView.EditKeyPressed)
        self.cases.setToolTip("Double-click a load case to rename it.")
        self.cases.currentRowChanged.connect(self._show_loads)
        self.cases.itemChanged.connect(self._case_renamed)
        self.body.addWidget(self.cases)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add Load Case")
        add.clicked.connect(self._add)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove)
        buttons.addWidget(add)
        buttons.addWidget(self.remove_button)
        self.body.addLayout(buttons)
        self.loads_group = SectionPanel("Loads in This Case")
        group_layout = self.loads_group.body_layout
        self.weight = None
        if self.study.kind == "topopt":
            # Weight of the case in the weighted-sum objective (Load cases:
            # Weighted Sum in the optimization settings).
            weight_form = FieldGrid()
            self.weight = QtWidgets.QDoubleSpinBox()
            self.weight.setDecimals(3)
            self.weight.setRange(0.001, 1000.0)
            self.weight.setSingleStep(0.1)
            self.weight.setKeyboardTracking(False)
            self.weight.setToolTip("Weight of this case in the weighted-sum compliance objective. "
                                   "Equal weights treat every case alike.")
            self.weight.valueChanged.connect(self._weight_changed)
            weight_form.add_row("Objective weight", self.weight)
            group_layout.addWidget(weight_form)
        self.loads = QtWidgets.QListWidget()
        self.loads.itemChanged.connect(self._load_toggled)
        group_layout.addWidget(self.loads)
        self.factor = None
        if self.study.kind in {"fea", "shape_opt", "size_opt"}:
            row = FieldGrid()
            self.factor = NumberEdit(1.0)
            self.factor.setEnabled(False)
            self.factor.setToolTip("Multiplier on the selected load in this case. Zero omits the load.")
            self.factor.committed.connect(self._factor_changed)
            self.loads.currentItemChanged.connect(self._show_factor)
            row.add_row("Selected load factor", self.factor)
            group_layout.addWidget(row)
        self.body.addWidget(self.loads_group)
        self._fill()

    @staticmethod
    def _fit(view: QtWidgets.QListWidget, rows: int) -> None:
        """Show every row up to twelve without an inner scroll bar."""
        row_height = view.sizeHintForRow(0) if view.count() else view.fontMetrics().height() + 8
        shown = min(max(rows, 1), 12)
        view.setFixedHeight(shown * row_height + 2 * view.frameWidth() + 2)

    def _fill(self, row: int = 0) -> None:
        study = self.study
        blocker = QtCore.QSignalBlocker(self.cases)
        self.cases.clear()
        for case in study.load_cases:
            item = QtWidgets.QListWidgetItem(case.name)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
            self.cases.addItem(item)
        del blocker
        self._fit(self.cases, self.cases.count())
        has_cases = bool(study.load_cases)
        self.cases.setVisible(has_cases)
        # The dark theme draws a disabled button like an enabled one.
        self.remove_button.setVisible(has_cases)
        self.loads_group.setVisible(has_cases)
        if has_cases:
            self.cases.setCurrentRow(min(max(row, 0), len(study.load_cases) - 1))
            self._show_loads(self.cases.currentRow())

    def _show_loads(self, row: int) -> None:
        study = self.study
        if not 0 <= row < len(study.load_cases):
            return
        case = study.load_cases[row]
        self.loads_group.setTitle(f"Loads in {case.name}")
        if self.weight is not None:
            weight_blocker = QtCore.QSignalBlocker(self.weight)
            self.weight.setValue(float(case.weight))
            del weight_blocker
        blocker = QtCore.QSignalBlocker(self.loads)
        self.loads.clear()
        for load in study.loads:
            item = QtWidgets.QListWidgetItem(load.name())
            item.setData(QtCore.Qt.UserRole, load.name())
            item.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            item.setCheckState(QtCore.Qt.Checked if load.name() in case.loads else QtCore.Qt.Unchecked)
            self.loads.addItem(item)
        del blocker
        if self.loads.count():
            self.loads.setCurrentRow(0)
        else:
            self._show_factor(None)
        self._fit(self.loads, self.loads.count())

    def _show_factor(self, item, _previous=None) -> None:
        row = self.cases.currentRow()
        if self.factor is None:
            return
        available = item is not None and 0 <= row < len(self.study.load_cases)
        self.factor.setEnabled(available)
        name = str(item.data(QtCore.Qt.UserRole)) if available else ""
        self.factor.set_value(self.study.load_cases[row].factor_for(name) if available else 1.0)

    def _factor_changed(self, factor: float) -> None:
        item = self.loads.currentItem()
        row = self.cases.currentRow()
        if item is None or not 0 <= row < len(self.study.load_cases):
            return
        self.study.load_cases[row].factors[str(item.data(QtCore.Qt.UserRole))] = factor
        self.workbench.mark_dirty("load_cases")

    def _weight_changed(self, value: float) -> None:
        row = self.cases.currentRow()
        if 0 <= row < len(self.study.load_cases):
            self.study.load_cases[row].weight = float(value)
            self.workbench.mark_dirty("load_cases")

    def _case_renamed(self, item: QtWidgets.QListWidgetItem) -> None:
        row = self.cases.row(item)
        case = self.study.load_cases[row]
        name = item.text().strip()
        if not name or name == case.name:
            blocker = QtCore.QSignalBlocker(self.cases)
            item.setText(case.name)
            del blocker
            return
        case.name = name
        self.loads_group.setTitle(f"Loads in {case.name}")
        self.workbench.mark_dirty("load_cases")

    def _load_toggled(self, item: QtWidgets.QListWidgetItem) -> None:
        row = self.cases.currentRow()
        if not 0 <= row < len(self.study.load_cases):
            return
        case = self.study.load_cases[row]
        load = str(item.data(QtCore.Qt.UserRole))
        names = [name for name in case.loads if name != load]
        if item.checkState() == QtCore.Qt.Checked:
            names.append(load)
        case.loads = [l.name() for l in self.study.loads if l.name() in names]
        self.workbench.mark_dirty("load_cases")

    def _add(self) -> None:
        study = self.study
        name = study.unique_name(f"LC{len(study.load_cases) + 1}", (c.name for c in study.load_cases))
        study.load_cases.append(LoadCase(name, [load.name() for load in study.loads]))
        self._fill(len(study.load_cases) - 1)
        self.workbench.mark_dirty("load_cases")

    def _remove(self) -> None:
        row = self.cases.currentRow()
        if not 0 <= row < len(self.study.load_cases):
            return
        del self.study.load_cases[row]
        self._fill(row)
        self.workbench.mark_dirty("load_cases")


# -- solver ------------------------------------------------------------------------

class SolverPage(Page):
    def __init__(self, workbench) -> None:
        title = "Optimization" if workbench.study.kind in {"shape_opt", "size_opt"} else "Solver"
        super().__init__(workbench, title)
        study = self.study
        if study.kind in {"shape_opt", "size_opt"}:
            from .shape_opt_widgets import DesignVariablesEditor

            variables = SectionPanel("Design Variables")
            self.variables_editor = DesignVariablesEditor(study, variables, workbench=workbench)
            self.variables_editor.changed.connect(lambda: self.workbench.mark_dirty("solver"))
            variables.body_layout.addWidget(self.variables_editor)
            self.body.addWidget(variables)
            form = self.form(study.solver, layouts.shape_opt_solver_layout(study))
            form.changed.connect(self._changed)
            limits = QtWidgets.QPushButton("Regional and Load Case Limits…")
            limits.setToolTip("Limits on one selection or one load case, and displacement components.")
            limits.clicked.connect(self._edit_response_limits)
            form.section("Objective and Limits").body_layout.addWidget(limits)
            self._add_protected_faces(form.section("Morphing").body_layout)
            self._add_solver_tools(workbench)
            self.write_input = None
            return
        if study.kind == "fea":
            form = self.form(study.solver, layouts.fea_solver_layout(study))
            form.changed.connect(self._changed)
        else:
            # Spot welds join the parts and stay open; the other groups start closed.
            sections = [
                replace(item, collapsed=True)
                if isinstance(item, Section) and item.title != "Spot Welds" else item
                for item in layouts.crash_solver_layout(study)
            ]
            form = self.form(study.solver, sections)
            form.changed.connect(self._changed)
        solver = "CalculiX" if study.kind == "fea" else "OpenCourant"
        write_input = QtWidgets.QPushButton("Write Input File…")
        write_input.setToolTip(f"Write the {solver} input of this study to a folder without solving.")
        write_input.clicked.connect(self.workbench.write_input_file)
        self.body.addWidget(write_input, alignment=QtCore.Qt.AlignLeft)
        self.write_input = write_input
        if study.kind == "fea":
            self._add_solver_tools(workbench)

    def _add_solver_tools(self, workbench) -> None:
        actions = QtWidgets.QHBoxLayout()
        tools = [
            ("Check Model", workbench.check_calculix_model),
            ("Job Monitor", workbench.show_job_monitor),
        ]
        if self.study.kind == "fea":
            tools.append(("Keyword Editor…", self._open_keyword_editor))
        for label, callback in tools:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            actions.addWidget(button)
        self.body.addLayout(actions)

    def _open_keyword_editor(self) -> None:
        from .advanced_dialogs import KeywordEditorDialog

        existing = ""
        for edit in getattr(self.study, "keyword_edits", []) or []:
            if isinstance(edit, dict) and edit.get("action") in {"append_step", "append_model", "override_deck"}:
                existing = str(edit.get("text") or "")
        if not existing:
            existing = (
                "** Custom CalculiX keyword blocks appended to the analysis step\n"
                "*CONTROLS, PARAMETERS=TIME INCREMENTATION\n"
                "8, 10, 9, 16, 10, 4, , 10, , ,\n"
            )
        dlg = KeywordEditorDialog(existing, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            text = dlg.rendered_deck().strip()
            edits = [
                e for e in (getattr(self.study, "keyword_edits", None) or [])
                if not (isinstance(e, dict) and e.get("source") == "keyword_editor_ui")
            ]
            if text:
                edits.append({"action": "append_step", "step_index": 0, "text": text, "source": "keyword_editor_ui"})
            self.study.keyword_edits = edits
            self.workbench.mark_dirty("solver")

    def _edit_response_limits(self) -> None:
        from pylcss.cae.studies.shape_responses import RESPONSE_UNITS, validate_response_limits
        from .forms import flush_pending_edits

        study = self.study
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Regional and Load Case Limits")
        dialog.resize(690, 360)
        layout = QtWidgets.QVBoxLayout(dialog)
        table = QtWidgets.QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["Response", "Load case", "Selection", "Upper limit"])
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)
        cases = {case.name: case.name for case in study.load_case_list()}
        scopes = {name: name for name, scope in study.selection_sets.items() if not scope.is_condition()}

        def combo(values, current):
            widget = QtWidgets.QComboBox(table)
            for value, label in values.items():
                widget.addItem(label, value)
            if current not in values:
                widget.addItem(str(current), current)
            widget.setCurrentIndex(widget.findData(current))
            return widget

        def add(record):
            row = table.rowCount()
            table.insertRow(row)
            widgets = [
                combo({name: f"{name} ({unit})" for name, unit in RESPONSE_UNITS.items()}, record["response"]),
                combo({"": "All cases", **cases}, record.get("case", "")),
                combo({"": "Whole model", **scopes}, record.get("scope", "")),
                NumberEdit(record.get("limit", 0.0), minimum=0.0, parent=table),
            ]
            for col, widget in enumerate(widgets):
                table.setCellWidget(row, col, widget)
            table.selectRow(row)

        for record in study.solver.get_property("response_limits") or []:
            add(record)
        actions = QtWidgets.QHBoxLayout()
        append = QtWidgets.QPushButton("Add Limit")
        append.clicked.connect(lambda: add({"response": "Stress"}))
        remove = QtWidgets.QPushButton("Remove Selected Limit")
        remove.clicked.connect(lambda: table.removeRow(table.currentRow()) if table.currentRow() >= 0 else None)
        actions.addWidget(append)
        actions.addWidget(remove)
        actions.addStretch()
        layout.addLayout(actions)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def commit():
            flush_pending_edits(dialog)
            records = [
                {
                    "response": table.cellWidget(row, 0).currentData(),
                    "case": table.cellWidget(row, 1).currentData(),
                    "scope": table.cellWidget(row, 2).currentData(),
                    "limit": table.cellWidget(row, 3).value(),
                }
                for row in range(table.rowCount())
            ]
            try:
                validate_response_limits(study, records)
            except StudyError as exc:
                QtWidgets.QMessageBox.warning(dialog, dialog.windowTitle(), str(exc))
                return
            study.solver.set_property("response_limits", records)
            self.workbench.mark_dirty("solver")
            dialog.accept()

        buttons.accepted.connect(commit)
        dialog.exec()

    def _add_protected_faces(self, layout: QtWidgets.QVBoxLayout) -> None:
        """The saved face selections that must not move during morphing."""
        layout.addWidget(QtWidgets.QLabel("Protected faces"))
        regions = QtWidgets.QListWidget()
        regions.setMaximumHeight(120)
        labels = self.study.selection_sets
        enabled = set(self.study.solver.get_property("protected_selection_sets") or [])
        for name, scope in labels.items():
            if scope.get_property("entity_type") != "Face" or scope.is_condition():
                continue
            item = QtWidgets.QListWidgetItem(name, regions)
            item.setCheckState(QtCore.Qt.Checked if name in enabled else QtCore.Qt.Unchecked)
        if regions.count():
            layout.addWidget(_hint("Checked faces stay fixed during mesh morphing. Double-click to preview."))
            layout.addWidget(regions)

            def changed(_item):
                names = [regions.item(row).text() for row in range(regions.count())
                         if regions.item(row).checkState() == QtCore.Qt.Checked]
                self.study.solver.set_property("protected_selection_sets", names)
                self.workbench.mark_dirty("solver")

            regions.itemChanged.connect(changed)
            regions.itemDoubleClicked.connect(lambda item: self.workbench.show_selection(
                labels[item.text()], include_solver=True,
            ))
        else:
            layout.addWidget(_hint("Save a CAD face selection from an Applies To panel to protect it here."))

    def _changed(self, name, _value) -> None:
        if name in {"visualization", "deformation_scale", "disp_scale"}:
            self.workbench.apply_display_settings()
            return
        if name in {"analysis_type", "prestressed_modal"}:
            # Loads and load cases appear or leave the outline and the 3D view.
            self.workbench.mark_dirty("analysis")
            self.workbench._current_key = ("solver", None)
            self.workbench.refresh_outline()
        else:
            self.workbench.mark_dirty("solver")


class ConnectionsPage(Page):
    """How the parts of an assembly are joined."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, "Connections")
        self.body.addWidget(_hint(
            "Touching parts are joined automatically by the connection type. Add a pair to set "
            "another type, friction or faces for two parts."
        ))
        form = self.form(self.study.solver, layouts.connections_layout(self.study))
        form.changed.connect(lambda *_: workbench.mark_dirty("solver"))
        preview = QtWidgets.QPushButton("Preview Connections")
        preview.setToolTip("Find the interfaces between the parts and show them in the 3D view.")
        preview.clicked.connect(workbench.preview_connections)
        self.body.addWidget(preview)


# -- results -------------------------------------------------------------------------

def _topology_cad_state(payload: dict, *, building: bool) -> tuple[str, str, str, bool]:
    """Build CAD button text, enabled state and the status line of a topology result."""
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
    from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats
    from pylcss.cae.user_interface.cad.inspector_topology import _topopt_cad_export_error

    has_cad = cached_cad_shape(payload, "auto") is not None
    supports_cad = "STEP" in topopt_export_formats(payload)
    report = payload.get("cad_reconstruction") if isinstance(payload.get("cad_reconstruction"), dict) else {}
    solid_error = _topopt_cad_export_error(report) if has_cad else None
    display_failed = bool(has_cad and payload.get("_cad_display_error"))
    notes = [str(report["error"])] if report.get("error") else []
    warnings = report.get("warnings") or ()
    notes.extend([str(warnings)] if isinstance(warnings, str) else [str(w) for w in warnings if w])
    if not supports_cad:
        status = "The lattice mesh is ready. Export it as STL."
    elif building:
        status = "Building CAD in the background."
    elif has_cad and solid_error:
        status = ("Fitted CAD surfaces are available for inspection; STEP solid export is unavailable. "
                  "Rebuild CAD to retry solid construction.")
        notes.insert(0, solid_error)
    elif display_failed:
        status = "CAD is built, but its display failed. Retry the CAD display."
    elif has_cad:
        faces = report.get("cad_face_count_after_feature_healing", report.get("cad_face_count"))
        status = str(report.get("method") or "CAD B-rep") + (f", {int(faces)} faces" if faces is not None else "")
        status += ". Ready for STEP export."
    elif report.get("failed"):
        status = "CAD reconstruction failed. Build CAD to retry."
    else:
        status = "Build CAD creates the CAD body for viewing and STEP export."
    text = ("Rebuild CAD" if has_cad and solid_error else "Retry CAD Display" if display_failed
            else "CAD Built" if has_cad else "Build CAD")
    enabled = supports_cad and not building and (not has_cad or display_failed or bool(solid_error))
    return text, status, "\n".join(dict.fromkeys(notes)), enabled


class ResultsPage(Page):
    def __init__(self, workbench) -> None:
        super().__init__(workbench, "Results")
        # The workbench puts its result display settings (field, markers) here.
        self.display_index = self.body.count()
        result = workbench.result
        if result is None:
            text = "Generate the lattice to see results." if self.study.kind == "lattice" else "Run the study to see results."
            self.body.addWidget(_hint(text))
            return
        if len(result.results) > 1:
            form = FieldGrid()
            cases = QtWidgets.QComboBox()
            cases.addItems(list(result.results))
            cases.setCurrentText(workbench.active_case or next(iter(result.results)))
            cases.currentTextChanged.connect(workbench.show_case)
            self._case_combo = cases
            form.add_row("Load case", cases)
            self.body.addWidget(form)
            self.display_index = self.body.count()
        payload = result.case(workbench.active_case) if workbench.active_case else result.primary
        payload = payload or {}
        if self.study.kind == "fea" and payload.get("stress") is not None and not payload.get("is_envelope"):
            refine = QtWidgets.QPushButton("Compare with Refined Mesh…")
            refine.setToolTip("Solve a finer mesh and compare stress at the node nearest the same reference point.")
            refine.clicked.connect(workbench.refine_fea_result)
            self.body.addWidget(refine)
            converge = QtWidgets.QPushButton("Mesh Convergence…")
            converge.clicked.connect(workbench.run_mesh_convergence)
            self.body.addWidget(converge)
        if self.study.kind == "crash":
            self.status_box = SectionPanel("Run Status")
            self._status_form = QtWidgets.QFormLayout(_section_host(self.status_box))
            self.body.addWidget(self.status_box)
            self.display_index = self.body.count()
        if self.study.kind == "topopt":
            actions = QtWidgets.QHBoxLayout()
            self.generate_lattice = QtWidgets.QPushButton("Generate Lattice")
            self.generate_lattice.clicked.connect(lambda: workbench.run_topology_result_action("lattice"))
            actions.addWidget(self.generate_lattice)
            self.build_cad = QtWidgets.QPushButton("Build CAD")
            self.build_cad.clicked.connect(lambda: workbench.run_topology_result_action("cad"))
            actions.addWidget(self.build_cad)
            self.verify_fea = QtWidgets.QPushButton("Verify with FEA")
            self.verify_fea.clicked.connect(lambda: workbench.run_topology_result_action("fea"))
            actions.addWidget(self.verify_fea)
            self.body.addLayout(actions)
            self.cad_status = _hint("")
            self.body.addWidget(self.cad_status)
        self.summary_box = SectionPanel("Summary")
        self._summary_form = QtWidgets.QFormLayout(_section_host(self.summary_box))
        self._summary_form.setContentsMargins(0, 0, 0, 0)
        self._summary_form.setHorizontalSpacing(10)
        self._summary_form.setVerticalSpacing(4)
        self._summary_form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        if self.study.kind == "lattice":
            self._summary_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.body.addWidget(self.summary_box)
        self.topology_warnings = None
        if self.study.kind == "topopt":
            self.topology_warnings = _hint("")
            warnings_box = SectionPanel("Warnings")
            warnings_box.body_layout.addWidget(self.topology_warnings)
        self.update_summary(payload)
        if self.study.kind == "topopt":
            self.display_index = self.body.count()
            self._add_density_preview(payload)
        if self.study.kind == "lattice":
            elapsed = f"Generated in {result.elapsed_s:.1f} s."
        elif self.study.kind == "crash":
            elapsed = f"Elapsed time {result.elapsed_s:.1f} s"
        else:
            elapsed = f"Solved in {result.elapsed_s:.1f} s."
        self.body.addWidget(_hint(elapsed))
        if self.topology_warnings is not None:
            self.body.addWidget(warnings_box)
        elif result.warnings:
            box = SectionPanel("Warnings")
            box_layout = box.body_layout
            for warning in dict.fromkeys(result.warnings):
                box_layout.addWidget(_hint(str(warning)))
            self.body.addWidget(box)
        if self.study.kind == "topopt":
            self._add_fea_verification(payload)
        if self.study.kind == "lattice":
            export = QtWidgets.QPushButton("Export…")
            export.setToolTip("STL for printing; a CalculiX beam/shell mesh (.inp) of strut and sheet cells; "
                              "a faceted STEP solid for CAD.")
            export.clicked.connect(workbench.export_lattice_stl)
            self.body.addWidget(export)
        if self.study.kind == "crash":
            if payload.get("frames"):
                playback = QtWidgets.QPushButton("Show Playback")
                playback.setToolTip("Open or restore the 3D impact animation toolbar")
                playback.clicked.connect(workbench.show_crash_playback)
                self.body.addWidget(playback)
            histories = (payload.get("histories") or {}).get("raw") or {}
            if len(histories.get("time_ms", [])) >= 2:
                curves = QtWidgets.QPushButton("Crash Curves")
                curves.clicked.connect(workbench.show_crash_curves)
                self.body.addWidget(curves)
            tables = QtWidgets.QPushButton("Checks && Tables")
            tables.clicked.connect(lambda: workbench.results.open_detailed_results("crash_checks"))
            self.body.addWidget(tables)
            from pylcss.cae.solver_backends.opencourant_results import crash_result_filters

            if crash_result_filters(payload) is not None:
                filters = SettingsForm(self.study.solver, layouts.crash_filter_layout())
                filters.changed.connect(lambda *_: workbench.refilter_crash_results())
                self.body.addWidget(filters)
        else:
            tables = QtWidgets.QPushButton("Detailed Results")
            tables.clicked.connect(lambda: workbench.results.open_detailed_results("overview"))
            self.body.addWidget(tables)
        if self.study.kind in {"fea", "shape_opt", "size_opt"} and payload.get("stress") is not None:
            if not payload.get("is_envelope"):
                probe = QtWidgets.QPushButton("Probe Point or Path…")
                probe.clicked.connect(workbench.probe_structural_result)
                self.body.addWidget(probe)
            if payload.get("_baseline_contour"):
                compare = QtWidgets.QPushButton("Show Baseline Stress")
                compare.setCheckable(True)
                compare.setToolTip("Compare stress on the same scale using undeformed geometry.")

                def compare_toggled(baseline):
                    compare.setText("Show Selected Design Stress" if baseline else "Show Baseline Stress")
                    workbench.show_optimization_stress(baseline)

                compare.toggled.connect(compare_toggled)
                self.body.addWidget(compare)
        if self.study.kind == "topopt":
            self.export_geometry = QtWidgets.QPushButton("Export Geometry…")
            self.export_geometry.clicked.connect(lambda: workbench.run_topology_result_action("export"))
            self.body.addWidget(self.export_geometry)
        if self.study.kind in {"shape_opt", "size_opt"}:
            opt = payload.get("shape_opt") if isinstance(payload.get("shape_opt"), dict) else {}
            best_vars = opt.get("best_variables") or []
            if best_vars:
                vars_box = SectionPanel("Optimized Variables")
                vars_form = QtWidgets.QFormLayout(_section_host(vars_box))
                vars_form.setContentsMargins(0, 0, 0, 0)
                vars_form.setHorizontalSpacing(10)
                vars_form.setVerticalSpacing(4)
                for bv in best_vars:
                    unit = f" {bv['unit']}" if bv.get("unit") else ""
                    val_txt = f"{float(bv['initial']):.4g} → {float(bv['optimal']):.4g}{unit}"
                    lbl = QtWidgets.QLabel(val_txt)
                    lbl.setStyleSheet("font-weight: 600;")
                    vars_form.addRow(str(bv.get("name") or ""), lbl)
                self.body.addWidget(vars_box)
            opt_actions = QtWidgets.QHBoxLayout()
            export_step = QtWidgets.QPushButton("Export STEP…")
            export_step.setToolTip("Export the selected design as a watertight B-Rep STEP file.")
            export_step.clicked.connect(workbench.export_shape_opt_step)
            opt_actions.addWidget(export_step)
            if opt.get("has_morphed_meshes") or opt.get("morphed_component_meshes"):
                export_stl = QtWidgets.QPushButton("Export STL…")
                export_stl.clicked.connect(workbench.export_shape_opt_stl)
                opt_actions.addWidget(export_stl)
            if opt.get("has_parametric_variables"):
                apply_btn = QtWidgets.QPushButton("Apply CAD Parameters")
                apply_btn.clicked.connect(workbench.apply_shape_opt_parameters)
                opt_actions.addWidget(apply_btn)
            if opt_actions.count():
                self.body.addLayout(opt_actions)
            if opt:
                verify = QtWidgets.QPushButton("Verify Design with FEA…")
                verify.setToolTip("Export the selected design to STEP and independently remesh it in a new FEA study.")
                verify.clicked.connect(workbench.verify_shape_opt_step)
                self.body.addWidget(verify)
        if self.study.kind in {"fea", "crash", "topopt", "shape_opt", "size_opt"}:
            export = QtWidgets.QPushButton("Export Results…")
            export.setToolTip("Save the result fields and key values as JSON or HDF5.")
            export.clicked.connect(lambda: workbench.export_results())
            self.body.addWidget(export)
        export_pdf = QtWidgets.QPushButton("Export Report (PDF)…")
        export_pdf.setToolTip(
            "Save a complete PDF engineering report including 3-D views, setup, tables and charts."
        )
        export_pdf.clicked.connect(lambda: workbench.export_report_pdf())
        self.body.addWidget(export_pdf)
        if self.study.kind == "topopt":
            self.refresh_topology_actions(payload)

    def _add_fea_verification(self, payload: dict) -> None:
        """Settings of the independent FEA run by Verify with FEA, collapsed by default."""
        from pylcss.cae.user_interface.cad.inspector_controls import InspectorSection
        from pylcss.cae.user_interface.cad.inspector_topopt_fea import topopt_fea_settings_group

        node = self.study.solver
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            result = payload
        worker = getattr(getattr(self.workbench, "topopt_panel", None), "_topopt_fea_worker", None)

        def store(name, value):
            node.set_property(name, value)
            modified = getattr(self.workbench, "_set_modified", None)
            if callable(modified):
                modified()

        group = topopt_fea_settings_group(
            node, result, running=worker is not None and worker.isRunning(),
            set_property=store, on_status_changed=lambda: self.update_summary(result),
        )
        self._fea_status = group.status_label
        expanded = bool(getattr(self.workbench, "_fea_verification_expanded", False))
        section = InspectorSection("FEA Verification", group, expanded, parent=self)

        def remember(checked):
            try:
                self.workbench._fea_verification_expanded = bool(checked)
            except AttributeError:
                pass

        section.toggle.toggled.connect(remember)
        self.body.addWidget(section)

    def set_fea_status(self, message: str) -> None:
        label = getattr(self, "_fea_status", None)
        if label is not None:
            try:
                label.setText(str(message))
            except RuntimeError:
                self._fea_status = None

    def refresh_topology_actions(self, payload=None) -> None:
        if not hasattr(self, "build_cad"):
            return
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import lattice_generation_unavailable_reason
        from pylcss.cae.design_studio.topology_optimization.verification.fea_analysis import topopt_fea_unavailable_reason

        result = self.workbench.result
        if payload is None and result is not None:
            payload = result.case(self.workbench.active_case)
        payload = payload or {}
        busy = bool(getattr(self.workbench, "_execution_is_active", lambda: False)()
                    or getattr(self.workbench, "_active_topopt_subworkers", lambda: [])())
        panel = getattr(self.workbench, "topopt_panel", None)
        cad_worker = getattr(panel, "_topopt_cad_preview_worker", None)
        fea_worker = getattr(panel, "_topopt_fea_worker", None)
        building = cad_worker is not None and cad_worker.isRunning()
        ready = cached_cad_shape(payload, "auto") is not None
        lattice = bool(payload.get("lattice_optimization") or payload.get("generated_lattice"))
        generated = bool(payload.get("generated_lattice"))
        generation_reason = lattice_generation_unavailable_reason(payload) if lattice else ""
        self.generate_lattice.setVisible(lattice and not generated)
        self.generate_lattice.setEnabled(not busy and lattice and not generation_reason)
        self.generate_lattice.setToolTip(generation_reason or "Generate the physical lattice from the optimized density field.")
        self.build_cad.setVisible(not lattice or bool(generation_reason and not generated))
        cad_text, cad_status, cad_notes, cad_enabled = _topology_cad_state(payload, building=building)
        self.build_cad.setEnabled(not busy and bool(payload) and cad_enabled)
        self.build_cad.setText("Build Lattice Envelope" if lattice else cad_text)
        self.build_cad.setToolTip(cad_status)
        self._refresh_threshold_action(busy)
        status_label = getattr(self, "cad_status", None)
        if status_label is not None:
            show = bool(payload) and (not self.build_cad.isHidden() or ready or building)
            status_label.setText(cad_status if show else "")
            status_label.setToolTip(cad_notes)
            status_label.setVisible(bool(status_label.text()))
        export = getattr(self, "export_geometry", None)
        if export is not None:
            formats = topopt_export_formats(payload) if payload else ()
            export.setEnabled(not busy and bool(formats))
            export.setToolTip("Save the result geometry as " + " or ".join(formats) + "."
                              if formats else "Run the study first.")
        if getattr(self, "_fea_status", None) is not None:
            from pylcss.cae.user_interface.cad.inspector_topopt_fea import topopt_fea_status_text

            self.set_fea_status(topopt_fea_status_text(
                getattr(self.study.solver, "_last_result", None) or payload,
                fea_worker is not None and fea_worker.isRunning(),
            ))
        reason = topopt_fea_unavailable_reason(payload)
        self.verify_fea.setVisible(not lattice or generated)
        self.verify_fea.setText("Verify Lattice with FEA" if lattice else "Verify with FEA")
        self.verify_fea.setEnabled(not busy and not reason)
        self.verify_fea.setToolTip(
            reason or "Run independent linear FEA for every load case. Standard uses one mesh. "
            "Select Mesh Convergence in FEA Verification to enable refinement."
        )

    def _add_density_preview(self, payload):
        """Retained threshold: preview it in the Density view, Apply rebuilds the geometry."""
        from pylcss.cae.user_interface.cad.result_fields import density_preview_values

        values = density_preview_values(payload)
        if values is None:
            return
        applied = round(100 * float(payload.get("density_cutoff", .3)))
        box = SectionPanel("Retained Threshold")
        form = QtWidgets.QFormLayout(_section_host(box))
        threshold = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        threshold.setRange(1, 95)
        threshold.setValue(round(100 * float(payload.get("_density_preview_cutoff", applied / 100))))
        threshold.setAccessibleName("Retained threshold")
        value_label = QtWidgets.QLabel()
        self.apply_threshold = QtWidgets.QPushButton("Apply")
        self._threshold_slider, self._applied_threshold = threshold, applied

        def display(percent):
            cutoff = percent / 100
            count = len(values) - values.searchsorted(values.dtype.type(cutoff))
            value_label.setText(f"{cutoff:.2f} · {count / len(values):.1%} of design voxels")

        timer = QtCore.QTimer(threshold)
        timer.setSingleShot(True)
        timer.setInterval(100)
        timer.timeout.connect(lambda: self.workbench.preview_topology_density(threshold.value() / 100))

        def preview(percent):
            display(percent)
            self._refresh_threshold_action()
            if not timer.isActive():
                timer.start()

        threshold.valueChanged.connect(preview)
        self.apply_threshold.clicked.connect(
            lambda: self.workbench.apply_retained_threshold(threshold.value() / 100)
        )
        display(threshold.value())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(threshold, 1)
        row.addWidget(self.apply_threshold)
        form.addRow("Threshold", row)
        form.addRow(value_label)
        box.setToolTip(
            "Elements whose density reaches the retained threshold form the result geometry. "
            "Moving the slider previews them in the Density view; Apply rebuilds the result "
            "geometry from the solved densities without optimizing again."
        )
        self.body.addWidget(box)
        self._refresh_threshold_action()

    def _refresh_threshold_action(self, busy: bool | None = None) -> None:
        button = getattr(self, "apply_threshold", None)
        if button is None:
            return
        if busy is None:
            busy = bool(getattr(self.workbench, "_execution_is_active", lambda: False)()
                        or getattr(self.workbench, "_active_topopt_subworkers", lambda: [])())
        result = self.workbench.result
        solved = result is not None and (result.primary or {}).get("solver_result") is not None
        changed = self._threshold_slider.value() != self._applied_threshold
        button.setEnabled(not busy and solved and changed)
        button.setToolTip(
            "Run the study again to change the threshold of this result." if not solved
            else f"Rebuild the result geometry at {self._threshold_slider.value() / 100:.2f}. "
            "Built CAD and FEA verification of the current geometry are discarded."
        )

    def update_summary(self, payload: dict | None) -> None:
        while self._summary_form.rowCount():
            self._summary_form.removeRow(0)
        if not isinstance(payload, dict):
            self.summary_box.setVisible(False)
            return
        from pylcss.cae.user_interface.cad.result_presentation import (
            crash_status_rows, fea_context_rows, metric_value,
        )

        if self.study.kind == "crash":
            while self._status_form.rowCount():
                self._status_form.removeRow(0)
            for label, value in crash_status_rows(payload):
                state = QtWidgets.QLabel(value)
                state.setStyleSheet("font-weight: 600;")
                self._status_form.addRow(label, state)

        rows: list[tuple[str, str]] = []
        metric_help: dict[str, str] = {}
        rtype = str(payload.get("type") or "").lower()
        if self.study.kind in {"fea", "shape_opt", "size_opt"}:
            combo = getattr(self, "_case_combo", None)
            if combo is not None:
                blocker = QtCore.QSignalBlocker(combo)
                combo.setCurrentText(self.workbench.active_case or combo.currentText())
                del blocker
            rows.extend(fea_context_rows(payload, include_case=combo is None))
        verification = payload.get("cad_verification") or (payload.get("shape_opt") or {}).get("verification") or {}
        if verification:
            rows.append(("STEP verification", str(verification.get("status") or "Pending")))
            for row in verification.get("results") or []:
                text = f"{float(row['stress_mpa']):.1f} MPa"
                label = "Verified stress" + (f" · {row['case']}" if len(verification.get("results")) > 1 else "")
                rows.append((label, text))
            if verification.get("failures"):
                rows.append(("Verification findings", "\n".join(verification["failures"])))
        convergence = payload.get("mesh_convergence") or {}
        if convergence:
            rows.append(("Mesh convergence", f"{convergence['status']} · {convergence['response']}"))
            if verification.get("scope_note"):
                rows.append(("Verification selections", str(verification["scope_note"])))
        if self.study.kind in {"shape_opt", "size_opt"} and isinstance(payload.get("shape_opt"), dict):
            opt = payload["shape_opt"]
            rows.append(("Optimization result", str(opt.get("status") or "")))
            step_export = opt.get("step_export") or verification
            faceted = step_export.get("faceted_parts") or []
            if faceted:
                rows.append(("STEP surface", "Faceted · " + ", ".join(faceted)))
            smooth = {
                name: gap for name, gap in (step_export.get("surface_deviation") or {}).items()
                if name not in faceted
            }
            if smooth:
                rows.append(("STEP surface", "\n".join(
                    f"Smooth · {name}: within {gap['max_mm']:.2g} mm of the analysed mesh "
                    f"(mean {gap['mean_mm']:.2g} mm)"
                    for name, gap in smooth.items()
                )))
            rows.append((
                "Optimizer",
                f"{opt.get('optimizer', '')}\n"
                f"{int(opt.get('valid_evaluations', 0))}/{int(opt.get('evaluations', 0))} trials valid · "
                f"{int(opt.get('feasible_evaluations', 0))} feasible",
            ))
            if opt.get("stop_reason"):
                rows.append(("Stopped", str(opt["stop_reason"])))
            history = opt.get("history") or []
            selected = int(opt.get("selected_evaluation", -1))
            margins = next(
                (entry.get("constraint_margins") or {} for entry in history if entry.get("eval") == selected),
                {},
            )
            if margins:
                rows.append(("Constraint margin", "\n".join(
                    f"{name}: {100.0 * float(value):+.1f} %"
                    + (" (active)" if abs(float(value)) <= 0.02 else "")
                    for name, value in margins.items()
                )))
            for note in opt.get("notes") or []:
                rows.append(("Note", str(note)))
            base = opt.get("baseline") or {}
            best = opt.get("optimized") or {}
            if base.get("mass_kg") is not None and best.get("mass_kg") is not None:
                pct = float(opt.get("mass_change_pct") or 0.0)
                rows.append(("Mass", f"{float(base['mass_kg']):.3g} → {float(best['mass_kg']):.3g} kg ({pct:+.1f}%)"))
            if base.get("metric_stress_mpa") is not None and best.get("metric_stress_mpa") is not None:
                lim = float(opt.get("stress_limit_mpa") or 0.0)
                design = float(opt.get("stress_design_limit_mpa") or lim)
                lim_txt = f" (limit {lim:g})" if lim > 0.0 else ""
                if 0.0 < design < lim - 1e-9:
                    lim_txt = f" (limit {lim:g}, optimized to {design:.4g})"
                metric_label = {
                    "Peak Nodal": "Maximum von Mises",
                    "P99.5 (Robust)": "von Mises at 99.5 % of volume",
                    "P99 (Robust)": "von Mises at 99 % of volume",
                }.get(str(opt.get("stress_metric") or "Peak Nodal"), "Stress")
                rows.append((
                    metric_label,
                    f"{float(base['metric_stress_mpa']):.1f} → {float(best['metric_stress_mpa']):.1f} MPa{lim_txt}",
                ))
                if not str(opt.get("stress_metric") or "Peak Nodal").startswith("Peak"):
                    rows.append((
                        "Maximum von Mises, all nodes",
                        f"{float(base.get('peak_stress_mpa') or 0.0):.1f} → "
                        f"{float(best.get('peak_stress_mpa') or 0.0):.1f} MPa",
                    ))
        if rtype == "modal":
            modes = payload.get("modes") or []
            rows.append(("Modes", str(len(modes))))
            if payload.get("active_mode") is not None:
                rows.append(("Active mode", str(payload["active_mode"])))
            if payload.get("frequency_hz") is not None:
                rows.append(("Frequency", metric_value(payload["frequency_hz"], "Hz")))
        elif self.study.kind == "crash":
            metrics = payload.get("crash_metrics") or {}
            def _mval(key: str, mkey: str | None = None):
                val = payload.get(key)
                if val is None and mkey:
                    val = metrics.get(mkey)
                return val

            peak_f = _mval("peak_force", "peak_crushing_force_kN")
            mean_f = _mval("mean_force", "mean_crushing_force_kN")
            cfe = _mval("crush_force_efficiency", "crush_force_efficiency")
            e_abs = _mval("absorbed_energy_kj", "absorbed_energy_kJ")
            sea = _mval("specific_energy_absorption", "specific_energy_absorption_kJ_kg")
            stroke = _mval("crush_distance", "useful_crush_stroke_mm")
            peak_g = _mval("peak_acceleration_g", "peak_acceleration_g")
            n_failed = payload.get("n_failed")
            if peak_f is not None:
                filtering = (payload.get("histories") or {}).get("processing", {}).get("force_filter", {})
                suffix = f" · CFC {filtering['cfc']}" if filtering.get("applied") else " · unfiltered"
                rows.append(("Peak force", metric_value(peak_f, "kN") + suffix))
            if mean_f is not None:
                rows.append(("Mean force", metric_value(mean_f, "kN")))
            if cfe is not None:
                rows.append(("Crush force efficiency", f"{float(cfe) * 100.0:.1f} %"))
            if e_abs is not None:
                rows.append(("Internal energy at end", metric_value(e_abs, "kJ")))
            if sea is not None:
                rows.append(("Specific energy absorption", metric_value(sea, "kJ/kg")))
            if stroke is not None:
                rows.append(("Crush stroke", metric_value(stroke, "mm")))
            if peak_g is not None and float(peak_g) > 0.0:
                histories = payload.get("histories") or {}
                measurement = histories.get("measurement") or {}
                label = "Peak impact-face acceleration" if measurement.get("effective_prescribed_wall") else "Peak deceleration"
                accel_filter = histories.get("processing", {}).get("acceleration_filter", {})
                suffix = f" · CFC {accel_filter['cfc']}" if accel_filter.get("applied") else " · unfiltered"
                rows.append((label, metric_value(peak_g, "g") + suffix))
            if payload.get("peak_stress") is not None:
                rows.append(("Peak von Mises", metric_value(payload["peak_stress"], "MPa")))
            if payload.get("peak_thinning_percent") is not None:
                rows.append(("Peak shell thinning", f"{float(payload['peak_thinning_percent']):.1f} %"))
            if n_failed is not None:
                rows.append(("Eroded elements", str(int(n_failed))))
            if payload.get("spot_weld_count"):
                rows.append(("Broken spot welds", f"{int(payload.get('failed_spot_welds') or 0)} of "
                                                  f"{int(payload['spot_weld_count'])}"))
            for part in payload.get("part_results") or []:
                if isinstance(part, dict) and part.get("absorbed_energy_kj") is not None:
                    rows.append((f"{part.get('name')}: internal energy",
                                 metric_value(part["absorbed_energy_kj"], "kJ")))
        elif rtype in {"fea", "external_solver"}:
            if payload.get("peak_stress_nodal") is not None:
                rows.append(("Peak von Mises stress", metric_value(payload["peak_stress_nodal"], "MPa")))
            if payload.get("peak_displacement") is not None:
                rows.append(("Peak displacement", metric_value(payload["peak_displacement"], "mm")))
            if payload.get("peak_plastic_strain") is not None:
                rows.append(("Peak equivalent plastic strain", metric_value(payload["peak_plastic_strain"])))
            if payload.get("peak_stress_error_pct") is not None:
                rows.append(("Peak stress error estimate", metric_value(payload["peak_stress_error_pct"], "%")))
            min_fos = payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor"))
            if min_fos is not None:
                rows.append(("Minimum yield safety factor", metric_value(min_fos)))
            if payload.get("equilibrium_error_pct") is not None:
                err = float(payload["equilibrium_error_pct"])
                tag = "OK" if payload.get("equilibrium_balanced", err < 1.0) else "Check"
                rows.append(("Force equilibrium error", f"{err:.3g}% ({tag})"))
            if payload.get("moment_residual_nmm") is not None:
                rows.append(("Moment residual", metric_value(payload["moment_residual_nmm"], "N·mm")))
            if payload.get("mass") is not None:
                rows.append(("Mass", metric_value(payload["mass"], "kg", scale=1000.0)))
        elif rtype == "topopt_voxel" and self.study.kind == "lattice":
            from pylcss.cae.user_interface.cad.result_presentation import lattice_infill_metrics

            rows.extend((label, value) for label, value, _meaning in lattice_infill_metrics(payload))
        elif rtype == "topopt_voxel":
            from pylcss.cae.user_interface.cad.result_presentation import (
                fea_result,
                is_lattice_result,
                lattice_material_rows,
                run_status,
            )

            lattice_res = is_lattice_result(payload)
            lattice_solve = bool(payload.get("lattice_optimization") or payload.get("generated_lattice"))
            optimization = payload.get("topology_source") or payload
            is_opt = bool(optimization.get("lattice_optimization")) or not payload.get("generated_lattice")
            gate = payload.get("quality_gate") or {}
            if self.study.kind == "topopt":
                self.title_label.setText(f"Results · {str(gate.get('status') or 'Verification pending').capitalize()}")
                self.refresh_topology_actions(payload)
                warnings = list(payload.get("warnings") or [])
                cad = payload.get("cad_reconstruction") or {}
                warnings.extend(cad.get("warnings") or [])
                if payload.get("cad_error") or payload.get("fea_analysis_error"):
                    warnings.append(str(payload.get("cad_error") or payload["fea_analysis_error"]))
                self.topology_warnings.setText("\n\n".join(dict.fromkeys(warnings)))
                self.topology_warnings.parentWidget().setVisible(bool(warnings))
            rows.append(("Status", run_status(payload)))
            if is_opt and optimization.get("iterations") is not None:
                rows.append(("Optimization iterations" if lattice_solve else "Iterations", str(int(optimization["iterations"]))))
            final_vf = payload.get("final_vol_frac")
            target_vf = payload.get("target_vol_frac") if is_opt else None
            if lattice_solve:
                for label, value, meaning in lattice_material_rows(payload):
                    rows.append((label, value))
                    metric_help[label] = meaning
            elif target_vf is not None:
                rows.append(("Volume limit", metric_value(target_vf, "%", scale=100.0)))
            if not lattice_solve and final_vf is not None:
                rows.append(("Material retained", metric_value(final_vf, "%", scale=100.0)))
            if not lattice_res and payload.get("volume") is not None:
                rows.append(("Optimized volume", metric_value(payload["volume"], "mm³")))
            if not lattice_solve and not lattice_res and payload.get("recovered_design_volume") is not None:
                rows.append(("Recovered volume", metric_value(payload["recovered_design_volume"], "mm³")))
            if not lattice_solve and not lattice_res and payload.get("recovery_volume_delta_pct") is not None:
                rows.append(("Volume change on recovery", f"{float(payload['recovery_volume_delta_pct']):+.1f}%"))
            cad = payload.get("cad_reconstruction") or {}
            if cad.get("export_ready") is True and cad.get("cad_volume") is not None:
                rows.append(("CAD solid volume", metric_value(cad["cad_volume"], "mm³")))
            manufacturing = payload.get("manufacturing") if isinstance(payload.get("manufacturing"), dict) else {}
            mass_val = manufacturing.get("mass") if lattice_res else None
            if mass_val is None:
                mass_val = payload.get("mass")
            if mass_val is not None:
                mass_label = "Lattice mass" if lattice_res else "Simulated mass"
                rows.append((mass_label, metric_value(mass_val, "kg", scale=1000.0)))
            if not lattice_solve and not lattice_res and payload.get("recovered_design_mass") is not None:
                rows.append(("Recovered mass", metric_value(payload["recovered_design_mass"], "kg", scale=1000.0)))
            if is_opt:
                if optimization.get("compliance") is not None:
                    rows.append(("Optimized compliance" if lattice_solve else "Compliance", metric_value(optimization["compliance"], "N mm")))
                cases = [c for c in (optimization.get("structural_cases") or []) if isinstance(c, dict)]
                disps = [float(c["maximum_displacement"]) for c in cases if c.get("maximum_displacement") is not None]
                peak_disp = max(disps) if disps else optimization.get("peak_displacement")
                if peak_disp is not None:
                    rows.append(("Optimized peak displacement" if lattice_solve else "Peak displacement", metric_value(peak_disp, "mm")))
                if payload.get("stress_pnorm") is not None:
                    rows.append(("Aggregated stress", metric_value(payload["stress_pnorm"], "MPa")))
            lat_opt = payload.get("lattice_optimization")
            if isinstance(lat_opt, dict):
                rows.append((
                    "Lattice zones",
                    f"cells {float(lat_opt.get('lattice_fraction', 0.0)):.0%} · "
                    f"solid {float(lat_opt.get('solid_fraction', 0.0)):.0%} · "
                    f"void {float(lat_opt.get('void_fraction', 0.0)):.0%}",
                ))
                zc = lat_opt.get("zoning_compliance_change_pct")
                zv = lat_opt.get("zoning_volume_change_pct")
                if zc is not None:
                    ztxt = f"{float(zc):+.1f}% compliance"
                    if zv is not None:
                        ztxt += f" · {float(zv):+.1f}% volume"
                    rows.append(("Homogenized reanalysis", ztxt))
            if lattice_res:
                infill = payload.get("lattice_infill") if isinstance(payload.get("lattice_infill"), dict) else {}
                generated = payload.get("generated_lattice") if isinstance(payload.get("generated_lattice"), dict) else {}
                pattern = infill.get("pattern") or generated.get("cell_family") or manufacturing.get("structure")
                if pattern:
                    rows.append(("Cell pattern", str(pattern)))
                cell_sz = infill.get("cell_size") or generated.get("cell_size_mm") or manufacturing.get("cell_size_physical")
                if cell_sz is not None:
                    rows.append(("Cell size", metric_value(cell_sz, "mm")))
            analysis = fea_result(payload)
            if analysis:
                import numpy as np

                peak_vm = analysis.get("peak_stress_nodal", analysis.get("max_stress_gauss"))
                if peak_vm is None and analysis.get("stress") is not None:
                    arr = np.asarray(analysis["stress"], dtype=float)
                    peak_vm = float(np.max(arr)) if arr.size else None
                if peak_vm is not None:
                    rows.append(("FEA peak von Mises", metric_value(peak_vm, "MPa")))
                fea_disp = (payload.get("validation_summary") or {}).get("max_displacement",
                                                                          analysis.get("peak_displacement"))
                if fea_disp is None and analysis.get("displacement") is not None:
                    darr = np.asarray(analysis["displacement"], dtype=float).reshape(-1, 3)
                    fea_disp = float(np.max(np.linalg.norm(darr, axis=1))) if darr.size else None
                if fea_disp is not None:
                    rows.append(("FEA peak displacement", metric_value(fea_disp, "mm")))
                if analysis.get("load_case"):
                    rows.append(("FEA contour case", str(analysis["load_case"])))
                min_fos = analysis.get("minimum_yield_safety_factor", analysis.get("min_safety_factor"))
                if min_fos is not None:
                    rows.append(("FEA min safety", metric_value(min_fos)))
                convergence = analysis.get("convergence_study") or {}
                levels = [level for level in convergence.get("levels") or [] if isinstance(level, dict)]
                if levels or convergence.get("converged") is not None:
                    converged = convergence.get("converged")
                    mesh_text = "Not assessed" if converged is None else "Converged" if converged else "Not converged"
                    if levels and levels[-1].get("n_elements") is not None:
                        mesh_text += (f" · {int(levels[-1]['n_elements']):,} "
                                      f"{analysis.get('element_order') or 'C3D10'} elements")
                    rows.append(("FEA mesh", mesh_text))
            if self.study.kind != "topopt" and gate.get("status"):
                rows.append(("Checks", str(gate["status"])))
        for label, text in rows:
            val_label = QtWidgets.QLabel(text)
            val_label.setWordWrap(True)
            val_label.setStyleSheet("font-weight: 600;")
            if label in metric_help:
                val_label.setToolTip(metric_help[label])
            if label == "Volume limit check" and text == "Failed":
                val_label.setStyleSheet(_WARN_STYLE)
            if label == "Homogenized reanalysis":
                report = payload["lattice_optimization"]
                description = "Change from the optimized model to the homogenized void, lattice, and solid zones."
                cutoff = report.get("existence_cutoff")
                if cutoff is not None:
                    description += f" Envelope threshold {float(cutoff):.2f}."
                if report.get("compliance_aggregation"):
                    description += f" Compliance response: {report['compliance_aggregation']}."
                val_label.setToolTip(description)
            val_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self._summary_form.addRow(label, val_label)
        self.summary_box.setVisible(bool(rows))
