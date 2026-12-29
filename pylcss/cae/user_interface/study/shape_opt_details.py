# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings of one design variable: what it changes, and where on the part."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.selection import SelectionSettings
from pylcss.cae.studies.shape_optimization import (
    AXES_OPTIONS,
    DIMENSION_KINDS,
    DIRECTION_OPTIONS,
    FFD_REGION_OPTIONS,
    MORPH_VARIABLE_KINDS,
    dimension_label,
    part_dimensions,
    picked_faces,
)
from pylcss.cae.user_interface.entities import entity_count
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.choices import add_choices, choose, chosen

from .entries import NumberEdit, NumberListEdit
from .form_rows import FieldGrid, SectionPanel

PATTERNS = (
    tr("By stress"), tr("Same offset everywhere"), tr("Half wave along Z"), tr("Half wave along Y"),
    tr("Half wave along X"), tr("Full wave along Z"), tr("Half waves along Y and Z"), tr("Full wave along Y"),
    tr("Full wave along X"),
)

KIND_HELP = {
    "cad_param": tr("Rebuilds the part with another value of the dimension."),
    "section": tr("Changes the thickness of a shell or a dimension of a beam section."),
    "region_scale": tr("Scales the part or the picked faces about their center. 1.2 is 20% larger."),
    "face_offset": tr("Moves the picked faces and blends the change into the part."),
    "free_shape": tr("Moves the whole surface along its normal, by the stress of the baseline or in a smooth pattern. "
                     "By stress: material is added where the stress is high and removed where it is low."),
    "ffd_axis": tr("Widens the part toward one side, or in the middle."),
}


class _FacePicker:
    """What the workbench needs of a page to pick faces for a design variable."""

    def __init__(self, details: "VariableDetails", part: str, faces: list[int]) -> None:
        self._details = details
        self.selection = SelectionSettings("Region")
        self.selection.update({"part": part, "selector_type": "Picked", "entity_type": "Face"})
        self.selection.set_picked_entities(faces)

    def isVisible(self) -> bool:  # noqa: N802 - as QWidget
        return self._details.isVisible()

    def is_pick_mode(self) -> bool:
        return True

    def set_picked(self, indices: list[int], *, part_name: str | None = None) -> None:
        self.selection.set_picked_entities(sorted(set(indices)))
        self._details.set_faces(sorted(set(indices)), part_name)

    def set_picking(self, active: bool) -> None:
        self._details.set_picking(active)

    def show_live_count(self, indices: list[int]) -> None:
        self._details.show_face_count(len(indices))


class VariableDetails(SectionPanel):
    """The settings of the selected variable that its kind has."""

    changed = QtCore.Signal(dict)

    def __init__(self, workbench: Any) -> None:
        super().__init__("")
        self.workbench = workbench
        self._variable: dict[str, Any] = {}
        self._rows: list[tuple[QtWidgets.QWidget, Callable[[dict[str, Any]], bool]]] = []
        self._loading = False
        self.form = form = FieldGrid()
        self.body_layout.addWidget(form)

        def kind_in(*kinds: str) -> Callable[[dict[str, Any]], bool]:
            return lambda variable: variable["kind"] in kinds

        self.part = self._choice("part", tr("Part"), lambda _variable: len(workbench.study.parts) > 1)
        self.parameter = self._choice("parameter", tr("Dimension"), kind_in(*DIMENSION_KINDS))
        self.pattern = self._choice("mode_index", tr("Pattern"), kind_in("free_shape"))
        for mode, name in enumerate(PATTERNS):
            self.pattern.addItem(name, mode)
        self._add_faces(kind_in("face_offset", "region_scale"))
        self.direction = self._choice("direction", tr("Direction"), kind_in("face_offset"), DIRECTION_OPTIONS)
        self.end = self._choice("ffd_region", tr("Toward"), kind_in("ffd_axis"), FFD_REGION_OPTIONS)
        self.axes = self._choice("axes", tr("Axes"), kind_in("region_scale", "ffd_axis"), AXES_OPTIONS)
        self.sizes = NumberListEdit()
        self.sizes.setPlaceholderText(tr("All"))
        self.sizes.setToolTip(tr("Sizes that you can buy or make, for example 8, 10, 12."))
        self.sizes.committed.connect(lambda text: self._set("allowed_values", text))
        self._add(tr("Allowed values"), self.sizes, lambda _variable: True)
        self.transition = NumberEdit(minimum=0.0, special_zero=tr("Automatic"))
        self.transition.setToolTip(tr("Distance over which the change fades into the rest of the part."))
        self.transition.committed.connect(lambda value: self._set("blend_radius_mm", value))
        self._add(tr("Transition (mm)"), self.transition, kind_in(*MORPH_VARIABLE_KINDS))
        self.coupled = QtWidgets.QCheckBox(tr("Move touching parts too"))
        self.coupled.toggled.connect(lambda on: self._set("coupled", on))
        self._add(None, self.coupled,
                  lambda variable: variable["kind"] in MORPH_VARIABLE_KINDS and len(workbench.study.parts) > 1)
        self._add_preview(lambda variable: variable["kind"] != "section")

    # -- rows ----------------------------------------------------------------------
    def _add(self, label: str | None, editor: QtWidgets.QWidget, shown: Callable[[dict[str, Any]], bool],
             *, wide: bool = False) -> None:
        self.form.add_row(label, editor, wide=wide)
        self._rows.append((editor, shown))

    def _choice(self, key: str, label: str, shown: Callable[[dict[str, Any]], bool], options=()) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        add_choices(combo, options)
        combo.currentIndexChanged.connect(lambda _index: self._set(key, combo.currentData()))
        self._add(label, combo, shown)
        return combo

    def _add_faces(self, shown: Callable[[dict[str, Any]], bool]) -> None:
        host = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.faces_label = QtWidgets.QLabel()
        self.faces_label.setWordWrap(True)
        self.pick = QtWidgets.QPushButton(tr("Select in viewer"))
        self.pick.clicked.connect(self.start_picking)
        self.whole = QtWidgets.QPushButton(tr("Whole part"))
        self.whole.clicked.connect(self._use_whole_part)
        for widget in (self.faces_label, self.pick, self.whole):
            layout.addWidget(widget)
        self._add(tr("Faces"), host, shown)
        self.region = QtWidgets.QLineEdit()
        self.region.setPlaceholderText("z > -65")
        self.region.setToolTip(tr("Only the part of the surface that meets this condition moves. x, y and z in mm."))
        self.region.editingFinished.connect(lambda: self._set("region_filter", self.region.text().strip()))
        self._add(tr("Only where"), self.region, shown)

    def _add_preview(self, shown: Callable[[dict[str, Any]], bool]) -> None:
        host = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for bound, name, tip in (
            ("min", tr("Min"), tr("Show the part at the lower bound.")),
            ("", tr_c("column", "Baseline"), tr("Show the part as it is.")),
            ("max", tr("Max"), tr("Show the part at the upper bound.")),
        ):
            button = QtWidgets.QPushButton(name)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, key=bound: self._preview(key))
            layout.addWidget(button)
        self._add(tr("Show in 3D"), host, shown, wide=True)
        self.message = QtWidgets.QLabel()
        self.message.setObjectName("FieldHint")
        self.message.setWordWrap(True)
        self.message.hide()
        self.form.add_wide(self.message)

    # -- values --------------------------------------------------------------------
    def show_variable(self, variable: dict[str, Any]) -> None:
        """Show the settings of *variable*."""
        self._loading = True
        try:
            self._variable = dict(variable)
            self.setTitle(tr_name(variable["name"]))
            self.header.setToolTip(KIND_HELP[variable["kind"]])
            self._fill_part_lists()
            for combo, key in ((self.pattern, "mode_index"), (self.direction, "direction"), (self.end, "ffd_region"),
                               (self.axes, "axes")):
                choose(combo, variable[key])
            self.sizes.set_value(variable["allowed_values"])
            self.region.setText(variable["region_filter"])
            self.transition.set_value(variable["blend_radius_mm"])
            self.coupled.setChecked(variable["coupled"])
            self.show_face_count(len(picked_faces(variable)))
            self.show_message("")
            for editor, shown in self._rows:
                visible = shown(variable)
                editor.setVisible(visible)
                if label := self.form.label_for(editor):
                    label.setVisible(visible)
        finally:
            self._loading = False

    def _fill_part_lists(self) -> None:
        study, variable = self.workbench.study, self._variable
        self.part.clear()
        for part in study.parts:
            self.part.addItem(tr_name(part.name), part.name)
        choose(self.part, variable["part"])
        self.parameter.clear()
        if variable["kind"] in DIMENSION_KINDS:
            part = next((part for part in study.parts if part.name == variable["part"]), None)
            names = list(part_dimensions(study, part, variable["kind"])) if part is not None else []
            if variable["parameter"] not in names:
                names.insert(0, variable["parameter"])
            for name in names:
                self.parameter.addItem(tr(dimension_label(part, variable["kind"], name)) if part is not None else name, name)
            choose(self.parameter, variable["parameter"])

    def _set(self, key: str, value: Any) -> None:
        if self._loading or value is None or self._variable.get(key) == value:
            return
        self._variable[key] = value
        if key == "part":
            self._variable["region_faces"] = ""  # the numbers of faces belong to the other part
        self.changed.emit(dict(self._variable))

    def show_message(self, text: str) -> None:
        self.message.setText(tr_message(text))
        self.message.setVisible(bool(text))

    def _preview(self, bound: str) -> None:
        self.show_message("")
        if bound:
            self.workbench.preview_optimization_bound(dict(self._variable), bound, self.show_message)
        else:
            self.workbench.show_all_parts()

    # -- faces ---------------------------------------------------------------------
    def start_picking(self) -> None:
        part = chosen(self.part) or self.workbench.study.parts[0].name
        self.workbench.start_pick(_FacePicker(self, part, picked_faces(self._variable)))

    def set_picking(self, active: bool) -> None:
        """While picking, the bar above the 3D view holds Done and Cancel."""
        self.pick.setVisible(not active)
        self.whole.setVisible(not active and bool(self._variable.get("region_faces")))
        if not active:
            self.show_face_count(len(picked_faces(self._variable)))

    def show_face_count(self, count: int) -> None:
        self.faces_label.setText(entity_count(count, "face") if count else tr("Whole part"))
        self.whole.setVisible(bool(count) and not self.pick.isHidden())

    def set_faces(self, faces: list[int], part: str | None = None) -> None:
        if part:
            self._variable["part"] = part
        self._variable["region_faces"] = ", ".join(map(str, faces))
        self.show_face_count(len(faces))
        self.changed.emit(dict(self._variable))

    def _use_whole_part(self) -> None:
        self.set_faces([])
        self.workbench.show_all_parts()

    def show_faces(self) -> None:
        """Mark the picked faces in the 3D view."""
        if faces := picked_faces(self._variable):
            self.workbench.show_selection(
                _FacePicker(self, self._variable["part"], faces).selection, include_solver=True)
