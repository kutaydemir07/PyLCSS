# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Sidebar editor for Shape Optimization and Size Optimization design variables."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.selection import SelectionSettings
from pylcss.cae.studies.shape_morphing import (
    AXES_OPTIONS,
    DIRECTION_OPTIONS,
    FFD_REGION_OPTIONS,
)
from pylcss.cae.studies.shape_optimization import (
    VARIABLE_KIND_LABELS,
    auto_design_variables,
    normalize_design_variable,
    variable_unit,
)


_KIND_HELP = {
    "cad_param": "Varies a CAD dimension (Box, Cylinder, CadQuery or FreeCAD) and rebuilds the solid.",
    "region_scale": "Scales the part or chosen region around its center (1.0 = unchanged, 1.2 = +20%).",
    "face_offset": "Thickens (+mm) or thins (-mm) the chosen faces with a smooth transition.",
    "free_shape": "Mode 0 automatically grows high-stress areas outward (+mm) and slims low-stress areas (-mm).",
    "ffd_axis": "Smoothly bulges (+mm) or tapers (-mm) one side or end of the part.",
}


class _RegionPickBridge:
    """Lightweight adapter connecting DesignVariablesEditor to ``workbench.start_pick``."""

    def __init__(self, editor: "DesignVariablesEditor", part_name: str) -> None:
        self._editor = editor
        self.selection = SelectionSettings("Region")
        self.selection.set_property("part", part_name)
        self.selection.set_property("selector_type", "Picked")
        self.selection.set_property("entity_type", "Face")

    def isHidden(self) -> bool:
        return self._editor.isHidden()

    def is_pick_mode(self) -> bool:
        return True

    def set_picked(self, indices: list[int]) -> None:
        self.selection.set_picked_entities(indices)
        self._editor._apply_picked_region_faces(indices)

    def set_picking(self, active: bool) -> None:
        self._editor._set_region_picking_state(active)

    def show_live_count(self, count: int) -> None:
        self._editor._set_region_pick_count(count)


class DesignVariablesEditor(QtWidgets.QGroupBox):
    """Compact sidebar list + selected-variable editor for Shape and Size Optimization."""

    changed = QtCore.Signal()

    def __init__(self, study, parent: QtWidgets.QWidget | None = None, *, workbench=None) -> None:
        super().__init__("Design Variables", parent)
        self.study = study
        self.workbench = workbench
        self._syncing = False
        self._pick_bridge: _RegionPickBridge | None = None
        self._variables: list[dict[str, Any]] = list(study.solver.design_variables())

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        is_shape = getattr(study, "kind", "") == "shape_opt"
        hint = QtWidgets.QLabel(
            "Choose which contours can reshape, or click Suggest to create starter variables."
            if is_shape
            else "Choose which dimensions or thicknesses can resize, or click Suggest to detect them from your parts."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa4b2; font-size: 11px;")
        root.addWidget(hint)

        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)

        self.add_btn = QtWidgets.QToolButton()
        self.add_btn.setText("Add Variable")
        self.add_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.add_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self._build_add_menu()

        self.auto_btn = QtWidgets.QPushButton("Suggest")
        self.auto_btn.setToolTip(
            "Automatically create recommended variables for the parts in this study."
        )
        self.auto_btn.clicked.connect(self._auto_detect)

        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.clicked.connect(self._remove_selected)

        bar.addWidget(self.add_btn)
        bar.addWidget(self.auto_btn)
        bar.addWidget(self.remove_btn)
        bar.addStretch(1)
        root.addLayout(bar)

        self.feedback_label = QtWidgets.QLabel("")
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setStyleSheet("color: #72d38a; font-size: 11px;")
        self.feedback_label.setVisible(False)
        root.addWidget(self.feedback_label)

        self.list_widget = QtWidgets.QListWidget()
        self.list_widget.setMinimumHeight(62)
        self.list_widget.setMaximumHeight(96)
        self.list_widget.currentRowChanged.connect(self._load_selected_row)
        self.list_widget.itemChanged.connect(self._item_checked)
        root.addWidget(self.list_widget)

        self.detail_box = QtWidgets.QGroupBox("Selected Variable")
        form = QtWidgets.QFormLayout(self.detail_box)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(5)

        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.editingFinished.connect(self._commit_detail)
        form.addRow("Name", self.name_edit)

        self.kind_combo = QtWidgets.QComboBox()
        ordered_kinds = (
            ("free_shape", "ffd_axis", "face_offset", "region_scale", "cad_param")
            if is_shape
            else ("cad_param", "region_scale", "face_offset", "ffd_axis", "free_shape")
        )
        for k in ordered_kinds:
            self.kind_combo.addItem(VARIABLE_KIND_LABELS[k], k)
        self.kind_combo.currentIndexChanged.connect(self._kind_changed)
        form.addRow("Type", self.kind_combo)

        self.kind_help = QtWidgets.QLabel("")
        self.kind_help.setWordWrap(True)
        self.kind_help.setStyleSheet("color: #9aa4b2; font-size: 11px;")
        form.addRow("", self.kind_help)

        self.part_combo = QtWidgets.QComboBox()
        self._refresh_part_choices()
        self.part_combo.currentTextChanged.connect(self._part_changed)
        form.addRow("Part", self.part_combo)

        self.param_combo = QtWidgets.QComboBox()
        self.param_combo.setEditable(True)
        self.param_combo.currentTextChanged.connect(self._commit_detail)
        form.addRow("Parameter", self.param_combo)

        self.axes_combo = QtWidgets.QComboBox()
        self.axes_combo.addItems(list(AXES_OPTIONS))
        self.axes_combo.currentTextChanged.connect(self._commit_detail)
        form.addRow("Axes", self.axes_combo)

        self.dir_combo = QtWidgets.QComboBox()
        self.dir_combo.addItems(list(DIRECTION_OPTIONS))
        self.dir_combo.currentTextChanged.connect(self._commit_detail)
        form.addRow("Direction", self.dir_combo)

        self.ffd_combo = QtWidgets.QComboBox()
        self.ffd_combo.addItems(list(FFD_REGION_OPTIONS))
        self.ffd_combo.currentTextChanged.connect(self._commit_detail)
        form.addRow("Side / End", self.ffd_combo)

        self.mode_spin = QtWidgets.QSpinBox()
        self.mode_spin.setRange(0, 12)
        self.mode_spin.setSpecialValueText("0 (Stress-guided)")
        self.mode_spin.setKeyboardTracking(False)
        self.mode_spin.valueChanged.connect(self._commit_detail)
        form.addRow("Mode", self.mode_spin)

        # Region controls: Whole Part, Pick Faces in 3D, or optional coordinate expression
        self.region_widget = QtWidgets.QWidget()
        reg_layout = QtWidgets.QVBoxLayout(self.region_widget)
        reg_layout.setContentsMargins(0, 0, 0, 0)
        reg_layout.setSpacing(4)
        reg_btns = QtWidgets.QHBoxLayout()
        reg_btns.setContentsMargins(0, 0, 0, 0)
        reg_btns.setSpacing(4)
        self.pick_region_btn = QtWidgets.QPushButton("Pick Faces in 3D")
        self.pick_region_btn.setToolTip("Click faces on the 3D model to limit this variable to that region.")
        self.pick_region_btn.clicked.connect(self._toggle_region_pick)
        self.clear_region_btn = QtWidgets.QPushButton("Whole Part")
        self.clear_region_btn.setToolTip("Apply to the entire part (clears the region filter).")
        self.clear_region_btn.clicked.connect(self._clear_region_filter)
        reg_btns.addWidget(self.pick_region_btn)
        reg_btns.addWidget(self.clear_region_btn)
        reg_layout.addLayout(reg_btns)
        self.filter_edit = QtWidgets.QLineEdit()
        self.filter_edit.setPlaceholderText("Whole part (or pick faces / enter e.g. z > -65)")
        self.filter_edit.editingFinished.connect(self._commit_detail)
        reg_layout.addWidget(self.filter_edit)
        form.addRow("Region", self.region_widget)

        self.blend_spin = QtWidgets.QDoubleSpinBox()
        self.blend_spin.setLocale(QtCore.QLocale.c())
        self.blend_spin.setRange(0.0, 10000.0)
        self.blend_spin.setDecimals(1)
        self.blend_spin.setSpecialValueText("Auto")
        self.blend_spin.setKeyboardTracking(False)
        self.blend_spin.setToolTip("Smooth transition distance around the moved region.")
        self.blend_spin.valueChanged.connect(self._commit_detail)
        form.addRow("Transition (mm)", self.blend_spin)

        self.coupled_check = QtWidgets.QCheckBox("Keep touching parts matched")
        self.coupled_check.setToolTip(
            "Resize mating faces on neighbouring parts together so bonded/contact interfaces stay flush."
        )
        self.coupled_check.toggled.connect(self._commit_detail)
        form.addRow("Interface", self.coupled_check)

        # Clean stacked bounds (clear labels + units instead of cramped inline boxes)
        self.min_spin = QtWidgets.QDoubleSpinBox()
        self.min_spin.setLocale(QtCore.QLocale.c())
        self.min_spin.setRange(-1e6, 1e6)
        self.min_spin.setDecimals(3)
        self.min_spin.setKeyboardTracking(False)
        self.min_spin.valueChanged.connect(self._commit_detail)
        form.addRow("Lower bound", self.min_spin)

        self.max_spin = QtWidgets.QDoubleSpinBox()
        self.max_spin.setLocale(QtCore.QLocale.c())
        self.max_spin.setRange(-1e6, 1e6)
        self.max_spin.setDecimals(3)
        self.max_spin.setKeyboardTracking(False)
        self.max_spin.valueChanged.connect(self._commit_detail)
        form.addRow("Upper bound", self.max_spin)

        self.init_spin = QtWidgets.QDoubleSpinBox()
        self.init_spin.setLocale(QtCore.QLocale.c())
        self.init_spin.setRange(-1e6, 1e6)
        self.init_spin.setDecimals(3)
        self.init_spin.setKeyboardTracking(False)
        self.init_spin.valueChanged.connect(self._commit_detail)
        form.addRow("Starting value", self.init_spin)
        self.sizes_edit = QtWidgets.QLineEdit()
        self.sizes_edit.setPlaceholderText("Continuous")
        self.sizes_edit.setToolTip("Optional allowed values in this variable's units, e.g. 8, 10, 12.")
        self.sizes_edit.editingFinished.connect(self._commit_detail)
        form.addRow("Allowed values", self.sizes_edit)
        if self.workbench is not None:
            preview = QtWidgets.QHBoxLayout()
            for bound, label in (("min", "Preview Lower"), ("max", "Preview Upper")):
                button = QtWidgets.QPushButton(label)
                button.setToolTip("Show this variable at its bound with the other variables at baseline.")
                button.clicked.connect(lambda _checked=False, key=bound: self._preview_bound(key))
                preview.addWidget(button)
            form.addRow(preview)

        self._form = form
        root.addWidget(self.detail_box)
        self._rebuild_list(select_row=0 if self._variables else -1)

    def _build_add_menu(self) -> None:
        menu = QtWidgets.QMenu(self.add_btn)
        is_shape = getattr(self.study, "kind", "") == "shape_opt"
        if is_shape:
            entries = [
                ("Stress-guided Mesh Morph", "free_shape_stress"),
                ("Local Boss / Face Offset (±mm)", "face_offset"),
                ("Contour Bulge / Taper (FFD)", "ffd_axis"),
                ("Smooth Surface Mode", "free_shape_smooth"),
            ]
        else:
            entries = [
                ("CAD Dimension (Box / Cylinder / Script)", "cad_param"),
                ("Wall / Plate Thickness (±mm)", "face_offset"),
                ("Cross-Section Scale (Shaft / Width)", "region_scale"),
            ]
        for label, preset in entries:
            menu.addAction(label, lambda p=preset: self._add_preset_variable(p))
        self.add_btn.setMenu(menu)

    def _show_feedback(self, message: str) -> None:
        self.feedback_label.setText(message)
        self.feedback_label.setVisible(bool(message))

    def _preview_bound(self, bound: str) -> None:
        self._commit_detail()
        row = self.list_widget.currentRow()
        if not 0 <= row < len(self._variables):
            return
        self.workbench.preview_optimization_bound(dict(self._variables[row]), bound, self._show_feedback)

    def _refresh_part_choices(self) -> None:
        blocker = QtCore.QSignalBlocker(self.part_combo)
        self.part_combo.clear()
        for part in self.study.parts:
            self.part_combo.addItem(part.name)
        del blocker

    def _refresh_param_choices(self, part_name: str, current_param: str = "") -> None:
        blocker = QtCore.QSignalBlocker(self.param_combo)
        self.param_combo.clear()
        part = next((p for p in self.study.parts if p.name == part_name), None)
        names: list[str] = []
        if part is not None:
            src = part.geometry.source
            if src in {"CadQuery Script", "FreeCAD Part"}:
                names = list(part.geometry.parameter_names())
            elif src == "Box":
                names = ["length_x", "width_y", "height_z"]
            elif src == "Cylinder":
                names = ["diameter", "length"]
        if current_param and current_param not in names:
            names.insert(0, current_param)
        self.param_combo.addItems(names)
        if current_param:
            self.param_combo.setCurrentText(current_param)
        del blocker

    def _format_item(self, var: dict[str, Any]) -> str:
        unit = variable_unit(var)
        u_sfx = f" {unit}" if unit else ""
        return f"{var['name']}  [{var['min']:g} .. {var['max']:g}{u_sfx}]"

    def _rebuild_list(self, select_row: int = -1) -> None:
        self._syncing = True
        try:
            self.list_widget.clear()
            for var in self._variables:
                item = QtWidgets.QListWidgetItem(self._format_item(var))
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Checked if var.get("enabled", True) else QtCore.Qt.Unchecked)
                self.list_widget.addItem(item)
            has_items = bool(self._variables)
            self.remove_btn.setEnabled(has_items)
            self.detail_box.setVisible(has_items)
            if has_items:
                row = min(max(select_row, 0), len(self._variables) - 1)
                self.list_widget.setCurrentRow(row)
        finally:
            self._syncing = False
        if self._variables:
            self._load_selected_row(self.list_widget.currentRow())

    def _save_to_study(self) -> None:
        self.study.solver.set_property("design_variables", [dict(v) for v in self._variables])
        self.changed.emit()

    def _set_row_visible(self, widget: QtWidgets.QWidget, visible: bool) -> None:
        label = self._form.labelForField(widget)
        widget.setVisible(visible)
        if label is not None:
            label.setVisible(visible)

    def _update_bound_labels(self, kind: str) -> None:
        unit = " (×)" if kind == "region_scale" else (" (mm)" if kind != "cad_param" else "")
        min_lbl = self._form.labelForField(self.min_spin)
        max_lbl = self._form.labelForField(self.max_spin)
        if min_lbl is not None:
            min_lbl.setText(f"Lower bound{unit}")
        if max_lbl is not None:
            max_lbl.setText(f"Upper bound{unit}")
        if kind == "face_offset":
            self.dir_combo.setToolTip("Symmetric direction moves both faces by the specified offset per side.")

    def _update_field_visibility(self, kind: str) -> None:
        self.kind_help.setText(_KIND_HELP.get(kind, ""))
        self._set_row_visible(self.param_combo, kind == "cad_param")
        self._set_row_visible(self.axes_combo, kind in {"region_scale", "ffd_axis"})
        self._set_row_visible(self.dir_combo, kind == "face_offset")
        self._set_row_visible(self.ffd_combo, kind == "ffd_axis")
        self._set_row_visible(self.mode_spin, kind == "free_shape")
        self._set_row_visible(self.region_widget, kind in {"region_scale", "face_offset"})
        self.pick_region_btn.setVisible(self.workbench is not None)
        self._set_row_visible(self.blend_spin, kind != "cad_param")
        self._set_row_visible(self.coupled_check, kind != "cad_param" and len(self.study.parts) > 1)
        self._set_row_visible(self.init_spin, kind == "cad_param")
        self._update_bound_labels(kind)

    def _load_selected_row(self, row: int) -> None:
        if self._syncing or row < 0 or row >= len(self._variables):
            return
        self._syncing = True
        try:
            var = self._variables[row]
            self.name_edit.setText(str(var.get("name") or ""))
            kind = str(var.get("kind") or "region_scale")
            k_idx = self.kind_combo.findData(kind)
            if k_idx >= 0:
                self.kind_combo.setCurrentIndex(k_idx)
            part_name = str(var.get("part") or (self.study.parts[0].name if self.study.parts else ""))
            if part_name and self.part_combo.findText(part_name) >= 0:
                self.part_combo.setCurrentText(part_name)
            self._refresh_param_choices(part_name, str(var.get("parameter") or ""))
            self.axes_combo.setCurrentText(str(var.get("axes") or "YZ"))
            self.dir_combo.setCurrentText(str(var.get("direction") or "±X (Symmetric)"))
            self.ffd_combo.setCurrentText(str(var.get("ffd_region") or "Top (+Z)"))
            self.mode_spin.setValue(int(var.get("mode_index", 0) or 0))
            self.filter_edit.setText(str(var.get("region_filter") or ""))
            self.blend_spin.setValue(float(var.get("blend_radius_mm", 0.0) or 0.0))
            self.coupled_check.setChecked(bool(var.get("coupled", False)))
            self.min_spin.setValue(float(var.get("min", 0.0)))
            self.init_spin.setValue(float(var.get("initial", 0.0)))
            self.max_spin.setValue(float(var.get("max", 1.0)))
            self.sizes_edit.setText(str(var.get("allowed_values") or ""))
            self._update_field_visibility(kind)
        finally:
            self._syncing = False

    def _kind_changed(self, _index: int) -> None:
        if self._syncing:
            return
        kind = str(self.kind_combo.currentData() or "region_scale")
        self._update_field_visibility(kind)
        self._syncing = True
        try:
            if kind == "region_scale":
                self.min_spin.setValue(0.85)
                self.init_spin.setValue(1.0)
                self.max_spin.setValue(1.45)
                self.coupled_check.setChecked(len(self.study.parts) > 1)
            elif kind in {"face_offset", "free_shape", "ffd_axis"}:
                self.min_spin.setValue(-4.0)
                self.init_spin.setValue(0.0)
                self.max_spin.setValue(12.0)
            elif kind == "cad_param":
                self._refresh_param_choices(self.part_combo.currentText())
        finally:
            self._syncing = False
        self._commit_detail()

    def _part_changed(self, part_name: str) -> None:
        if self._syncing:
            return
        self._refresh_param_choices(part_name)
        self._commit_detail()

    def _item_checked(self, item: QtWidgets.QListWidgetItem) -> None:
        if self._syncing:
            return
        row = self.list_widget.row(item)
        if 0 <= row < len(self._variables):
            self._variables[row]["enabled"] = item.checkState() == QtCore.Qt.Checked
            self._save_to_study()

    def _commit_detail(self, *_args) -> None:
        if self._syncing:
            return
        row = self.list_widget.currentRow()
        if row < 0 or row >= len(self._variables):
            return
        kind = str(self.kind_combo.currentData() or "region_scale")
        initial_val = (
            self.init_spin.value()
            if kind == "cad_param"
            else (1.0 if kind == "region_scale" else 0.0)
        )
        updated = normalize_design_variable({
            "name": self.name_edit.text().strip(),
            "enabled": self._variables[row].get("enabled", True),
            "kind": kind,
            "part": self.part_combo.currentText().strip(),
            "parameter": self.param_combo.currentText().strip(),
            "axes": self.axes_combo.currentText().strip(),
            "direction": self.dir_combo.currentText().strip(),
            "ffd_region": self.ffd_combo.currentText().strip(),
            "mode_index": self.mode_spin.value(),
            "region_filter": self.filter_edit.text().strip(),
            "blend_radius_mm": self.blend_spin.value(),
            "coupled": self.coupled_check.isChecked(),
            "min": self.min_spin.value(),
            "initial": initial_val,
            "max": self.max_spin.value(),
            "allowed_values": self.sizes_edit.text(),
        })
        self._variables[row] = updated
        self._syncing = True
        try:
            item = self.list_widget.item(row)
            if item is not None:
                item.setText(self._format_item(updated))
        finally:
            self._syncing = False
        self._save_to_study()

    def _toggle_region_pick(self) -> None:
        if self.workbench is None:
            return
        if self._pick_bridge is not None:
            self.workbench.finish_pick()
            return
        part_name = self.part_combo.currentText().strip() or (
            self.study.parts[0].name if self.study.parts else ""
        )
        if not part_name:
            return
        self._pick_bridge = _RegionPickBridge(self, part_name)
        self.workbench.start_pick(self._pick_bridge)

    def _set_region_picking_state(self, active: bool) -> None:
        if active:
            self.pick_region_btn.setText("Done Picking")
        else:
            self.pick_region_btn.setText("Pick Faces in 3D")
            self._pick_bridge = None

    def _set_region_pick_count(self, count: int) -> None:
        if count > 0:
            self.pick_region_btn.setText(f"Done ({count} face{'s' if count != 1 else ''})")

    def _apply_picked_region_faces(self, indices: list[int]) -> None:
        if not indices or self.workbench is None:
            return
        part_name = self.part_combo.currentText().strip()
        try:
            part = self.study.part(part_name or None)
        except Exception:
            return
        shape = self.workbench._cached_shape(part)
        if shape is None:
            return
        try:
            faces = list(shape.faces().vals())
            picked = [faces[i] for i in indices if 0 <= i < len(faces)]
            if not picked:
                return
            full_bb = shape.val().BoundingBox() if hasattr(shape, "val") else shape.BoundingBox()
            full_spans = (
                max(full_bb.xmax - full_bb.xmin, 1e-3),
                max(full_bb.ymax - full_bb.ymin, 1e-3),
                max(full_bb.zmax - full_bb.zmin, 1e-3),
            )
            bbs = [f.BoundingBox() for f in picked]
            lo = (min(b.xmin for b in bbs), min(b.ymin for b in bbs), min(b.zmin for b in bbs))
            hi = (max(b.xmax for b in bbs), max(b.ymax for b in bbs), max(b.zmax for b in bbs))
            # Keep axes where the picked faces are genuinely localized (< 78% of full span).
            clauses: list[str] = []
            for ax_name, a_lo, a_hi, full_span in zip(("x", "y", "z"), lo, hi, full_spans):
                if (a_hi - a_lo) < 0.78 * full_span:
                    pad = max(2.0, 0.05 * full_span)
                    clauses.append(f"({ax_name} >= {a_lo - pad:.1f}) & ({ax_name} <= {a_hi + pad:.1f})")
            expr = " & ".join(clauses)
            self.filter_edit.setText(expr)
            self._commit_detail()
            if expr:
                self._show_feedback(f"Region set from {len(picked)} picked face(s).")
            else:
                self._show_feedback("Picked faces cover the full part; applying to Whole Part.")
        except Exception:
            pass

    def _clear_region_filter(self) -> None:
        self.filter_edit.setText("")
        self._commit_detail()
        self._show_feedback("Region reset to Whole Part.")

    def _auto_detect(self) -> None:
        detected = auto_design_variables(self.study)
        if not detected:
            self._show_feedback("Add a part first, then click Suggest.")
            return
        self._variables = detected
        self._rebuild_list(select_row=0)
        self._save_to_study()
        self._show_feedback(
            f"Suggested {len(detected)} variable(s) for your part(s). Select any row to adjust bounds or pick a 3D region."
        )

    def _add_preset_variable(self, preset: str) -> None:
        part = self.study.parts[0] if self.study.parts else None
        part_name = part.name if part is not None else ""
        idx = len(self._variables) + 1
        multi = len(self.study.parts) > 1

        if preset == "cad_param":
            param_name = ""
            init_val = 10.0
            if part is not None:
                src = part.geometry.source
                if src in {"CadQuery Script", "FreeCAD Part"}:
                    params = part.geometry.parameters()
                    if params:
                        param_name, raw_v = next(iter(sorted(params.items())))
                        init_val = float(raw_v)
                elif src == "Box":
                    param_name = "height_z"
                    init_val = float(part.geometry.get_property("height_z") or 20.0)
                elif src == "Cylinder":
                    param_name = "diameter"
                    init_val = float(part.geometry.get_property("diameter") or 20.0)
            lo = round(0.6 * init_val, 3) if init_val > 0 else -10.0
            hi = round(1.5 * init_val, 3) if init_val > 0 else 10.0
            spec = {
                "name": f"{part_name}: {param_name}" if param_name else f"CAD Dimension {idx}",
                "enabled": True,
                "kind": "cad_param",
                "part": part_name,
                "parameter": param_name,
                "min": lo,
                "initial": init_val,
                "max": hi,
            }
        elif preset == "region_scale":
            spec = {
                "name": f"{part_name} Cross-Section {idx}" if part_name else f"Cross-Section {idx}",
                "enabled": True,
                "kind": "region_scale",
                "part": part_name,
                "axes": "YZ",
                "min": 0.85,
                "initial": 1.0,
                "max": 1.45,
                "coupled": multi,
            }
        elif preset == "ffd_axis":
            spec = {
                "name": f"{part_name} Contour Taper {idx}" if part_name else f"Contour Taper {idx}",
                "enabled": True,
                "kind": "ffd_axis",
                "part": part_name,
                "axes": "X",
                "ffd_region": "Top (+Z)",
                "min": -3.0,
                "initial": 0.0,
                "max": 8.0,
            }
        elif preset == "free_shape_stress":
            spec = {
                "name": f"{part_name} Stress-guided Mesh Morph" if part_name else "Stress-guided Mesh Morph",
                "enabled": True,
                "kind": "free_shape",
                "part": part_name,
                "mode_index": 0,
                "min": -2.0,
                "initial": 0.0,
                "max": 10.0,
                "coupled": multi,
            }
        elif preset == "free_shape_smooth":
            existing_modes = [int(v.get("mode_index", 0)) for v in self._variables if v.get("kind") == "free_shape"]
            next_mode = max([0, *existing_modes]) + 1
            spec = {
                "name": f"{part_name} Smooth Mode {next_mode}" if part_name else f"Smooth Mode {next_mode}",
                "enabled": True,
                "kind": "free_shape",
                "part": part_name,
                "mode_index": next_mode,
                "min": -5.0,
                "initial": 0.0,
                "max": 5.0,
            }
        else:  # face_offset
            spec = {
                "name": f"{part_name} Thickness {idx}" if part_name else f"Thickness {idx}",
                "enabled": True,
                "kind": "face_offset",
                "part": part_name,
                "direction": "±X (Symmetric)",
                "min": -4.0,
                "initial": 0.0,
                "max": 12.0,
            }

        self._variables.append(normalize_design_variable(spec))
        self._rebuild_list(select_row=len(self._variables) - 1)
        self._save_to_study()
        self._show_feedback(f"Added '{self._variables[-1]['name']}'. Edit its bounds or pick a 3D region below.")

    def _remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._variables):
            removed = self._variables.pop(row)
            self._rebuild_list(select_row=min(row, len(self._variables) - 1))
            self._save_to_study()
            self._show_feedback(f"Removed '{removed['name']}'.")
