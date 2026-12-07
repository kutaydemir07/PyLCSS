# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""TopologyInspectorMixin behavior for the CAD property inspector."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets
from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats

from pylcss.cae.design_studio.topology_optimization.manufacturing.lattice_families import (
    PUBLIC_LATTICE_FAMILY_NAMES,
    family_for,
)
from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import (
    AUTOMATIC_FINENESS_FRACTIONS,
)
from pylcss.cae.design_studio.topology_optimization.configuration.presets import (
    INDUSTRIAL_DESIGN_GOALS,
    industrial_topopt_defaults,
)
from pylcss.cae.design_studio.topology_optimization.configuration.voxel_meshing import (
    DEFAULT_VOXEL_MESH_QUALITY,
    DEFAULT_MAX_VOXEL_ELEMENTS,
    VOXEL_MESH_ELEMENT_BUDGETS,
)

from .execution_workers import (
    TopOptCadPreviewWorker,
    TopOptLatticeWorker,
    TopOptMeshExportWorker,
    TopOptStepExportWorker,
)
from .inspector_controls import InspectorSection, TrimmedDoubleSpinBox
from .inspector_non_design import NonDesignInspectorMixin
from .inspector_topopt_fea import TopOptFeaInspectorMixin
from .result_fields import available_result_fields

__all__ = ["TopologyInspectorMixin"]


def _topopt_cad_export_error(report):
    """Reuse the solid export gate without inspecting or rebuilding geometry."""
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import require_step_export_ready

    try:
        require_step_export_ready(report)
    except RuntimeError as error:
        return str(error)
    return None


class TopologyInspectorMixin(TopOptFeaInspectorMixin, NonDesignInspectorMixin):
    def _build_topopt_definition_ui(self, node):
        """Engineer-facing inspector for TopOpt study-definition nodes.

        These nodes are intentionally small. Numerical penalty parameters stay
        program-controlled; the panel exposes physical intent, units, and
        connection status instead of raw backing-property names.
        """

        def _connected(port_name):
            try:
                port = node.get_input(port_name)
                return len(port.connected_ports()) if port is not None else 0
            except Exception:
                return 0

        def _connected_entity_types(port_name):
            kinds = []
            try:
                port = node.get_input(port_name)
                connected = list(port.connected_ports()) if port is not None else []
            except Exception:
                connected = []
            for connected_port in connected:
                try:
                    upstream = connected_port.node()
                    kind = str(
                        upstream.get_property("entity_type") or ""
                    ).title()
                except Exception:
                    continue
                if kind in {"Face", "Edge", "Vertex"} and kind not in kinds:
                    kinds.append(kind)
            return kinds

        def _combo(prop, items):
            widget = QtWidgets.QComboBox()
            widget.addItems(items)
            current = str(node.get_property(prop) or items[0])
            index = widget.findText(current)
            widget.setCurrentIndex(index if index >= 0 else 0)
            widget.currentTextChanged.connect(
                lambda value, name=prop: self.update_property(name, value)
            )
            return widget

        def _number(prop, default, *, minimum=-1.0e12, maximum=1.0e12):
            widget = QtWidgets.QDoubleSpinBox()
            widget.setDecimals(4)
            widget.setRange(float(minimum), float(maximum))
            widget.setValue(float(node.get_property(prop) or default))
            widget.valueChanged.connect(
                lambda value, name=prop: self.update_property(name, value)
            )
            return widget

        def _text(prop, default):
            widget = QtWidgets.QLineEdit(str(node.get_property(prop) or default))
            widget.editingFinished.connect(
                lambda name=prop, field=widget: self.update_property(
                    name, field.text()
                )
            )
            return widget

        def _check(prop, label):
            widget = QtWidgets.QCheckBox(label)
            widget.setChecked(bool(node.get_property(prop)))
            widget.toggled.connect(
                lambda value, name=prop: self.update_property(name, bool(value))
            )
            return widget

        node_class = node.__class__.__name__
        definition = QtWidgets.QGroupBox("Setup")
        layout = QtWidgets.QFormLayout(definition)

        input_specs = {
            "TopologySupportNode": [("Selected interface", "target_region")],
            "TopologyLoadNode": [("Selected load region", "target_region")],
        }.get(node_class, [])
        for label, port_name in input_specs:
            count = _connected(port_name)
            entity_types = _connected_entity_types(port_name)
            kind_text = (
                " · " + "/".join(kind.lower() for kind in entity_types)
                if entity_types
                else ""
            )
            status = QtWidgets.QLabel(
                f"{count} connected{kind_text}" if count else "Not connected"
            )
            singular_topology_interface = (
                node_class in {"TopologySupportNode", "TopologyLoadNode"}
                and any(kind != "Face" for kind in entity_types)
            )
            status.setStyleSheet(
                "color:#ffb35c;"
                if not count or singular_topology_interface
                else "color:#72d38a;"
            )
            if singular_topology_interface:
                status.setToolTip(
                    "Edges and vertices apply line or point conditions without "
                    "a solid pad. Local stresses near these conditions depend "
                    "on mesh resolution. Select a face when the physical "
                    "load/support acts over an area."
                )
            layout.addRow(label, status)

        if node_class == "TopologySupportNode":
            layout.addRow(
                "Constraint",
                _combo(
                    "support_type",
                    [
                        "Fixed",
                        "Block X Translation",
                        "Block Y Translation",
                        "Block Z Translation",
                        "Block XY Translation",
                        "Block YZ Translation",
                        "Block XZ Translation",
                    ],
                ),
            )
            note = (
                "Fixed locks X, Y, and Z. Use the physical attachment face. "
                "Edge/point supports are mesh-regularized and are intended only "
                "for academic benchmarks."
            )
        elif node_class == "TopologyLoadNode":
            for prop, label in (
                ("force_x", "Fx [N]"),
                ("force_y", "Fy [N]"),
                ("force_z", "Fz [N]"),
            ):
                layout.addRow(label, _number(prop, 0.0))
            note = (
                "Total force is distributed across the selected face. Use the "
                "real load-introduction face; an edge or point is singular and "
                "can seed non-physical branching."
            )
        else:
            note = ""

        if note:
            definition.setToolTip(note)
        self.props_layout.addWidget(definition)

    def _build_topopt_voxel_ui(self, node):
        """Compact inspector for the structured voxel topology optimizer."""

        def _get_int(prop, default):
            try:
                return int(node.get_property(prop))
            except Exception:
                return default

        def _get_float(prop, default):
            try:
                return float(node.get_property(prop))
            except Exception:
                return default

        def _get_bool(prop, default=False):
            value = node.get_property(prop)
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value) if value is not None else bool(default)

        def _combo(prop, items, default=None):
            widget = QtWidgets.QComboBox()
            widget.setMinimumWidth(0)
            widget.setMinimumContentsLength(1)
            widget.setSizeAdjustPolicy(
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
            )
            widget.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding,
                QtWidgets.QSizePolicy.Fixed,
            )
            item_texts = [str(item) for item in items]
            widget.addItems(item_texts)
            current = str(node.get_property(prop) or default or item_texts[0])
            idx = widget.findText(current)
            widget.setCurrentIndex(idx if idx >= 0 else 0)
            widget.currentTextChanged.connect(
                lambda v, p=prop: self.update_property(p, v)
            )
            tooltip = self._PROPERTY_TOOLTIPS.get(prop)
            if tooltip:
                widget.setToolTip(str(tooltip))
            return widget

        def _mapped_combo(prop, labels, default):
            widget = QtWidgets.QComboBox()
            widget.setMinimumWidth(0)
            widget.setMinimumContentsLength(1)
            widget.setSizeAdjustPolicy(
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
            )
            widget.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding,
                QtWidgets.QSizePolicy.Fixed,
            )
            reverse = {display: value for value, display in labels.items()}
            widget.addItems(list(reverse))
            current = str(node.get_property(prop) or default)
            widget.setCurrentText(labels.get(current, current))
            widget.currentTextChanged.connect(
                lambda display, p=prop: self.update_property(
                    p,
                    reverse.get(display, display),
                )
            )
            tooltip = self._PROPERTY_TOOLTIPS.get(prop)
            if tooltip:
                widget.setToolTip(str(tooltip))
            return widget

        def _check(prop, label=""):
            widget = QtWidgets.QCheckBox(label)
            widget.setMinimumWidth(0)
            widget.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding if label else QtWidgets.QSizePolicy.Fixed,
                QtWidgets.QSizePolicy.Fixed,
            )
            widget.setChecked(_get_bool(prop))
            widget.stateChanged.connect(
                lambda state, p=prop: self.update_property(p, bool(state))
            )
            tooltip = self._PROPERTY_TOOLTIPS.get(prop)
            if tooltip:
                widget.setToolTip(str(tooltip))
            return widget

        def _double(prop, default, lo, hi, decimals=3, step=0.1, suffix=""):
            widget = TrimmedDoubleSpinBox()
            # A spin box formats through the system locale, so on a comma-
            # decimal machine "5.000" is drawn as "5,000" and reads as five
            # thousand. Millimetres and metres are three orders apart, which is
            # not a misreading anyone recovers from. Force the dot and state
            # the unit in the box itself.
            widget.setLocale(QtCore.QLocale(QtCore.QLocale.C))
            widget.setKeyboardTracking(False)
            widget.setRange(float(lo), float(hi))
            widget.setDecimals(int(decimals))
            widget.setSingleStep(float(step))
            if suffix:
                widget.setSuffix(suffix)
            widget.setValue(_get_float(prop, default))
            widget.valueChanged.connect(lambda v, p=prop: self.update_property(p, v))
            tooltip = self._PROPERTY_TOOLTIPS.get(prop)
            if tooltip:
                widget.setToolTip(str(tooltip))
            return widget

        def _int(prop, default, lo, hi):
            widget = QtWidgets.QSpinBox()
            widget.setLocale(QtCore.QLocale(QtCore.QLocale.C))
            widget.setKeyboardTracking(False)
            widget.setGroupSeparatorShown(True)
            widget.setRange(int(lo), int(hi))
            widget.setValue(_get_int(prop, default))
            widget.valueChanged.connect(lambda v, p=prop: self.update_property(p, v))
            tooltip = self._PROPERTY_TOOLTIPS.get(prop)
            if tooltip:
                widget.setToolTip(str(tooltip))
            return widget

        def _refresh_topopt_later():
            QtCore.QTimer.singleShot(
                0,
                lambda n=node: self.display_node(n) if self.current_node is n else None,
            )

        guided_preserved_properties = {"load_aggregation"}

        def _apply_guided_settings(settings):
            import json

            overrides = set(json.loads(node.get_property("advanced_overrides") or "[]"))
            self._applying_topopt_defaults = True
            try:
                for key, setting in settings.items():
                    if key not in guided_preserved_properties | overrides and node.has_property(key):
                        self.update_property(key, setting)
            finally:
                self._applying_topopt_defaults = False

        def _intent_combo(prop, items, default=None, display_labels=None):
            labels = display_labels or {}
            reverse_labels = {label: value for value, label in labels.items()}
            if labels:
                widget = QtWidgets.QComboBox()
                widget.setMinimumWidth(0)
                widget.setMinimumContentsLength(1)
                widget.setSizeAdjustPolicy(
                    QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
                )
                widget.setSizePolicy(
                    QtWidgets.QSizePolicy.Expanding,
                    QtWidgets.QSizePolicy.Fixed,
                )
                widget.addItems([labels.get(str(item), str(item)) for item in items])
                current = str(node.get_property(prop) or default or items[0])
                widget.setCurrentText(labels.get(current, current))
                tooltip = self._PROPERTY_TOOLTIPS.get(prop)
                if tooltip:
                    widget.setToolTip(str(tooltip))
            else:
                widget = _combo(prop, items, default)

            def _changed(value, p=prop):
                internal_value = reverse_labels.get(value, value)
                self.update_property(p, internal_value)
                goal = (
                    internal_value
                    if p == "design_goal"
                    else node.get_property("design_goal")
                )
                settings = industrial_topopt_defaults(goal)
                _apply_guided_settings(settings)
                _refresh_topopt_later()

            if not labels:
                try:
                    widget.currentTextChanged.disconnect()
                except Exception:
                    logging.getLogger(__name__).debug(
                        "Optional UI operation failed.", exc_info=True
                    )
            widget.currentTextChanged.connect(_changed)
            return widget

        intent_group = QtWidgets.QGroupBox("Design Intent")
        intent_layout = QtWidgets.QFormLayout()
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
            LATTICE_OPTIMIZATION_FAMILIES,
        )

        lattice_mode = str(node.get_property("optimization_type") or "Topology") == "Lattice"
        optimization_type = _combo("optimization_type", ["Topology", "Lattice"], "Topology")

        def _optimization_type_changed(value):
            # Homogenized stress is not the stress inside a cell, so a lattice
            # optimization minimizes compliance at the material budget.
            if value == "Lattice":
                if node.get_property("design_goal") == "Minimum Mass Under Stress":
                    self.update_property("design_goal", "Lightweight Stiffness")
                    _apply_guided_settings(industrial_topopt_defaults("Lightweight Stiffness"))
                if node.has_property("stress_constraint") and bool(node.get_property("stress_constraint")):
                    self.update_property("stress_constraint", False)
                for name in ("symmetry_axes", "extrusion_axis", "draw_direction"):
                    self.update_property(name, "None")
            _refresh_topopt_later()

        optimization_type.currentTextChanged.connect(_optimization_type_changed)
        intent_layout.addRow("Optimization type", optimization_type)
        if lattice_mode:
            lattice_combo = _combo("lattice_type", LATTICE_OPTIMIZATION_FAMILIES)
            lattice_combo.currentTextChanged.connect(lambda _v: _refresh_topopt_later())
            intent_layout.addRow("Lattice type", lattice_combo)
            intent_layout.addRow(
                "Minimum relative cell density",
                _double("lattice_min_density", 0.1, 0.01, 0.95, decimals=2, step=0.05),
            )
            intent_layout.addRow(
                "Solid transition threshold",
                _double("lattice_max_density", 0.7, 0.01, 0.95, decimals=2, step=0.05),
            )
        objective = _intent_combo(
            "design_goal",
            INDUSTRIAL_DESIGN_GOALS,
            "Lightweight Stiffness",
            {
                "Lightweight Stiffness": "Maximize Stiffness",
                "Minimum Mass Under Stress": "Minimize Mass with Stress Limit",
            },
        )
        if lattice_mode:
            stress_index = objective.findText("Minimize Mass with Stress Limit")
            if stress_index >= 0:
                objective.model().item(stress_index).setEnabled(False)
                objective.setItemData(
                    stress_index,
                    "Not available for Lattice: the homogenized stress is not the stress "
                    "inside a cell. Validate the generated cells with FEA instead.",
                    QtCore.Qt.ToolTipRole,
                )
        intent_layout.addRow("Objective", objective)
        study = getattr(self._get_main_app(), "study", None)
        if study is not None and study.load_cases:
            aggregation = _combo("load_aggregation", ["Weighted Sum", "Worst Case"], "Weighted Sum")
            aggregation.setToolTip(
                "Weighted Sum combines compliance across cases. Worst Case uses a smooth approximation of the largest case compliance."
            )
            intent_layout.addRow("Load case aggregation", aggregation)
        else:
            load_hint = QtWidgets.QLabel("Enabled loads act together in one load case.")
            load_hint.setWordWrap(True)
            intent_layout.addRow(load_hint)
        stress_active = (
            not lattice_mode
            and (
                str(node.get_property("design_goal") or "") == "Minimum Mass Under Stress"
                or bool(node.get_property("stress_constraint"))
            )
        )
        if stress_active:
            yield_val = 0.0
            mat_payload = node.get_cached_input_value("material") if hasattr(node, "get_cached_input_value") else None
            if isinstance(mat_payload, dict):
                try:
                    yield_val = float(mat_payload.get("yield_strength") or mat_payload.get("yield_stress") or 0.0)
                except (TypeError, ValueError):
                    yield_val = 0.0
            if yield_val <= 0.0:
                app = self._get_main_app() if hasattr(self, "_get_main_app") else None
                study_obj = getattr(app, "study", None)
                parts = getattr(study_obj, "parts", None) or []
                if parts:
                    try:
                        yield_val = float(parts[0].material.get_property("yield_strength") or 0.0)
                    except (TypeError, ValueError, AttributeError):
                        yield_val = 0.0
            if yield_val <= 0.0:
                yield_hint = QtWidgets.QLabel(
                    "Set Yield strength (MPa) under Design Space → Material before running."
                )
                yield_hint.setWordWrap(True)
                yield_hint.setStyleSheet("color: #d29922; font-size: 11px;")
                intent_layout.addRow("", yield_hint)

        volfrac = max(0.01, min(0.99, _get_float("volfrac", 0.5)))
        material_container = QtWidgets.QWidget()
        material_layout = QtWidgets.QHBoxLayout(material_container)
        material_layout.setContentsMargins(0, 0, 0, 0)
        material_layout.setSpacing(6)
        material_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        material_slider.setRange(1, 99)
        material_slider.setValue(int(round(volfrac * 100)))
        material_spin = QtWidgets.QSpinBox()
        material_spin.setKeyboardTracking(False)
        material_spin.setRange(1, 99)
        material_spin.setSuffix("%")
        material_spin.setValue(int(round(volfrac * 100)))
        material_tooltip = (
            "Maximum optimized material volume as a percentage of the source "
            "design domain, including non-design material within that domain. "
            "Both objectives enforce this limit. Mass minimization may use less "
            "material and must satisfy the material's stress limit."
        )
        material_slider.setToolTip(material_tooltip)
        material_spin.setToolTip(material_tooltip)

        def update_material_volfrac(percent):
            material_slider.blockSignals(True)
            material_spin.blockSignals(True)
            material_slider.setValue(percent)
            material_spin.setValue(percent)
            material_slider.blockSignals(False)
            material_spin.blockSignals(False)
            self.update_property("volfrac", percent / 100.0)

        material_slider.valueChanged.connect(update_material_volfrac)
        material_spin.valueChanged.connect(update_material_volfrac)
        material_layout.addWidget(material_slider, 1)
        material_layout.addWidget(material_spin)
        intent_layout.addRow("Maximum Volume Fraction", material_container)

        intent_group.setLayout(intent_layout)
        self.props_layout.addWidget(intent_group)
        self._build_topopt_non_design_ui(node)
        if not lattice_mode and node.has_property("symmetry_axes"):
            controls = QtWidgets.QGroupBox("Manufacturing Controls")
            control_form = QtWidgets.QFormLayout(controls)
            definitions = (
                ("symmetry_axes", "Mirror symmetry", ["None", "X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"],
                 "Axes normal to the central mirror planes. The design space and preserved regions must share this symmetry."),
                ("extrusion_axis", "Extrusion axis", ["None", "X", "Y", "Z"],
                 "Keeps the design density constant along this axis. Use a constant design and preserved cross-section."),
                ("draw_direction", "Single draw direction", ["None", "+X", "-X", "+Y", "-Y", "+Z", "-Z"],
                 "Makes material density increase toward the mold opening on each pull line. Check the recovered surface for undercuts."),
            )
            for name, label, options, tooltip in definitions:
                control = _combo(name, options, "None")
                control.setToolTip(tooltip)
                control_form.addRow(label, control)
            self.props_layout.addWidget(controls)

        mesh_group = QtWidgets.QGroupBox("Mesh")
        mesh_layout = QtWidgets.QFormLayout(mesh_group)
        quality = _combo("voxel_mesh_quality", list(VOXEL_MESH_ELEMENT_BUDGETS), DEFAULT_VOXEL_MESH_QUALITY)
        quality.setToolTip(
            "Automatic element size. Element budgets for Coarse / Medium / Fine / Very Fine: "
            + " / ".join(f"{budget:,}" for budget in VOXEL_MESH_ELEMENT_BUDGETS.values())
            + ". The finest cubic grid inside the budget, Maximum Elements and "
            "available RAM is used. Coarse is a quick concept; Medium is the default."
        )
        size = _double("voxel_size", 0.0, 0.0, 1e6, decimals=4, step=0.1, suffix=" mm")
        size.setSpecialValueText("Automatic")
        size.setToolTip(
            "Edge length of the cubic voxel elements. Automatic uses the Resolution "
            "setting, refined where needed so the target minimum member spans three "
            "elements. The grid box pads outward to keep the exact size."
        )
        member = _double("topology_minimum_solid_size_mm", 0.0, 0.0, 1e6, decimals=4, step=0.5, suffix=" mm")
        member.setSpecialValueText("Automatic")
        member.setToolTip(
            "Length scale for the density filter. The solver uses at least three "
            "voxel edges and sets the filter radius to half this length. Check "
            "member thickness on the recovered geometry."
        )
        limit = _int("max_voxel_elements", DEFAULT_MAX_VOXEL_ELEMENTS, 0, 100_000_000)
        limit.setSpecialValueText("Unlimited")
        limit.setToolTip(
            "Safety cap on the number of voxel elements (default 1,000,000). "
            "An explicit element size or member size above it is rejected "
            "instead of being coarsened. 0 disables the cap."
        )
        estimate = QtWidgets.QLabel()
        estimate.setWordWrap(True)
        estimate.setObjectName("TopOptVoxelMeshEstimate")
        self.property_widgets.update({
            "voxel_mesh_quality": quality, "voxel_size": size,
            "topology_minimum_solid_size_mm": member, "max_voxel_elements": limit,
        })

        def _mesh_controls():
            self._topopt_source_bounds = None
            quality.setEnabled(size.value() <= 0)
            from pylcss.cae.design_studio.topology_optimization.configuration.length_scale import resolve_physical_length_scale
            from pylcss.cae.design_studio.topology_optimization.integration.execution_setup import plan_topology_voxel_mesh
            from pylcss.cae.design_studio.topology_optimization.integration.geometry_mapping import _mesh_bounds
            try:
                # Inspecting a node must not use lazy input resolution: an
                # uncomputed upstream node could launch meshing on the GUI
                # thread. Native CAD bounds also avoid display tessellation.
                source_bounds = _mesh_bounds(
                    node.get_cached_input_value("design_domain"),
                    allow_tessellation=False,
                )
                self._topopt_source_bounds = source_bounds
                if source_bounds is None:
                    estimate.setText("Preview the design space to estimate the mesh.")
                    estimate.setToolTip("Preview the design space geometry to update this estimate.")
                    estimate.setStyleSheet("")
                    return
                plan = plan_topology_voxel_mesh(node, source_bounds)
                scale = resolve_physical_length_scale(
                    plan.bounds, plan.shape, member.value()
                )
                ram = plan.estimated_memory_bytes / (1024 ** 3)
                estimate.setText(
                    f"{' × '.join(map(str, plan.shape))} · {plan.elements:,} voxels\n"
                    f"{plan.pitch:.4g} mm pitch · {ram:.2f} GiB RAM\n"
                    f"Target member size {scale.minimum_solid_size:.4g} mm · filter radius "
                    f"{scale.filter_radius:.4g} mm ({scale.filter_radius / plan.pitch:.3g} elements)"
                    + (" · Resource limited" if plan.resource_limited else "")
                    + (" · Over limit" if plan.resource_error() else "")
                )
                detail = (
                    f"Element size from {plan.mode.lower()}. Filter radius "
                    f"{scale.filter_radius:.4g} mm."
                )
                if plan.automatic_element_budget is not None:
                    detail += (
                        f" {plan.quality}: {plan.preset_element_budget:,} element budget, "
                        f"{plan.automatic_element_budget:,} after Maximum Elements and RAM."
                    )
                if scale.raised_to_mesh:
                    detail += " The requested minimum member is below three elements and is raised."
                estimate.setToolTip(plan.resource_error() or detail)
                estimate.setStyleSheet(
                    "font-weight: 600;"
                    if plan.resource_error() or scale.raised_to_mesh
                    else ""
                )
            except (TypeError, ValueError, OverflowError) as exc:
                estimate.setText(str(exc))
                estimate.setStyleSheet("font-weight: 600;")

        size.valueChanged.connect(lambda _value: _mesh_controls())
        member.valueChanged.connect(lambda _value: _mesh_controls())
        quality.currentTextChanged.connect(lambda _value: _mesh_controls())
        limit.valueChanged.connect(lambda _value: _mesh_controls())
        self._topopt_mesh_estimate_refresh = _mesh_controls
        mesh_layout.addRow("Resolution", quality)
        mesh_layout.addRow("Element size", size)
        mesh_layout.addRow("Optimization length scale" if lattice_mode else "Target Minimum Member Size", member)
        mesh_layout.addRow("Maximum elements", limit)
        mesh_layout.addRow("Estimate", estimate)
        _mesh_controls()
        previous_result = getattr(node, "_last_result", None)
        if isinstance(previous_result, dict) and previous_result.get("voxel_meshing"):
            solved_grid = previous_result.get("grid_shape") or previous_result["voxel_meshing"].get("grid")
            if solved_grid is not None:
                mesh_layout.addRow("Last solved grid", QtWidgets.QLabel(" × ".join(map(str, solved_grid))))
        self.props_layout.addWidget(mesh_group)
        if lattice_mode:
            self._build_lattice_geometry_ui(node, _combo, _double)
        self._build_topopt_advanced_ui(node)

        previous_result = getattr(node, "_last_result", None)
        is_lattice_structure = bool(isinstance(previous_result, dict) and previous_result.get("generated_lattice"))

        view_group = QtWidgets.QGroupBox("Visualization")
        view_layout = QtWidgets.QFormLayout()

        visualization = QtWidgets.QComboBox()
        visualization.setObjectName("TopOptViewMode")
        last_result = getattr(node, "_last_result", None)
        has_recovered_surface = bool(
            isinstance(last_result, dict)
            and isinstance(last_result.get("recovered_shape"), dict)
            and last_result["recovered_shape"].get("vertices") is not None
            and last_result["recovered_shape"].get("faces") is not None
        )
        from .result_fields import topopt_view_mode
        geometry_view = "Lattice" if is_lattice_structure else "Recovered Surface"
        visualization_modes = available_result_fields(last_result)
        if visualization_modes == ["Default View"]:
            visualization_modes = ["Density"]
        visualization.addItems(visualization_modes)
        current_view = str(
            (
                last_result.get("visualization_mode")
                if isinstance(last_result, dict)
                else None
            )
            or node.get_property("visualization")
            or geometry_view
        )
        current_view = topopt_view_mode(last_result or {}, current_view)
        if "density" in current_view.lower() or "voxel" in current_view.lower():
            current_view = "Density"
        view_index = visualization.findText(current_view)
        visualization.setCurrentIndex(view_index if view_index >= 0 else 0)
        visualization.currentTextChanged.connect(
            lambda v: self._set_topopt_visualization(node, v)
        )
        visualization.setToolTip(
            "Density: solved voxel field\n"
            "Recovered Surface: preserved material boundary; shows the exported STL when available\n"
            "CAD: fitted CAD surfaces\n"
            "FEA: completed independent analysis\n"
            "Lattice: generated cells with preserved solid regions"
        )
        view_layout.addRow("Mode", visualization)

        # A recovered surface is useful while reconstruction runs, but is not
        # evidence that an editable CAD body has been built.
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
        has_cad_body = bool(
            isinstance(last_result, dict)
            and cached_cad_shape(last_result, "auto") is not None
        )
        if has_recovered_surface:
            triangle_count = len(last_result["recovered_shape"]["faces"])
            preview_status = QtWidgets.QLabel(
                f"{triangle_count:,} triangles"
            )
            preview_status.setWordWrap(True)
            preview_status.setStyleSheet("color:#ffb74d; font-size:10px;")
            view_layout.addRow("Surface", preview_status)

        has_density = bool(
            isinstance(last_result, dict) and last_result.get("density") is not None
        )
        supports_cad = "STEP" in self._topopt_available_formats(node)
        cad_worker = getattr(self, "_topopt_cad_preview_worker", None)
        building_cad = cad_worker is not None and cad_worker.isRunning()
        display_failed = bool(has_cad_body and last_result.get("_cad_display_error"))
        solid_error = _topopt_cad_export_error((last_result or {}).get("cad_reconstruction"))
        build_cad = QtWidgets.QPushButton(
            "Rebuild CAD" if has_cad_body and solid_error else
            "Retry CAD display" if display_failed else "Build CAD")
        build_cad.setObjectName("TopOptBuildCad")
        build_cad.setEnabled(
            supports_cad and (has_recovered_surface or has_density)
            and (not has_cad_body or display_failed or bool(solid_error)) and not building_cad
        )
        build_cad.clicked.connect(lambda _checked=False: self._preview_topopt_cad(node))
        if not (is_lattice_structure and not supports_cad):
            view_layout.addRow(build_cad)
        else:
            build_cad.hide()
        if not supports_cad:
            cad_hint = "Lattice mesh is ready. Export as STL."
        elif building_cad:
            cad_hint = "Building CAD in the background."
        elif has_cad_body and solid_error:
            cad_hint = ("Fitted CAD surfaces are available for inspection. STEP solid export is unavailable. "
                        "Use Rebuild CAD to retry solid construction.\n" + solid_error)
        elif display_failed:
            cad_hint = "CAD is built, but its display failed. Retry CAD display to prepare its mesh again."
        elif has_cad_body:
            cad_hint = "CAD is ready. Select CAD above to view it or export as STEP."
        elif not (has_recovered_surface or has_density):
            cad_hint = "Run TopOpt first, then use Build CAD to create the CAD body."
        else:
            cad_hint = "Build CAD creates the CAD body for viewing and STEP export."
        build_cad.setToolTip(cad_hint)
        cad_hint_label = QtWidgets.QLabel(cad_hint)
        cad_hint_label.setObjectName("TopOptCadHint")
        cad_hint_label.setWordWrap(True)
        view_layout.addRow(cad_hint_label)

        # Report a lazily cached CAD body or a failed reconstruction.
        cad_report = (
            last_result.get("cad_reconstruction")
            if isinstance(last_result, dict)
            else None
        )
        if isinstance(cad_report, dict) and not cad_report.get("skipped"):
            method_name = str(cad_report.get("method") or "CAD B-rep")
            face_count = cad_report.get("cad_face_count_after_feature_healing")
            if face_count is None:
                face_count = cad_report.get("cad_face_count")
            count_label = f", {int(face_count)} faces" if face_count is not None else ""
            incomplete = cad_report.get("is_solid") is False or cad_report.get("export_ready") is False
            readiness = ("; surfaces only — STEP solid unavailable" if cad_report.get("is_solid") is False
                         else "; STEP export unavailable" if incomplete else "")
            cad_status = QtWidgets.QLabel(f"{method_name}{count_label}{readiness}")
            cad_status.setWordWrap(True)
            notes = [str(cad_report["error"])] if cad_report.get("error") else []
            warnings = cad_report.get("warnings") or ()
            if isinstance(warnings, str):
                warnings = [warnings]
            notes.extend(str(warning) for warning in warnings if warning)
            if notes:
                cad_status.setToolTip("\n".join(notes))
            if incomplete and notes:
                reason_label = QtWidgets.QLabel("\n".join(notes))
                reason_label.setWordWrap(True)
                reason_label.setStyleSheet("color:#ffb74d; font-size:10px;")
            cad_status.setStyleSheet(
                "color:#66d17a; font-size:10px;"
                if cad_report.get("valid") is True and not warnings and not incomplete
                else "color:#ffb74d; font-size:10px;"
            )
            view_layout.addRow("CAD", cad_status)
            if incomplete and notes:
                view_layout.addRow("Solid construction", reason_label)

        view_group.setLayout(view_layout)
        self.props_layout.addWidget(view_group)
        self._build_topopt_fea_ui(node)
        pipeline_group = self._build_export_group(
            node,
            default_filename=(
                "topopt_lattice.stl"
                if is_lattice_structure
                else "topology_optimized.step"
            ),
            is_lattice=is_lattice_structure,
        )
        self.props_layout.addWidget(pipeline_group)

    def _build_topopt_advanced_ui(self, node):
        """Expose structural study controls within the single default workflow."""
        ordered_names = (
            "optimizer", "max_iter", "tol", "convergence_patience", "penal",
            "density_cutoff", "stress_constraint",
            "topology_convergence_enabled", "topology_convergence_levels",
            "topology_objective_tolerance", "topology_overlap_tolerance",
        )
        custom_props = set(node.properties().get("custom", {}))
        names = set(ordered_names) & custom_props
        self._topopt_advanced_property_names = names
        content = QtWidgets.QGroupBox()
        content_layout = QtWidgets.QVBoxLayout(content)
        panel_layout = self.props_layout
        self.props_layout = content_layout
        try:
            fields = None
            try:
                from pylcss.cae.user_interface.study.forms import Field

                is_topology = lambda b: str(b.get_property("optimization_type") or "Topology") != "Lattice"  # noqa: E731
                conv_on = lambda b: bool(b.get_property("topology_convergence_enabled"))  # noqa: E731
                specs = {
                    "optimizer": Field("optimizer"),
                    "max_iter": Field("max_iter", minimum=1, maximum=10000),
                    "tol": Field("tol", minimum=1e-7, maximum=1.0),
                    "convergence_patience": Field("convergence_patience", minimum=1, maximum=1000),
                    "penal": Field("penal", minimum=1.0, maximum=10.0),
                    "density_cutoff": Field("density_cutoff", minimum=0.01, maximum=0.95),
                    "stress_constraint": Field("stress_constraint", visible=is_topology),
                    "topology_convergence_enabled": Field("topology_convergence_enabled"),
                    "topology_convergence_levels": Field("topology_convergence_levels", visible=conv_on, minimum=2, maximum=6),
                    "topology_objective_tolerance": Field("topology_objective_tolerance", visible=conv_on, minimum=0.0, maximum=1.0),
                    "topology_overlap_tolerance": Field("topology_overlap_tolerance", visible=conv_on, minimum=0.0, maximum=1.0),
                }
                fields = [specs[name] for name in ordered_names if name in names]
            except Exception:
                fields = None
            if fields is not None:
                try:
                    self._build_generic_ui(node, property_names=names, fields=fields)
                except TypeError:
                    self._build_generic_ui(node, property_names=names)
            else:
                self._build_generic_ui(node, property_names=names)
            overrides_raw = node.get_property("advanced_overrides") if node.has_property("advanced_overrides") else "[]"
            try:
                overrides = json.loads(overrides_raw or "[]")
            except (TypeError, ValueError):
                overrides = []
            if overrides:
                reset_btn = QtWidgets.QPushButton("Reset Defaults")
                reset_btn.setToolTip("Clear manual advanced overrides and restore defaults for the current objective.")

                def _reset_advanced():
                    from pylcss.cae.design_studio.topology_optimization.configuration.presets import (
                        industrial_topopt_defaults,
                    )

                    self._applying_topopt_defaults = True
                    try:
                        node.set_property("advanced_overrides", "[]")
                        fresh = type(node)()
                        defaults = {
                            k: fresh.get_property(k)
                            for k in names
                            if fresh.has_property(k)
                        }
                        defaults.update(industrial_topopt_defaults(node.get_property("design_goal")))
                        if str(node.get_property("optimization_type") or "Topology") == "Lattice":
                            defaults["stress_constraint"] = False
                        for key in names:
                            if key in defaults and node.has_property(key):
                                self.update_property(key, defaults[key])
                    finally:
                        self._applying_topopt_defaults = False
                    QtCore.QTimer.singleShot(
                        0,
                        lambda n=node: self.display_node(n) if self.current_node is n else None,
                    )

                reset_btn.clicked.connect(_reset_advanced)
                content_layout.addWidget(reset_btn)
        finally:
            self.props_layout = panel_layout
        section_states = getattr(self, "_section_states", None)
        expanded = bool(section_states.get("Advanced Settings", False)) if isinstance(section_states, dict) else False
        section = InspectorSection(
            "Advanced Settings", content, expanded=expanded, parent=self.props_widget,
        )
        section._state_key = "Advanced Settings"
        if isinstance(section_states, dict):
            section.toggle.toggled.connect(
                lambda checked: section_states.__setitem__("Advanced Settings", bool(checked))
            )
        self.props_layout.addWidget(section)

    def _build_lattice_geometry_ui(self, node, combo, number):
        """Set physical dimensions for geometry generated after optimization."""
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
            lattice_generation_unavailable_reason, topology_source,
        )
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_fit import (
            DEFAULT_LATTICE_QUALITY, LATTICE_QUALITY_BUDGETS,
        )
        from pylcss.cae.design_studio.topology_optimization.manufacturing import family_for

        result = getattr(node, "_last_result", None)
        source = topology_source(result) if isinstance(result, dict) else {}
        optimized = source.get("lattice_optimization") or {}
        group = QtWidgets.QGroupBox("Lattice Geometry")
        layout = QtWidgets.QFormLayout(group)
        family = family_for(str(optimized.get("family") or node.get_property("lattice_type") or ""))
        member_label = "Minimum strut diameter" if family and family.kind == "strut" else "Minimum wall thickness"
        quality = combo("lattice_quality", list(LATTICE_QUALITY_BUDGETS), DEFAULT_LATTICE_QUALITY)
        quality.setToolTip(
            "Sampling quality: Standard up to 8 million samples, High up to 64 million, "
            "Professional up to 128 million. Higher quality uses more memory. "
            "Cell size and minimum wall/strut are preserved. If they exceed the selected "
            "sampling budget, generation stops with an explanation."
        )
        layout.addRow("Surface sampling resolution", quality)
        for prop, label in (
            ("lattice_cell_size_mm", "Cell size"),
            ("lattice_min_thickness_mm", member_label),
            ("lattice_skin_thickness_mm", "Boundary skin"),
        ):
            widget = number(prop, 0.0, 0.0, 1e6, decimals=4, suffix=" mm")
            widget.setSpecialValueText("Auto fit" if prop == "lattice_cell_size_mm" else "Automatic")
            if prop == "lattice_skin_thickness_mm":
                widget.setSpecialValueText("None")
                widget.setToolTip(
                    "Zero adds no boundary skin. A positive thickness adds the "
                    "requested skin inside the CAD/STL boundary."
                )
            if prop == "lattice_cell_size_mm":
                widget.setToolTip(
                    "Auto fit sizes cells in the optimized cell zone, no smaller than the pitch "
                    "whose wall/strut at the minimum density is the minimum wall/strut, so the "
                    "cells keep the optimized density. A positive value sets the pitch; "
                    "generation stops if that pitch would make cells denser than optimized."
                )
            if prop == "lattice_min_thickness_mm":
                widget.setToolTip(
                    "A positive value is the physical minimum wall/strut thickness, reached "
                    "at the minimum density. Higher optimized cell densities produce thicker "
                    "members. Sampling quality never changes this minimum."
                )
            layout.addRow(label, widget)
        mesh_note = QtWidgets.QLabel(
            "These settings apply when generating the lattice from Results. Non-design solid regions are preserved."
        )
        mesh_note.setWordWrap(True)
        layout.addRow(mesh_note)
        if isinstance(result, dict) and result.get("generated_lattice"):
            report = result["generated_lattice"]
            label = QtWidgets.QLabel(f"{report['cell_family']} · {report['cell_size_mm']:.3g} mm cells")
            label.setWordWrap(True)
            layout.addRow("Generated", label)
            volume_change = report.get("material_volume_change_pct")
            if volume_change is not None:
                volume_label = QtWidgets.QLabel(f"{float(volume_change):+.1f}% material volume")
                volume_label.setToolTip("Volume of the generated cells and solid zones compared with "
                                        "the material volume of the optimized density field.")
                layout.addRow("Built vs optimized", volume_label)
            base = report.get("base_geometry") or {}
            if base:
                base_label = QtWidgets.QLabel(str(base.get("name") or base.get("kind") or "CAD/STL"))
                base_label.setWordWrap(True)
                base_label.setToolTip("Lattice cells are trimmed to this physical geometry.")
                layout.addRow("Base", base_label)
            active = getattr(self, "_topopt_lattice_worker", None)
            regenerate = QtWidgets.QPushButton("Regenerate Lattice")
            reason = lattice_generation_unavailable_reason(result)
            regenerate.setEnabled(not reason and not (active is not None and active.isRunning()))
            regenerate.setToolTip(reason)
            regenerate.clicked.connect(lambda _checked=False: self._generate_topopt_lattice(node))
            layout.addRow(regenerate)
        self.props_layout.addWidget(group)

    def _show_post_topopt_result(self, node, result):
        node._last_result = result
        node._last_structure_options = result.get("structure_options")
        node._last_member_plan = None
        node._last_cad_reconstruction_report = result.get("cad_reconstruction")
        from .result_fields import topopt_view_mode
        mode = "Lattice" if result.get("generated_lattice") else topopt_view_mode(result, result.get("visualization_mode") or "Recovered Surface")
        node.set_property("visualization", mode)
        result["visualization_mode"] = mode
        if result.get("generated_lattice"):
            node.set_property("cad_export_format", "STL")
            filename = node.get_property("cad_export_filename") or "topopt_lattice.stl"
            node.set_property("cad_export_filename", str(Path(filename).with_suffix(".stl")))
        window = self.window()
        window = getattr(window, "cad_widget", window)
        study_result = getattr(window, "result", None)
        results_map = getattr(study_result, "results", None)
        if isinstance(results_map, dict) and results_map:
            active_key = getattr(window, "active_case", None)
            target_key = active_key if active_key in results_map else next(iter(results_map))
            results_map[target_key] = result
        window._last_render_data = result
        window._last_rendered_node = node
        window._last_rendered_geom = None
        viewer = getattr(window, "viewer", None)
        render_result = getattr(window, "_render_result_in_viewer", None)
        if callable(render_result):
            render_result(result)
        elif viewer is not None:
            viewer.render_simulation(result)
        results_panel = getattr(window, "results", None)
        if results_panel is not None:
            results_panel.show_result(result)
        header = getattr(window, "_results_header", None)
        if header is not None and hasattr(header, "update_summary"):
            try:
                header.update_summary(result)
            except RuntimeError:
                pass
        QtCore.QTimer.singleShot(0, lambda: self.display_node(node) if self.current_node is node else None)

    def _generate_topopt_lattice(self, node):
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
            LATTICE_GEOMETRY_DEFAULTS, lattice_generation_unavailable_reason,
        )
        window = self.window()
        window = getattr(window, "cad_widget", window)
        if callable(getattr(window, "_execution_is_active", None)) and window._execution_is_active():
            return
        for name in ("_topopt_lattice_worker", "_topopt_fea_worker", "_topopt_cad_preview_worker", "_topopt_step_export_worker", "_topopt_mesh_export_worker"):
            active = getattr(self, name, None)
            if active is not None and active.isRunning():
                return
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            return
        reason = lattice_generation_unavailable_reason(result)
        if reason:
            QtWidgets.QMessageBox.information(self, "Generate Lattice", reason)
            return
        settings = {key: (LATTICE_GEOMETRY_DEFAULTS[key] if node.get_property(key) is None else node.get_property(key))
                    for key in LATTICE_GEOMETRY_DEFAULTS}
        worker = TopOptLatticeWorker(result, settings, parent=self)
        self._topopt_lattice_worker = worker
        status_bar = window.statusBar() if callable(getattr(window, "statusBar", None)) else None
        outcome = {"message": "Lattice generation cancelled."}
        clear_progress = getattr(window, "_clear_solve_progress", None)
        if callable(clear_progress):
            clear_progress()
        if status_bar is not None:
            status_bar.showMessage("Generating lattice mesh...")
        dialog = QtWidgets.QProgressDialog("Generating lattice cells...", "Cancel", 0, 0, self)
        dialog.setWindowTitle("Generate Lattice")
        dialog.setWindowModality(QtCore.Qt.NonModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.canceled.connect(worker.requestInterruption)

        def finish():
            dialog.close()
            self._topopt_lattice_worker = None
            if callable(clear_progress):
                clear_progress()
            update_actions = getattr(window, "_update_actions", None)
            if callable(update_actions):
                update_actions()
            if status_bar is not None:
                status_bar.showMessage(outcome["message"])
            QtCore.QTimer.singleShot(0, lambda: self.display_node(node) if self.current_node is node else None)
            pending = getattr(window, "_start_pending_execute", None)
            if callable(pending):
                QtCore.QTimer.singleShot(0, pending)

        def completed(output):
            # A solve or project switch may have replaced this result meanwhile.
            display_error = output.get("_lattice_display_error")
            outcome["message"] = (
                "Lattice mesh is ready for STL export. Preview unavailable."
                if display_error else "Lattice mesh is ready. Export as STL."
            )
            if getattr(node, "_last_result", None) is result:
                self._show_post_topopt_result(node, output)
                if display_error:
                    QtWidgets.QMessageBox.warning(
                        self, "Lattice Preview",
                        "The lattice mesh was generated and remains available for STL export. "
                        "Its preview could not be prepared:\n\n" + str(display_error),
                    )

        def failed(message):
            outcome["message"] = "Lattice generation failed."
            QtWidgets.QMessageBox.warning(self, "Lattice Generation", message)

        def cancelled():
            outcome["message"] = "Lattice generation cancelled."

        def progress(info, _density, _step, _total):
            stage = str(info.get("stage") or "Generating lattice mesh...")
            dialog.setLabelText(stage)
            if status_bar is not None:
                status_bar.showMessage("Lattice: " + stage)

        queued = QtCore.Qt.QueuedConnection
        worker.lattice_finished.connect(completed, queued)
        worker.lattice_error.connect(failed, queued)
        worker.lattice_cancelled.connect(cancelled, queued)
        worker.lattice_progress.connect(progress, queued)
        worker.finished.connect(finish, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        update_actions = getattr(window, "_update_actions", None)
        if callable(update_actions):
            update_actions()
        dialog.show()

    def _build_topopt_surface_quality_ui(self, result):
        """Surface quality UI omitted to keep the TopOpt inspector clean."""
        return

    def _build_lattice_infill_ui(self, node):
        """Set up a periodic unit cell, shell, and build resolution."""
        from PySide6 import QtGui
        from pylcss.input_values import as_bool
        from pylcss.cae.design_studio.topology_optimization.geometry.geometry_lattice import (
            lattice_unit_cell_section,
        )

        preview = QtWidgets.QLabel()
        preview.setFixedSize(72, 72)
        preview.setAccessibleName("Unit-cell preview")
        preview.setToolTip("Central XY section of one untrimmed unit cell at the target density.")
        plan = QtWidgets.QLabel()
        plan.setWordWrap(True)
        preview_key = None

        def refresh():
            nonlocal preview_key
            target = float(node.get_property("lattice_target_relative_density"))
            pattern = node.get_property("structure_mode")
            key = pattern, target
            if key != preview_key:
                preview_key = key
                try:
                    mask = lattice_unit_cell_section(pattern, target, samples=preview.width())
                except ValueError:
                    preview.clear()
                else:
                    pixels = np.ascontiguousarray(np.where(mask.T, 210, 45), dtype=np.uint8)
                    height, width = pixels.shape
                    image = QtGui.QImage(pixels.data, width, height, pixels.strides[0],
                                         QtGui.QImage.Format.Format_Grayscale8)
                    preview.setPixmap(QtGui.QPixmap.fromImage(image))
            geometry = node.get_input_value("design_domain", None)
            if geometry is None:
                plan.setText("Add a closed source body to calculate the cell size and grid.")
                return
            try:
                estimate = node.estimate_infill(geometry)
            except ValueError as exc:
                plan.setText(str(exc))
                return

            pitch = estimate["pitch"]
            lines = []
            if estimate["coarsened"]:
                lines.append(
                    f"Cell size increased from {estimate['requested_pitch']:.3g} mm "
                    f"to {pitch:.3g} mm to fit the grid."
                )
            elif node.get_property("infill_cell_size_mode") == "Automatic":
                lines.append(f"Cell size: {pitch:.3g} mm")
            spacing = max(estimate["surface"]["sampling_spacing_mm"])
            lines.append(f"Surface sampling: {spacing:.3g} mm")
            if node.get_property("infill_skin_mode") == "Automatic":
                lines.append(f"Outer shell: {estimate['skin']:.3g} mm")
            minimum = estimate["minimum_skin_fraction"]
            if minimum is not None and minimum > target + 1e-9:
                lines.append(
                    f"The outer shell alone occupies at least {minimum:.1%} of the "
                    f"source body, above the {target:.1%} target."
                )
            plan.setText("\n".join(lines))

        def update(prop, value, rebuild=False):
            self.update_property(prop, value)
            if rebuild:
                QtCore.QTimer.singleShot(0, self, lambda: self.display_node(node)
                                         if self.current_node is node else None)
            else:
                refresh()

        def combo(prop, options, *, rebuild=False):
            widget = QtWidgets.QComboBox()
            widget.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(1)
            for value, label in options:
                widget.addItem(label, value)
            current = node.get_property(prop)
            if prop == "structure_mode" and (family := family_for(current)) is not None:
                current = family.display_name
            widget.setCurrentIndex(max(0, widget.findData(current)))
            widget.currentIndexChanged.connect(
                lambda _index: update(prop, widget.currentData(), rebuild)
            )
            widget.setToolTip(self._PROPERTY_TOOLTIPS.get(prop, ""))
            return widget

        def number(prop, lo, hi, decimals, step, suffix, *, scale=1.):
            widget = TrimmedDoubleSpinBox()
            widget.setLocale(QtCore.QLocale(QtCore.QLocale.C))
            widget.setDecimals(decimals)
            widget.setRange(lo, hi)
            widget.setSingleStep(step)
            widget.setSuffix(suffix)
            widget.setKeyboardTracking(False)
            widget.setValue(scale * float(node.get_property(prop)))
            widget.valueChanged.connect(lambda value: update(prop, value / scale))
            widget.setToolTip(self._PROPERTY_TOOLTIPS.get(prop, ""))
            return widget

        def checkbox(prop, label, *, needs_refresh=True):
            widget = QtWidgets.QCheckBox(label)
            widget.setChecked(as_bool(node.get_property(prop)))
            if needs_refresh:
                widget.toggled.connect(lambda value: update(prop, value))
            else:
                widget.toggled.connect(lambda value: self.update_property(prop, value))
            widget.setToolTip(self._PROPERTY_TOOLTIPS.get(prop, ""))
            return widget

        unit_cell = QtWidgets.QGroupBox("Unit Cell and Shell")
        form = QtWidgets.QFormLayout(unit_cell)
        form.addRow("Unit cell", combo("structure_mode", [(name, name) for name in PUBLIC_LATTICE_FAMILY_NAMES]))
        form.addRow("Unit-cell section", preview)
        form.addRow("Target relative density", number(
            "lattice_target_relative_density", .01, 100., 2, 5., "%", scale=100.,
        ))
        manual = str(node.get_property("infill_cell_size_mode")).strip().lower() == "manual"
        form.addRow("Sizing", combo(
            "infill_cell_size_mode", [("Automatic", "Automatic"), ("Manual", "Manual")], rebuild=True,
        ))
        if manual:
            form.addRow("Cell size", number("infill_cell_size_mm", .1, 10000., 2, 1., " mm"))
        else:
            form.addRow("Automatic cell size", combo("infill_fineness", [
                (name, name) for name in AUTOMATIC_FINENESS_FRACTIONS
            ]))
        form.addRow("Outer shell", combo(
            "infill_skin_mode", [(name, name) for name in ("None", "Automatic", "Manual")], rebuild=True,
        ))
        if node.get_property("infill_skin_mode") == "Manual":
            form.addRow("Shell thickness", number("infill_skin_thickness_mm", 0., 10000., 3, .1, " mm"))
        form.addRow(plan)
        self.props_layout.addWidget(unit_cell)

        advanced = QtWidgets.QGroupBox("Advanced")
        advanced_form = QtWidgets.QFormLayout(advanced)
        advanced_form.addRow("Grid resolution", combo("infill_build_quality", [
            ("Standard", "Standard"), ("High", "High"), ("Professional", "Very high"),
        ]))
        if manual:
            advanced_form.addRow(checkbox("infill_allow_pitch_coarsening", "Allow larger cells"))
        advanced_form.addRow(checkbox("repair_lattice_connections", "Join trimmed fragments", needs_refresh=False))
        self.props_layout.addWidget(advanced)
        refresh()

    def _set_topopt_visualization(self, node, mode):
        """Switch between computed views without starting another operation."""
        mode = str(mode)
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict) or mode not in available_result_fields(result):
            return
        result["visualization_mode"] = mode
        self.update_property("visualization", mode)

    def _build_and_show_lattice_infill(self, node):
        window = self.window()
        window._last_rendered_node = node
        window._last_rendered_geom = None
        window._section_new_infill = node
        window._execute_graph(nodes=window._upstream_closure(node))

    def _topopt_cad_settings(self, node, result):
        """Collect reconstruction settings shared by the CAD view and export."""
        passive_regions = result.get("passive_regions")
        if not isinstance(passive_regions, dict) and hasattr(node, "_build_bc"):
            try:
                bc = node._build_bc()
                passive_regions = {
                    "solid_boxes": list(getattr(bc, "solid_boxes", ())),
                    "void_boxes": list(getattr(bc, "void_boxes", ())),
                    "solid_cylinders": list(getattr(bc, "solid_cylinders", ())),
                    "void_cylinders": list(getattr(bc, "void_cylinders", ())),
                    "joint_pin_cylinders": list(
                        getattr(bc, "joint_pin_cylinders", ())
                    ),
                }
            except Exception:
                passive_regions = {}
        if not isinstance(passive_regions, dict):
            passive_regions = {}

        strategy = 'auto'
        cutoff = float(
            result.get("density_cutoff")
            or node.get_property("density_cutoff")
            or 0.30
        )
        return {
            "passive_regions": passive_regions,
            "strategy": strategy,
            "cutoff": cutoff,
        }

    def _preview_topopt_cad(self, node):
        """Build and display the CAD body used by STEP export."""
        if "STEP" not in self._topopt_available_formats(node):
            return
        window = self.window()
        window = getattr(window, "cad_widget", window)
        for active_attr, active_obj in (
            ("worker", getattr(window, "worker", None)),
            ("_topopt_cad_preview_worker", getattr(self, "_topopt_cad_preview_worker", None)),
            ("_topopt_fea_worker", getattr(self, "_topopt_fea_worker", None)),
            ("_topopt_lattice_worker", getattr(self, "_topopt_lattice_worker", None)),
            ("_topopt_mesh_export_worker", getattr(self, "_topopt_mesh_export_worker", None)),
            ("_topopt_step_export_worker", getattr(self, "_topopt_step_export_worker", None)),
        ):
            if active_obj is not None and active_obj.isRunning():
                if hasattr(window, "statusBar") and window.statusBar():
                    msg = (
                        "CAD build already running."
                        if active_attr == "_topopt_cad_preview_worker"
                        else "Wait for the current background job to finish before building CAD."
                    )
                    window.statusBar().showMessage(msg)
                return

        result = getattr(node, "_last_result", None)
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
        from .viewer_simulation import _topopt_cad_display_mesh

        cached_shape = cached_cad_shape(result, "auto") if isinstance(result, dict) else None
        viewer = getattr(window, "viewer", None)
        if (
            cached_shape is not None
            and not _topopt_cad_export_error(result.get("cad_reconstruction"))
            and _topopt_cad_display_mesh(result, cached_shape) is None
            and viewer is not None
        ):
            # Reusing an existing body requires no boundary-condition or source
            # geometry queries, only a display cache prepared in the worker.
            result["visualization_mode"] = "CAD"
            node.set_property("visualization", "CAD")
            viewer._prepare_topopt_cad_display(result, cached_shape, force=True)
            viewer.render_simulation(result)
            return
        if not isinstance(result, dict) or (
            result.get("recovered_shape") is None and result.get("density") is None
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "No Result",
                "Run Topology first.",
            )
            return

        settings = self._topopt_cad_settings(node, result)
        worker = TopOptCadPreviewWorker(
            result,
            density_cutoff=settings["cutoff"],
            passive_regions=settings["passive_regions"],
            reconstruction_strategy=settings["strategy"],
            parent=self,
        )
        self._topopt_cad_preview_worker = worker
        if self.current_node is node:
            button = self.props_widget.findChild(QtWidgets.QPushButton, "TopOptBuildCad")
            if button is not None:
                button.setEnabled(False)
            hint = self.props_widget.findChild(QtWidgets.QLabel, "TopOptCadHint")
            if hint is not None:
                hint.setText("Building CAD in the background.")

        def _refresh_cad_inspector():
            from pylcss.cae.design_studio.topology_optimization.integration.study_identity import (
                is_density_study,
            )

            current = self.current_node
            if current is not None and is_density_study(current):
                self.display_node(current)

        def _finish(shape, report):
            self._topopt_cad_preview_worker = None
            if getattr(node, "_last_result", None) is not result:
                # A newer solve owns the node. This completed CAD job belongs
                # to the previous result and must not replace its geometry,
                # view selection, verification state or progress display.
                return
            report = dict(report or {})
            layout = report.pop('_surface_layout', None)
            if layout is not None:
                result['surface_layout'] = layout
                if isinstance(result.get('recovered_shape'), dict):
                    result['recovered_shape']['surface_layout'] = layout
            result["cad_shape"] = shape
            if result.get("validation"):
                result.pop("validation", None)
                result.pop("validation_summary", None)
                result["fea_analysis_status"] = "geometry_changed"
                from pylcss.cae.design_studio.topology_optimization.verification.quality_gate import update_verification_status
                update_verification_status(result)
            result["shape"] = shape
            result["cad_reconstruction"] = report
            result.pop("cad_error", None)
            result["cad_preview_mesh"] = worker.preview_mesh
            result["visualization_mode"] = "CAD"
            node._last_result = result
            node._last_cad_reconstruction_report = report

            previous_mode = node.get_property("visualization")
            if self.current_node is node:
                self.update_property(
                    "visualization",
                    "CAD",
                )
            else:
                node.set_property(
                    "visualization",
                    "CAD",
                )

            clear_progress = getattr(window, "_clear_solve_progress", None)
            if callable(clear_progress):
                clear_progress()
            update_actions = getattr(window, "_update_actions", None)
            if callable(update_actions):
                update_actions()
            if self.current_node is not node or previous_mode == "CAD":
                viewer = getattr(window, "viewer", None)
                if viewer is not None:
                    viewer.render_simulation(result)
            results_panel = getattr(window, "results", None)
            if results_panel is not None:
                try:
                    results_panel.show_result(result)
                except Exception:
                    logging.getLogger(__name__).debug(
                        "Could not refresh TopOpt CAD result summary.",
                        exc_info=True,
                    )
            header = getattr(window, "_results_header", None)
            if header is not None and hasattr(header, "update_summary"):
                try:
                    header.update_summary(result)
                except RuntimeError:
                    pass

            face_count = report.get(
                "cad_face_count", report.get("cad_face_count_after_feature_healing")
            )
            count_text = (
                f", {int(face_count)} faces" if face_count is not None else ""
            )
            if hasattr(window, "statusBar") and window.statusBar():
                solid_error = _topopt_cad_export_error(report)
                state = "CAD preview ready; STEP solid export unavailable" if solid_error else "CAD ready"
                window.statusBar().setToolTip(solid_error or "")
                window.statusBar().showMessage(
                    f"{state}{count_text}",
                    12000,
                )
            QtCore.QTimer.singleShot(0, _refresh_cad_inspector)

        def _fail(message):
            self._topopt_cad_preview_worker = None
            if getattr(node, "_last_result", None) is not result:
                return
            result["cad_error"] = message
            result["cad_reconstruction"] = {
                "method": "CAD reconstruction failed", "failed": True,
                "editable": False, "error": message,
            }
            mode = "Lattice" if result.get("generated_lattice") else "Recovered Surface"
            if mode not in available_result_fields(result):
                mode = "Density"
            result["visualization_mode"] = mode
            node.set_property("visualization", mode)
            viewer = getattr(window, "viewer", None)
            if viewer is not None:
                viewer.render_simulation(result)
            clear_progress = getattr(window, "_clear_solve_progress", None)
            if callable(clear_progress):
                clear_progress()
            update_actions = getattr(window, "_update_actions", None)
            if callable(update_actions):
                update_actions()
            header = getattr(window, "_results_header", None)
            if header is not None:
                header.update_summary(result)
            QtWidgets.QMessageBox.critical(
                self,
                "CAD Error",
                message,
            )
            QtCore.QTimer.singleShot(0, _refresh_cad_inspector)

        def _cancelled():
            self._topopt_cad_preview_worker = None
            if getattr(node, "_last_result", None) is not result:
                return
            mode = "Lattice" if result.get("generated_lattice") else "Recovered Surface"
            if mode not in available_result_fields(result):
                mode = "Density"
            result["visualization_mode"] = mode
            node.set_property("visualization", mode)
            viewer = getattr(window, "viewer", None)
            if viewer is not None:
                viewer.render_simulation(result)
            clear_progress = getattr(window, "_clear_solve_progress", None)
            if callable(clear_progress):
                clear_progress()
            update_actions = getattr(window, "_update_actions", None)
            if callable(update_actions):
                update_actions()
            if hasattr(window, "statusBar") and window.statusBar():
                window.statusBar().showMessage("CAD reconstruction cancelled.")
            QtCore.QTimer.singleShot(0, _refresh_cad_inspector)

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.preview_finished.connect(_finish, queued)
        worker.preview_error.connect(_fail, queued)
        worker.preview_cancelled.connect(_cancelled, queued)
        worker.finished.connect(worker.deleteLater)
        progress_slot = getattr(window, "_on_optimization_step", None) or getattr(
            window, "_on_progress", None
        )
        if callable(progress_slot):
            worker.preview_progress.connect(progress_slot, queued)
        set_progress = getattr(window, "_set_solve_progress", None)
        if callable(set_progress):
            set_progress("Building CAD...")
        if hasattr(window, "statusBar") and window.statusBar():
            window.statusBar().showMessage("Building CAD...")
        worker.start()
        update_actions = getattr(window, "_update_actions", None)
        if callable(update_actions):
            update_actions()

    def _refresh_topopt_recovered_shape(self, node, result):
        """Rebuild recovered_shape from the current density before export."""
        if isinstance(result, dict) and result.get("generated_lattice"):
            return result.get("recovered_shape")
        if not isinstance(result, dict) or result.get("density") is None:
            return result.get("recovered_shape") if isinstance(result, dict) else None
        try:
            import numpy as np
            from pylcss.cae.design_studio.topology_optimization.geometry.surface_recovery import (
                _recover_voxel_shape,
            )
            from pylcss.cae.design_studio.topology_optimization.geometry.recovery_payload import (
                surface_recovery_constraints,
            )
            from pylcss.cae.design_studio.topology_optimization.integration.lattice_settings import (
                resolve_lattice_structure_options,
            )

            bounds_payload = result.get("bounds")
            bounds = None
            if (
                isinstance(bounds_payload, dict)
                and "min" in bounds_payload
                and "max" in bounds_payload
            ):
                mins = np.asarray(bounds_payload["min"], dtype=float)
                maxs = np.asarray(bounds_payload["max"], dtype=float)
                if mins.size >= 3 and maxs.size >= 3 and np.all(maxs[:3] > mins[:3]):
                    bounds = (mins[:3], maxs[:3])

            density_array = np.asarray(result["density"], dtype=float)
            structure_options = resolve_lattice_structure_options(
                node,
                tuple(int(v) for v in density_array.shape),
                bounds,
            )
            recovered = _recover_voxel_shape(
                density_array,
                bounds,
                float(
                    result.get("density_cutoff")
                    or node.get_property("density_cutoff")
                    or 0.45
                ),
                **surface_recovery_constraints(result),
                extrusion_axis="none",
                structure_options=structure_options,
                member_plan=getattr(node, "_last_member_plan", None),
            )
            if recovered is not None and len(recovered.get("faces", [])) > 0:
                result["recovered_shape"] = recovered
                result.pop("cad_shape", None)
                result.pop("shape", None)
                result.pop("cad_reconstruction", None)
                result.pop("cad_preview_mesh", None)
                setattr(node, "_last_result", result)
                return recovered
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )
        return result.get("recovered_shape")

    def _topopt_available_formats(self, node):
        result = getattr(node, "_last_result", None)
        if isinstance(result, dict):
            return topopt_export_formats(result)
        if callable(getattr(node, "resolve_infill_cell_size", None)):
            return ("STL",)
        return topopt_export_formats(node.get_property("structure_mode"))

    def _build_export_group(
        self, node, default_filename: str = "topology_optimized.step", is_lattice: bool = False
    ) -> QtWidgets.QGroupBox:
        """Create the unified Export panel with File Name, Browse, Export As, and a single Export button."""
        group = QtWidgets.QGroupBox("Export")
        layout = QtWidgets.QFormLayout()
        layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        formats = self._topopt_available_formats(node)
        cur_fmt = str(node.get_property("cad_export_format") or formats[0]).upper()
        if cur_fmt not in formats:
            cur_fmt = formats[0]
            node.set_property("cad_export_format", cur_fmt)
        ext_map = {"STEP": ".step", "STL": ".stl", "3MF": ".3mf"}
        cur_ext = ext_map.get(cur_fmt, ".step")

        cur_name = str(node.get_property("cad_export_filename") or default_filename)
        p_name = Path(cur_name)
        if p_name.suffix.lower() in [".step", ".stp", ".stl", ".3mf"]:
            cur_name = str(p_name.with_suffix(cur_ext))

        # 1) File Name row with line edit + Browse button
        file_container = QtWidgets.QWidget()
        file_layout = QtWidgets.QHBoxLayout(file_container)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.setSpacing(4)

        file_edit = QtWidgets.QLineEdit(cur_name)
        file_edit.setToolTip("Destination path and filename for the exported model.")
        file_edit.editingFinished.connect(
            lambda: self.update_property("cad_export_filename", file_edit.text().strip())
        )
        file_layout.addWidget(file_edit, 1)

        btn_browse = QtWidgets.QPushButton("Browse...")
        btn_browse.setToolTip("Choose destination directory and filename.")
        file_layout.addWidget(btn_browse, 0)

        layout.addRow("File name", file_container)

        # 2) Export As combo box
        format_combo = QtWidgets.QComboBox()
        format_labels = {"STEP": "STEP (*.step)", "STL": "STL (*.stl)", "3MF": "3MF Lattice (*.3mf)"}
        for fmt in formats:
            format_combo.addItem(format_labels[fmt], fmt)

        idx = format_combo.findData(cur_fmt)
        if idx >= 0:
            format_combo.setCurrentIndex(idx)

        def _on_format_changed(index):
            fmt_data = str(format_combo.itemData(index) or "STEP").upper()
            node.set_property("cad_export_format", fmt_data)
            new_ext = ext_map.get(fmt_data, ".step")
            txt = file_edit.text().strip()
            if txt:
                p = Path(txt)
                if p.suffix.lower() in [".step", ".stp", ".stl", ".3mf"]:
                    updated = str(p.with_suffix(new_ext))
                else:
                    updated = txt + new_ext
                file_edit.setText(updated)
                self.update_property("cad_export_filename", updated)

        format_combo.currentIndexChanged.connect(_on_format_changed)
        layout.addRow("Export as", format_combo)

        # Browse handler
        def _on_browse():
            fmt_data = str(format_combo.currentData() or "STEP").upper()
            filters = {
                "STEP": "STEP Files (*.step *.stp)",
                "STL": "STL Files (*.stl)",
                "3MF": "3MF Files (*.3mf)",
            }
            filter_str = filters.get(fmt_data, "All Files (*.*)")
            cur_path = file_edit.text().strip()
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, f"Export {fmt_data}", cur_path, filter_str
            )
            if path:
                req_ext = ext_map.get(fmt_data, "")
                if req_ext and not path.lower().endswith(req_ext):
                    path += req_ext
                file_edit.setText(path)
                self.update_property("cad_export_filename", path)

        btn_browse.clicked.connect(_on_browse)

        # 3) Single unified Export button
        btn_export = QtWidgets.QPushButton("Export")
        btn_export.setStyleSheet("font-weight: bold; padding: 5px;")
        btn_export.setToolTip("Export the model using the selected format and filename.")
        btn_export.clicked.connect(lambda: self._export_topopt_unified(node, format_combo, file_edit))
        layout.addRow("", btn_export)

        group.setLayout(layout)
        return group

    def _ensure_recovered_surface(self, node, result: dict) -> dict | None:
        """Ensure result has a recovered surface mesh, computing it on demand if needed."""
        recovered = result.get("recovered_shape")
        if isinstance(recovered, dict) and len(recovered.get("vertices", [])) > 0:
            return recovered
        field = result.get("recovery_density") if result.get("recovery_density") is not None else result.get("density")
        if field is None:
            return None
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_features import (
            _payload_bounds,
        )
        bounds = _payload_bounds(result)
        if bounds is None:
            bb_min = node.get_property("bounding_box_min") or [0.0, 0.0, 0.0]
            bb_max = node.get_property("bounding_box_max") or list(np.shape(field))
            bounds = (bb_min, bb_max)
        cutoff = float(result.get("recovery_cutoff") or result.get("density_cutoff") or 0.5)
        try:
            from pylcss.cae.design_studio.topology_optimization.geometry.surface_recovery import (
                _recover_voxel_shape,
            )
            from pylcss.cae.design_studio.topology_optimization.geometry.recovery_payload import (
                surface_recovery_constraints,
            )
            recovered = _recover_voxel_shape(
                np.asarray(field, dtype=float),
                bounds,
                cutoff,
                **surface_recovery_constraints(result),
                extrusion_axis=result.get("extrusion_axis") or "none",
                structure_options=result.get("structure_options"),
                member_plan=result.get("member_plan"),
            )
            if isinstance(recovered, dict):
                result["recovered_shape"] = recovered
                setattr(node, "_last_recovered_shape", recovered)
                return recovered
        except Exception as exc:
            logging.getLogger(__name__).warning("Auto surface recovery on export failed: %s", exc)
        return None

    def _export_topopt_unified(
        self, node, format_combo=None, file_edit=None, *, export_format=None, prompt=False,
    ):
        """Export geometry to the user's chosen file and format without failure."""
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict) or result.get("type") != "topopt_voxel":
            QtWidgets.QMessageBox.warning(
                self,
                "No Result",
                "Run the study first before exporting.",
            )
            return

        if export_format is not None:
            fmt = export_format
        elif format_combo is not None:
            fmt = str(format_combo.currentData() or "STEP").upper()
        else:
            fmt = str(node.get_property("cad_export_format") or "STEP").upper()

        path = ""
        if file_edit is not None:
            path = file_edit.text().strip()
        if not path:
            path = str(node.get_property("cad_export_filename") or "").strip()

        ext_map = {"STEP": ".step", "STL": ".stl", "3MF": ".3mf"}
        req_ext = ext_map.get(fmt, ".step")

        # If user did not specify an absolute path, prompt with file chooser
        if prompt or not path or not os.path.isabs(path):
            filters = {
                "STEP": "STEP Files (*.step *.stp)",
                "STL": "STL Files (*.stl)",
                "3MF": "3MF Files (*.3mf)",
            }
            filter_str = filters.get(fmt, "All Files (*.*)")
            default_name = path if path else f"topology_optimized{req_ext}"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, f"Export {fmt}", default_name, filter_str
            )
            if not path:
                return
            if not path.lower().endswith(req_ext):
                path += req_ext
            if file_edit is not None:
                file_edit.setText(path)
            self.update_property("cad_export_filename", path)

        if fmt == "STEP":
            self._execute_export_step(node, path)
        elif fmt == "STL":
            self._execute_export_stl(node, path)
        elif fmt == "3MF":
            self._execute_export_3mf(node, path)

    def _status_window(self):
        """Resolve the hosted study workbench so CAEMainWindow never spawns a second status bar."""
        window = self.window()
        return getattr(window, "cad_widget", window)

    def _show_status_message(self, message: str, *, tooltip: str | None = None) -> None:
        window = self._status_window()
        bar = window.statusBar() if hasattr(window, "statusBar") else None
        if bar is not None:
            if tooltip is not None:
                bar.setToolTip(tooltip)
            bar.showMessage(message)

    def _execute_export_step(self, node, export_path: str):
        if "STEP" not in self._topopt_available_formats(node):
            QtWidgets.QMessageBox.information(self, "STL Geometry", "Export this complete lattice body as STL. Member-only STEP would omit its outer skin.")
            return
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            QtWidgets.QMessageBox.warning(self, "No Result", "Run the study first before exporting.")
            return

        worker = getattr(self, "_topopt_step_export_worker", None)
        if worker is not None and worker.isRunning():
            self._show_status_message("STEP export already running.")
            return

        from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
        settings = self._topopt_cad_settings(node, result)
        cad_shape = cached_cad_shape(result, settings["strategy"])

        node.set_property("cad_export_filename", export_path)
        worker = TopOptStepExportWorker(
            result,
            export_path,
            density_cutoff=settings["cutoff"],
            passive_regions=settings["passive_regions"],
            reconstruction_strategy=settings["strategy"],
            cached_shape=cad_shape,
            parent=self,
        )
        self._topopt_step_export_worker = worker

        def _update_window_actions():
            win = self._status_window()
            upd = getattr(win, "_update_actions", None)
            if callable(upd):
                upd()

        def _finish(out_path):
            self._topopt_step_export_worker = None
            # Only attach to the result this export used: a newer solve must
            # never receive a body prepared from an earlier density field.
            if worker.reconstruction_report is not None and getattr(node, "_last_result", None) is result:
                result["cad_shape"] = worker.cached_shape
                result["shape"] = worker.cached_shape
                result["cad_reconstruction"] = worker.reconstruction_report
                result["cad_preview_mesh"] = worker.preview_mesh
                node._last_cad_reconstruction_report = worker.reconstruction_report
            _update_window_actions()
            self._show_status_message(f"STEP exported: {out_path}")

        def _fail(msg):
            self._topopt_step_export_worker = None
            _update_window_actions()
            QtWidgets.QMessageBox.critical(self, "Export Error", msg)

        def _cancelled():
            self._topopt_step_export_worker = None
            _update_window_actions()
            self._show_status_message("STEP export cancelled.")

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.export_finished.connect(_finish, queued)
        worker.export_error.connect(_fail, queued)
        worker.export_cancelled.connect(_cancelled, queued)
        worker.finished.connect(worker.deleteLater)
        self._show_status_message("Exporting CAD body as STEP...")
        worker.start()
        _update_window_actions()

    def _execute_export_stl(self, node, export_path: str):
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            QtWidgets.QMessageBox.warning(self, "No Result", "Run the study first before exporting.")
            return

        active_worker = getattr(self, "_topopt_mesh_export_worker", None)
        if active_worker is not None and active_worker.isRunning():
            self._show_status_message("A mesh export is already running.")
            return

        from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import cached_cad_shape
        settings = self._topopt_cad_settings(node, result)
        structure_options = result.get("structure_options")
        cad_shape = cached_cad_shape(result, settings["strategy"])
        recovered = result.get("recovered_shape")
        cad_report = result.get("cad_reconstruction")

        # Recovery is expensive too; let the isolated export job do it. A
        # filename change or Export click must never rebuild the surface here.
        if (cad_shape is None and not isinstance(recovered, dict)
                and result.get("recovery_density") is None and result.get("density") is None):
            QtWidgets.QMessageBox.warning(
                self,
                "No Geometry",
                "Could not recover surface for STL export. Ensure the study produced a density field.",
            )
            return

        node.set_property("cad_export_filename", export_path)
        worker = TopOptMeshExportWorker(
            export_path,
            cad_shape=cad_shape,
            recovered_shape=recovered,
            topology_result=result,
            structure_options=structure_options,
            member_plan=result.get("member_plan"),
            export_format="stl",
            parent=self,
        )
        self._topopt_mesh_export_worker = worker

        def _update_window_actions():
            win = self._status_window()
            upd = getattr(win, "_update_actions", None)
            if callable(upd):
                upd()

        def _finish(details):
            self._topopt_mesh_export_worker = None
            source_unchanged = result.get("recovered_shape") is recovered
            if details.get("non_design_preservation", {}).get("exact_cad_restoration_applied"):
                source_unchanged = source_unchanged and result.get("cad_reconstruction") is cad_report
            if getattr(node, "_last_result", None) is result and source_unchanged:
                if recovered is None and isinstance(details.get("recovered_shape"), dict):
                    result["recovered_shape"] = details["recovered_shape"]
                if isinstance(details.get("stl_shape"), dict):
                    # Keep the exact exported boundary separate from the
                    # optimization contour used for later CAD fitting.
                    mesh = dict(details["stl_shape"])
                    mesh["source_recovered_shape"] = result.get("recovered_shape")
                    mesh["source_cad_shape"] = cad_shape
                    mesh["source_cad_report"] = cad_report
                    result["stl_shape"] = mesh
                result["stl_export"] = {key: value for key, value in details.items()
                                        if key not in {"recovered_shape", "stl_shape"}}
                window = self._status_window()
                if (getattr(window, "_last_rendered_geom", None) is result
                        and result.get("visualization_mode") in {"Recovered Surface", "Lattice"}
                        and getattr(window, "viewer", None) is not None):
                    window.viewer.render_simulation(result)
            triangle_count = int(details.get("triangles", 0))
            source = str(details.get("source") or "")
            suffix = f" from {source}" if source else ""
            warnings = "\n".join(str(value) for value in details.get("warnings", []))
            _update_window_actions()
            self._show_status_message(
                f"Exported {triangle_count} STL triangles{suffix} to {details['path']}"
                + (f". {warnings}" if warnings else ""),
                tooltip=warnings,
            )

        def _fail(message):
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            QtWidgets.QMessageBox.critical(self, "Export Error", message)

        def _cancelled():
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            self._show_status_message("STL export cancelled.")

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.export_finished.connect(_finish, queued)
        worker.export_error.connect(_fail, queued)
        worker.export_cancelled.connect(_cancelled, queued)
        worker.finished.connect(worker.deleteLater)
        self._show_status_message("Exporting topology as STL...")
        worker.start()
        _update_window_actions()

    def _execute_export_3mf(self, node, export_path: str):
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            QtWidgets.QMessageBox.warning(self, "No Result", "Run the study first before exporting.")
            return

        active_worker = getattr(self, "_topopt_mesh_export_worker", None)
        if active_worker is not None and active_worker.isRunning():
            self._show_status_message("An export is already running.")
            return

        structure_options = result.get("structure_options")
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import lattice_cad_strategy
        if lattice_cad_strategy(structure_options) != "beam":
            QtWidgets.QMessageBox.information(
                self,
                "Not a Strut Lattice",
                "3MF Beam Lattice export is only available for strut lattices (BCC, Octet). "
                "For other shapes, export as STL or STEP.",
            )
            return

        node.set_property("cad_export_filename", export_path)
        worker = TopOptMeshExportWorker(
            export_path,
            topology_result=result,
            structure_options=structure_options,
            member_plan=result.get("member_plan"),
            export_format="3mf",
            parent=self,
        )
        self._topopt_mesh_export_worker = worker

        def _update_window_actions():
            win = self._status_window()
            upd = getattr(win, "_update_actions", None)
            if callable(upd):
                upd()

        def _finish(details):
            self._topopt_mesh_export_worker = None
            beam_count = int(details.get("beams", 0))
            _update_window_actions()
            self._show_status_message(
                f"Exported {beam_count} 3MF beams to {details['path']}"
            )

        def _fail(message):
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            QtWidgets.QMessageBox.critical(self, "Export Error", message)

        def _cancelled():
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            self._show_status_message("3MF export cancelled.")

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.export_finished.connect(_finish, queued)
        worker.export_error.connect(_fail, queued)
        worker.export_cancelled.connect(_cancelled, queued)
        worker.finished.connect(worker.deleteLater)
        self._show_status_message("Exporting beam lattice as 3MF...")
        worker.start()
        _update_window_actions()

    def _export_topopt_step(self, node):
        """Legacy helper: exports STEP."""
        default_name = str(node.get_property("cad_export_filename") or "topology_optimized.step")
        if not default_name.lower().endswith((".step", ".stp")):
            default_name = str(Path(default_name).with_suffix(".step"))
        self._execute_export_step(node, default_name)

    def _export_topopt_stl(self, node):
        """Legacy helper: exports STL."""
        default_name = str(node.get_property("cad_export_filename") or "topology_optimized.stl")
        if not default_name.lower().endswith(".stl"):
            default_name = str(Path(default_name).with_suffix(".stl"))
        self._execute_export_stl(node, default_name)

    def _export_topopt_beam_3mf(self, node):
        """Legacy helper: exports 3MF."""
        default_name = str(node.get_property("cad_export_filename") or "topology_optimized.3mf")
        if not default_name.lower().endswith(".3mf"):
            default_name = str(Path(default_name).with_suffix(".3mf"))
        self._execute_export_3mf(node, default_name)

