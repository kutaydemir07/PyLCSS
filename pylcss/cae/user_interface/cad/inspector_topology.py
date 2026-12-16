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
        stiffness_goal = str(node.get_property("design_goal") or "Lightweight Stiffness") == "Lightweight Stiffness"
        if not lattice_mode and stiffness_goal and node.has_property("stress_constraint"):
            # As in Inspire, a stiffness objective may add a global stress
            # constraint; the mass objective always carries its stress limit.
            stress = _check("stress_constraint", "Limit von Mises stress to yield")
            stress.toggled.connect(lambda _checked: _refresh_topopt_later())
            intent_layout.addRow("Stress constraint", stress)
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
            self._build_lattice_geometry_ui(node, _mapped_combo, _double)
        self._build_topopt_advanced_ui(node)

    def _build_topopt_advanced_ui(self, node):
        """Expose structural study controls within the single default workflow."""
        ordered_names = (
            "optimizer", "max_iter", "tol", "convergence_patience", "penal",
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

                specs = {
                    "optimizer": Field("optimizer"),
                    "max_iter": Field("max_iter", minimum=1, maximum=10000),
                    "tol": Field("tol", minimum=1e-7, maximum=1.0),
                    "convergence_patience": Field("convergence_patience", minimum=1, maximum=1000),
                    "penal": Field("penal", minimum=1.0, maximum=10.0),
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

    def _build_lattice_geometry_ui(self, node, mapped_combo, number):
        """Set physical dimensions for geometry generated after optimization."""
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
            lattice_generation_unavailable_reason, topology_source,
        )
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_fit import (
            DEFAULT_LATTICE_QUALITY, LATTICE_QUALITY_LABELS,
        )
        from pylcss.cae.design_studio.topology_optimization.manufacturing import family_for

        result = getattr(node, "_last_result", None)
        source = topology_source(result) if isinstance(result, dict) else {}
        optimized = source.get("lattice_optimization") or {}
        group = QtWidgets.QGroupBox("Lattice Geometry")
        layout = QtWidgets.QFormLayout(group)
        family = family_for(str(optimized.get("family") or node.get_property("lattice_type") or ""))
        member_label = "Minimum strut diameter" if family and family.kind == "strut" else "Minimum wall thickness"
        quality = mapped_combo("lattice_quality", LATTICE_QUALITY_LABELS, DEFAULT_LATTICE_QUALITY)
        quality.setToolTip(
            "Sampling quality: Medium up to 8 million samples, Fine up to 64 million, "
            "Very Fine up to 128 million. Higher quality uses more memory. "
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
            widget.setValue(scale * float(node.get_property(prop) or 0.0))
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

        from pylcss.cae.design_studio.topology_optimization.manufacturing.lattice_families import (
            ALL_INFILL_FAMILY_NAMES,
            STRUT_FAMILIES,
            TPMS_FAMILIES,
            FAMILIES,
        )

        unit_cell = QtWidgets.QGroupBox("Unit Cell and Shell")
        form = QtWidgets.QFormLayout(unit_cell)
        form.addRow("Unit cell", combo("structure_mode", [(name, name) for name in ALL_INFILL_FAMILY_NAMES], rebuild=True))
        form.addRow("Unit-cell section", preview)
        target_widget = number(
            "lattice_target_relative_density", .01, 100., 2, 5., "%", scale=100.,
        )
        if str(node.get_property("infill_grading_mode") or "Uniform") != "Uniform":
            # Graded infill takes its density from the grading range below.
            target_widget.setEnabled(False)
            target_widget.setToolTip("Density grading is on: Min and Max density set the density.")
        form.addRow("Target relative density", target_widget)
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
        form.addRow("Junction fillet radius", number("infill_smooth_blend_radius_mm", 0., 100., 2, .2, " mm"))
        form.addRow(plan)
        self.props_layout.addWidget(unit_cell)

        cur_fam = family_for(node.get_property("structure_mode"))
        csys_group = QtWidgets.QGroupBox("Coordinate System & Orientation")
        csys_form = QtWidgets.QFormLayout(csys_group)
        csys_mode = str(node.get_property("infill_coordinate_system") or "Cartesian")
        csys_form.addRow("Coordinate system", combo(
            "infill_coordinate_system", [("Cartesian", "Cartesian"), ("Cylindrical", "Cylindrical"), ("Spherical", "Spherical")], rebuild=True,
        ))
        if csys_mode in {"Cylindrical", "Spherical"}:
            if csys_mode == "Cylindrical":
                csys_form.addRow("Cylindrical axis", combo("infill_cylindrical_axis", [("Z", "Z"), ("X", "X"), ("Y", "Y")]))
            csys_form.addRow("Circumferential cells", number("infill_cylindrical_circumferential_cells", 3., 200., 0, 1., ""))
        else:
            csys_form.addRow("Cell size Y (0=iso)", number("infill_cell_size_y_mm", 0., 10000., 2, 1., " mm"))
            csys_form.addRow("Cell size Z (0=iso)", number("infill_cell_size_z_mm", 0., 10000., 2, 1., " mm"))
        csys_form.addRow("Rotation X", number("infill_rotation_x_deg", -180., 180., 1, 15., " °"))
        csys_form.addRow("Rotation Y", number("infill_rotation_y_deg", -180., 180., 1, 15., " °"))
        csys_form.addRow("Rotation Z", number("infill_rotation_z_deg", -180., 180., 1, 15., " °"))
        if cur_fam is not None and cur_fam.is_prismatic:
            csys_form.addRow("Extrusion axis", combo("infill_extrusion_axis", [("Z", "Z"), ("X", "X"), ("Y", "Y")]))
        self.props_layout.addWidget(csys_group)

        grading_group = QtWidgets.QGroupBox("Functional Grading & Blending")
        grading_form = QtWidgets.QFormLayout(grading_group)
        g_mode = str(node.get_property("infill_grading_mode") or "Uniform")
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_fields import GRADING_MODES

        grading_form.addRow("Density grading", combo(
            "infill_grading_mode", [(m, m) for m in GRADING_MODES], rebuild=True,
        ))
        if g_mode != "Uniform":
            grading_form.addRow("Min density", number("infill_grading_min_density", 2., 98., 1, 5., " %", scale=100.))
            grading_form.addRow("Max density", number("infill_grading_max_density", 2., 98., 1, 5., " %", scale=100.))

        def text_edit(prop, placeholder):
            widget = QtWidgets.QLineEdit(str(node.get_property(prop) or ""))
            widget.setPlaceholderText(placeholder)
            widget.editingFinished.connect(lambda: update(prop, widget.text().strip()))
            widget.setToolTip(self._PROPERTY_TOOLTIPS.get(prop, ""))
            return widget

        if g_mode == "Formula":
            grading_form.addRow("Density formula", text_edit("infill_grading_formula", "0.15 + 0.40 * zn"))
        if g_mode == "Attractor":
            grading_form.addRow("Attractors", text_edit("infill_grading_attractors", "x, y, z, radius; x, y, z, radius"))
        def file_row(prop, placeholder, title):
            path_edit = text_edit(prop, placeholder)
            browse = QtWidgets.QPushButton("Browse…")

            def choose_field_file():
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, title, path_edit.text(),
                    "Point clouds (*.csv *.txt *.xyz *.dat *.npy);;All files (*)",
                )
                if path:
                    path_edit.setText(path)
                    update(prop, path)

            browse.clicked.connect(choose_field_file)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(path_edit, 1)
            row.addWidget(browse)
            return row

        if g_mode == "Field File":
            grading_form.addRow("Field file", file_row(
                "infill_grading_field_path", "CSV/TXT with x, y, z, value", "Density field point cloud"))
            grading_form.addRow(checkbox("infill_grading_field_invert", "High values give low density"))
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_fields import CELL_SIZE_GRADING_MODES

        cg_mode = str(node.get_property("infill_cell_size_grading_mode") or "Uniform")
        grading_form.addRow("Cell-size grading", combo(
            "infill_cell_size_grading_mode",
            [(m, m) for m in CELL_SIZE_GRADING_MODES],
            rebuild=True,
        ))
        if cg_mode in {"Linear X", "Linear Y", "Linear Z", "Radial"}:
            grading_form.addRow("End cell size", number("infill_cell_size_end_mm", 0., 10000., 2, 1., " mm"))
        elif cg_mode == "Formula":
            grading_form.addRow("Cell-size formula", text_edit("infill_cell_size_formula", "4 + 8 * zn"))
        elif cg_mode == "Field File":
            grading_form.addRow("Cell-size file", file_row(
                "infill_cell_size_field_path", "CSV/TXT with x, y, z, size (mm)", "Cell-size point cloud"))
        if cur_fam is not None and cur_fam.is_tpms:
            tpms_opts = [("", "None")] + [
                (FAMILIES[k].display_name, FAMILIES[k].display_name) for k in TPMS_FAMILIES
                if FAMILIES[k].wall_mode == cur_fam.wall_mode and k != cur_fam.key
            ]
            grading_form.addRow("Hybrid blend cell", combo("infill_hybrid_second_family", tpms_opts, rebuild=True))
            if str(node.get_property("infill_hybrid_second_family") or "").strip():
                grading_form.addRow("Hybrid blend axis", combo("infill_hybrid_blend_axis", [(a, a) for a in ("Z", "X", "Y", "Radial", "Surface")]))
                grading_form.addRow("Transition width", number("infill_hybrid_transition_width", .02, 1., 2, .05, ""))
            grading_form.addRow(checkbox("infill_normalize_tpms_thickness", "Uniform wall thickness (gradient SDF)", needs_refresh=False))
        if cur_fam is not None and cur_fam.is_spinodoid:
            grading_form.addRow("Cone angle X", number("infill_spinodoid_theta_x", 0., 90., 1, 5., " °"))
            grading_form.addRow("Cone angle Y", number("infill_spinodoid_theta_y", 0., 90., 1, 5., " °"))
            grading_form.addRow("Cone angle Z", number("infill_spinodoid_theta_z", 0., 90., 1, 5., " °"))
        if cur_fam is not None and cur_fam.is_voronoi:
            from pylcss.cae.design_studio.topology_optimization.geometry.lattice_conformal import MAXIMUM_VORONOI_SEEDS
            grading_form.addRow("Voronoi cell count (0=auto)", number(
                "infill_voronoi_seed_count", 0., float(MAXIMUM_VORONOI_SEEDS), 0, 10., ""))
        if cur_fam is not None and cur_fam.is_mesh_lattice:
            from pylcss.cae.design_studio.topology_optimization.geometry.lattice_mesh import MESH_EDGE_CELL

            mesh_row = QtWidgets.QHBoxLayout()
            mesh_edit = text_edit("infill_mesh_lattice_file", "Automatic: tetrahedra of the part")
            mesh_browse = QtWidgets.QPushButton("Browse…")

            def choose_mesh_file():
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Volume mesh for the lattice", mesh_edit.text(),
                    "Volume meshes (*.msh *.inp *.vtu *.vtk *.med *.mesh *.xdmf);;All files (*)",
                )
                if path:
                    mesh_edit.setText(path)
                    update("infill_mesh_lattice_file", path)

            mesh_browse.clicked.connect(choose_mesh_file)
            mesh_row.addWidget(mesh_edit, 1)
            mesh_row.addWidget(mesh_browse)
            grading_form.addRow("Lattice mesh", mesh_row)
            if str(node.get_property("infill_mesh_lattice_file") or "").strip():
                strut_cells = [(MESH_EDGE_CELL, MESH_EDGE_CELL)] + [
                    (FAMILIES[k].display_name, f"{FAMILIES[k].display_name} in each hexahedron")
                    for k in STRUT_FAMILIES
                ]
                grading_form.addRow("Struts", combo("infill_mesh_lattice_cell", strut_cells))
        self.props_layout.addWidget(grading_group)

        advanced = QtWidgets.QGroupBox("Advanced")
        advanced_form = QtWidgets.QFormLayout(advanced)
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_fit import (
            LATTICE_QUALITY_LABELS,
        )

        advanced_form.addRow("Grid resolution", combo(
            "infill_build_quality", list(LATTICE_QUALITY_LABELS.items()),
        ))
        if manual:
            advanced_form.addRow(checkbox("infill_allow_pitch_coarsening", "Allow larger cells"))
        advanced_form.addRow(checkbox("repair_lattice_connections", "Join trimmed fragments", needs_refresh=False))
        advanced_form.addRow(checkbox("infill_effective_stiffness", "Report effective stiffness", needs_refresh=False))
        advanced_form.addRow(checkbox("infill_surface_remesh", "Remesh surface evenly", needs_refresh=False))
        advanced_form.addRow("Build direction", combo("infill_build_direction", [(d, d) for d in ("+Z", "+X", "+Y", "-Z", "-X", "-Y")]))
        advanced_form.addRow("Overhang limit", number("infill_overhang_limit_deg", 10., 80., 1, 5., " °"))
        self.props_layout.addWidget(advanced)
        refresh()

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

        ext_map = {"STEP": ".step", "STL": ".stl", "3MF": ".3mf", "INP": ".inp", "FSTEP": ".step"}
        req_ext = ext_map.get(fmt, ".step")

        # If user did not specify an absolute path, prompt with file chooser
        if prompt or not path or not os.path.isabs(path):
            filters = {
                "STEP": "STEP Files (*.step *.stp)",
                "STL": "STL Files (*.stl)",
                "3MF": "3MF Files (*.3mf)",
                "INP": "CalculiX beam/shell mesh (*.inp)",
                "FSTEP": "Faceted STEP solid (*.step *.stp)",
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
        elif fmt in {"INP", "FSTEP"}:
            self._execute_export_infill(node, path, fmt)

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

    def _execute_export_infill(self, node, export_path: str, fmt: str):
        """Write the infill's beam/shell CalculiX mesh (INP) or its faceted STEP solid (FSTEP)."""
        result = getattr(node, "_last_result", None)
        if not isinstance(result, dict):
            QtWidgets.QMessageBox.warning(self, "No Result", "Run the study first before exporting.")
            return
        active_worker = getattr(self, "_topopt_mesh_export_worker", None)
        if active_worker is not None and active_worker.isRunning():
            self._show_status_message("An export is already running.")
            return
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_infill_fea import (
            faceted_step_unavailable_reason,
            infill_fea_unavailable_reason,
        )

        reason = infill_fea_unavailable_reason(result) if fmt == "INP" else faceted_step_unavailable_reason(result)
        if reason:
            QtWidgets.QMessageBox.information(
                self, "No Beam or Shell Model" if fmt == "INP" else "No Faceted STEP", reason)
            return

        node.set_property("cad_export_filename", export_path)
        worker = TopOptMeshExportWorker(export_path, topology_result=result, export_format=fmt.lower(), parent=self)
        self._topopt_mesh_export_worker = worker

        def _update_window_actions():
            win = self._status_window()
            upd = getattr(win, "_update_actions", None)
            if callable(upd):
                upd()

        def _finish(details):
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            if fmt == "FSTEP":
                note = (f"Reduced from {int(details.get('source_faces', 0)):,} triangles; surface moved by up to "
                        f"{float(details.get('deviation_mm') or 0.0):.3g} mm, volume "
                        f"{100.0 * float(details.get('volume_change') or 0.0):+.2f} %."
                        if details.get("decimated") else "")
                self._show_status_message(
                    f"Exported a faceted STEP solid of {int(details.get('faces', 0)):,} triangles to "
                    f"{details['path']}. {note}", tooltip=note)
                return
            kind = "B32R beams" if details.get("kind") == "beam" else "S3 shells"
            notes = [f"Mesh only: define *MATERIAL, NAME={details.get('material_name', 'LATTICE')} "
                     "and the analysis steps, then *INCLUDE the file."]
            if details.get("dropped_fragments"):
                notes.append(f"{details['dropped_fragments']} disconnected fragment(s) dropped "
                             f"({100.0 * float(details.get('dropped_share') or 0.0):.2g} % of the model).")
            if details.get("beam_volume_ratio"):
                notes.append(f"Beam volume pi r^2 L is {float(details['beam_volume_ratio']):.2f}x the solid: "
                             "members overlap at the joints.")
            if details.get("kind") == "shell" and details.get("sliver_share"):
                notes.append(f"{100.0 * float(details['sliver_share']):.2g} % of the triangles have an angle under 15 deg.")
            message = " ".join(notes)
            self._show_status_message(
                f"Exported {int(details.get('elements', 0)):,} {kind} to {details['path']}. {message}",
                tooltip=message,
            )

        def _fail(message):
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            QtWidgets.QMessageBox.critical(self, "Export Error", message)

        def _cancelled():
            self._topopt_mesh_export_worker = None
            _update_window_actions()
            self._show_status_message("Export cancelled.")

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.export_finished.connect(_finish, queued)
        worker.export_error.connect(_fail, queued)
        worker.export_cancelled.connect(_cancelled, queued)
        worker.finished.connect(worker.deleteLater)
        self._show_status_message("Building the beam/shell model..." if fmt == "INP"
                                  else "Building the faceted STEP solid...")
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

