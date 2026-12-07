# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Optimization settings of a topology or lattice-infill study.

The panel holds the run setup only, as in Inspire and OptiStruct: objective
and material budget, non-design space, manufacturing controls, mesh and the
optimizer settings. The result tools (display, CAD reconstruction, lattice
generation, FEA verification and export) are on the Results page.
"""

from __future__ import annotations

import json
import logging

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import (
    is_topopt_fea_setting,
)
from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
    LATTICE_GEOMETRY_DEFAULTS,
)
from pylcss.cae.user_interface.cad.inspector_controls import InspectorSection
from pylcss.cae.user_interface.cad.inspector_topology import TopologyInspectorMixin

from .forms import Field, SettingsForm
from .labels import PROPERTY_TOOLTIPS

logger = logging.getLogger(__name__)

# Settings whose change keeps the solved density field valid.
_RESULT_NEUTRAL = frozenset({
    "visualization", "cad_export_filename", "cad_export_format",
    "advanced_overrides", "density_cutoff",
    *LATTICE_GEOMETRY_DEFAULTS,
})


class TopOptPanel(TopologyInspectorMixin, QtWidgets.QWidget):
    """Hosts the topology optimization and lattice infill controls of a study."""

    _PROPERTY_TOOLTIPS = PROPERTY_TOOLTIPS

    property_changed = QtCore.Signal(object, str, object, object)
    # The design changed: the solved field no longer matches the settings.
    invalidated = QtCore.Signal()

    def __init__(self, workbench, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._workbench = workbench
        self.current_node = None
        self.property_widgets: dict[str, QtWidgets.QWidget] = {}
        self._active_pick_connections = None
        self._updating_property = False
        self._applying_topopt_defaults = False
        self._topopt_advanced_property_names: set[str] = set()
        self._section_states: dict[str, bool] = {}
        self._non_design_status = None
        self._topopt_mesh_estimate_refresh = None
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)
        self.props_widget = QtWidgets.QWidget(self)
        self.props_layout = QtWidgets.QVBoxLayout(self.props_widget)
        self.layout.addWidget(self.props_widget)

    # -- hosting ----------------------------------------------------------------
    def _get_main_app(self):
        return self._workbench

    def _upstream_nodes_for(self, _node):
        return []

    def display_node(self, node) -> None:
        """Rebuild the panel for the study's optimization settings."""
        try:
            old_page = self.props_widget
            if node is self.current_node and node is not None:
                for section in old_page.findChildren(InspectorSection):
                    key = getattr(section, "_state_key", None) or section.toggle.text()
                    self._section_states[str(key)] = bool(section.toggle.isChecked())
            else:
                self._section_states.clear()
        except RuntimeError:
            return
        self.current_node = node
        self._topopt_mesh_estimate_refresh = None
        self._topopt_advanced_property_names = set()
        self._non_design_status = None
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.setAlignment(QtCore.Qt.AlignTop)
        old_page.hide()
        self.layout.replaceWidget(old_page, page)
        old_page.deleteLater()
        self.props_widget = page
        self.props_layout = layout
        self.property_widgets.clear()
        if node is None:
            return
        page.setUpdatesEnabled(False)
        try:
            if getattr(node, "KIND", "") == "lattice":
                self._build_lattice_infill_ui(node)
            else:
                self._build_topopt_voxel_ui(node)
            self._wrap_groups()
        finally:
            page.setUpdatesEnabled(True)

    def _wrap_groups(self) -> None:
        """Show each property group as a collapsible section, the first ones open."""
        for index in reversed(range(self.props_layout.count())):
            item = self.props_layout.itemAt(index)
            group = item.widget() if item is not None else None
            if not isinstance(group, QtWidgets.QGroupBox):
                continue
            title = str(group.title() or "Settings")
            for form in group.findChildren(QtWidgets.QFormLayout):
                form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
                form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
            for label in group.findChildren(QtWidgets.QLabel):
                if label.wordWrap():
                    label.setMinimumWidth(0)
                    label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            taken = self.props_layout.takeAt(index)
            if taken is None:
                continue
            default_expanded = title in {"Design Intent", "Mesh", "Lattice Geometry", "Unit Cell and Shell"}
            expanded = self._section_states.get(title, default_expanded)
            section = InspectorSection(title, group, expanded, parent=self.props_widget)
            section._state_key = title
            section.toggle.toggled.connect(
                lambda checked, key=title: self._section_states.__setitem__(key, bool(checked))
            )
            self.props_layout.insertWidget(index, section)

    def _build_generic_ui(self, node, *, property_names=None, fields=None) -> None:
        if fields is None:
            names = [name for name in node.properties()["custom"] if property_names is None or name in property_names]
            fields = [Field(name) for name in names]
        form = SettingsForm(node, fields, parent=self.props_widget)
        form.changed.connect(lambda name, value: self._form_changed(name, value))
        self.props_layout.addWidget(form)

    def _form_changed(self, name, value) -> None:
        # The form already stored the value; record it as a user override.
        node = self.current_node
        if node is None:
            return
        self._note_override(name)
        self._after_change(name, None, value)

    # -- edits --------------------------------------------------------------------
    def _note_override(self, name: str) -> None:
        node = self.current_node
        if (
            node is not None
            and node.has_property("advanced_overrides")
            and name in self._topopt_advanced_property_names
            and not self._applying_topopt_defaults
        ):
            overrides = set(json.loads(node.get_property("advanced_overrides") or "[]"))
            overrides.add(name)
            node.set_property("advanced_overrides", json.dumps(sorted(overrides)))

    def _after_change(self, name: str, old, value) -> None:
        node = self.current_node
        if name not in _RESULT_NEUTRAL and not is_topopt_fea_setting(node, name):
            self.invalidated.emit()
        self.property_changed.emit(node, name, old, value)

    def update_property(self, prop_name, value) -> None:
        node = self.current_node
        if node is None or not node.has_property(prop_name):
            return
        self._updating_property = True
        try:
            old = node.get_property(prop_name)
            if old == value:
                return
            node.set_property(prop_name, value)
            self._note_override(prop_name)
            self._after_change(prop_name, old, value)
            if prop_name == "non_design_regions" or prop_name == "non_design_enabled":
                QtCore.QTimer.singleShot(0, lambda n=node: self._workbench._preview_topopt_non_design(n))
        finally:
            self._updating_property = False

    # -- workbench hooks ------------------------------------------------------------
    def _build_and_show_lattice_infill(self, node) -> None:
        self._workbench.run_study()

    def _pick_non_design_faces(self, node, region_index=None) -> None:
        if self._workbench.design_domain() is None:
            self._workbench.build_geometry(
                then=lambda: self._pick_non_design_faces(node, region_index)
                if self.current_node is node else None
            )
            return
        super()._pick_non_design_faces(node, region_index)
