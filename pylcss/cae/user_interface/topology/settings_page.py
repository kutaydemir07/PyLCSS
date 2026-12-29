# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The Optimization page of a topology optimization."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.integration.execution_setup import (
    plan_topology_voxel_mesh,
    topology_length_scale,
)
from pylcss.cae.design_studio.topology_optimization.integration.geometry_mapping import mesh_bounds
from pylcss.cae.user_interface.lattice.optimization_form import OptimizedCellForm
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.forms import SettingsForm
from pylcss.cae.user_interface.study.page_base import Page
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.theme_manager import set_look
from pylcss.user_interface.common.ui_kit import Notice

from .layout import is_solid, limits_stress, topology_layout
from .non_design import NonDesignRegions

# Settings that a lattice optimization does not have, with the value that turns them off.
_SOLID_ONLY = {"design_goal": "Lightweight Stiffness", "stress_constraint": False, "draw_direction": "None"}


class TopologyPage(Page):
    """Goal, regions, manufacturing and mesh of the optimization."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Optimization"))
        self.settings = self.study.solver
        goal, *others = topology_layout(self.study)
        self.goal = self._section_form(goal)
        self.material_notice = Notice()
        self.material_notice.linkActivated.connect(lambda _link: workbench._select(("part", self.study.part())))
        self.goal.section(goal.title).body_layout.addWidget(self.material_notice)
        if not is_solid(self.settings):
            cell = SectionPanel(tr("Unit cell"))
            cell_form = OptimizedCellForm(self.settings)
            cell_form.changed.connect(self._changed)
            cell.body_layout.addWidget(cell_form)
            self.body.addWidget(cell)
        regions = NonDesignRegions(workbench, self._layer_thickness)
        regions.changed.connect(lambda: workbench.mark_dirty("solver"))
        self.body.addWidget(regions)
        self.other = self._section_form(*others)
        self.mesh_note = QtWidgets.QLabel()
        self.mesh_note.setWordWrap(True)
        self.other.section(tr("Mesh")).body_layout.addWidget(self.mesh_note)
        self._show_notes()

    def _section_form(self, *sections) -> SettingsForm:
        form = self.form(self.settings, sections)
        form.changed.connect(self._changed)
        return form

    def _changed(self, name: str, value) -> None:
        if name == "optimization_type":
            if value == "Lattice":
                for setting, off in _SOLID_ONLY.items():
                    self.settings.set_property(setting, off)
            QtCore.QTimer.singleShot(0, self, self.workbench.refresh_current_page)
        self.workbench.mark_dirty("solver")
        self._show_notes()

    def geometry_shown(self) -> None:
        self._show_notes()
        self.workbench.non_design_preview.show_layers()

    # -- notes -----------------------------------------------------------------------

    def _show_notes(self) -> None:
        strength = self.study.part().material.get_property("yield_strength")
        self.material_notice.setVisible(limits_stress(self.settings) and not strength)
        self.material_notice.setText(
            tr("The stress limit needs a yield strength.") + f" <a href='material'>{tr('Open the material')}</a>")
        self._show_mesh()

    def _mesh_plan(self):
        """The mesh of these settings, or None before the design space is built."""
        bounds = mesh_bounds(self.workbench.design_domain())
        return None if bounds is None else plan_topology_voxel_mesh(self.settings, bounds)

    def _layer_thickness(self) -> float:
        """Two elements, because a thinner layer can fall between their centers."""
        plan = self._mesh_plan()
        return 1.0 if plan is None else float(f"{2 * plan.pitch:.2g}")

    def _show_mesh(self) -> None:
        text, problem = "", ""
        try:
            plan = self._mesh_plan()
            if plan is not None:
                text = tr("{count:,} elements of {edge:.3g} mm", count=plan.elements, edge=plan.pitch)
                member = topology_length_scale(self.settings, plan)
                if plan.resource_error():
                    problem = tr_message(plan.resource_error())
                elif member.raised_to_mesh:
                    problem = tr("The minimum member size becomes {size:.3g} mm, which is three elements.",
                                 size=member.minimum_solid_size)
                elif plan.limited_by_memory:
                    problem = tr("The free memory allows no finer mesh.")
        except ValueError as exc:
            problem = tr_message(exc)
        self.mesh_note.setText("\n".join(filter(None, (text, problem))))
        self.mesh_note.setVisible(bool(self.mesh_note.text()))
        set_look(self.mesh_note, tone="warning" if problem else "")
