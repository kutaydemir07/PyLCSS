# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The page with the design criteria of a generative study."""

from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from pylcss.cae.design_studio.topology_optimization.integration.execution_setup import topology_length_scale
from pylcss.cae.design_studio.topology_optimization.integration.geometry_mapping import mesh_bounds
from pylcss.cae.studies.generative_design.bodies import design_part, parts_with_role
from pylcss.cae.studies.generative_design.exploration import design_mesh, designs_at_once
from pylcss.cae.studies.generative_design.plan import design_list, plan_issues
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.study_items import PRESERVED
from pylcss.cae.user_interface.study.page_base import Page
from pylcss.cae.user_interface.topology.non_design import NonDesignRegions
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.theme_manager import set_look
from pylcss.user_interface.common.ui_kit import Notice

from .layout import criteria_layout
from .values import count_text


class CriteriaPage(Page):
    """What the designs have to achieve, how they are made, and how many there will be."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Design criteria"))
        self.settings = self.study.solver
        self.plan_note = QtWidgets.QLabel()
        self.plan_note.setWordWrap(True)
        set_look(self.plan_note, strong=True)
        self.body.addWidget(self.plan_note)
        self.problem = Notice()
        self.body.addWidget(self.problem)
        self.criteria = self.form(self.settings, criteria_layout(self.study))
        self.criteria.changed.connect(self._changed)
        self.material_notice = Notice()
        self.material_notice.linkActivated.connect(
            lambda _link: workbench._select(("part", design_part(self.study))))
        self.criteria.section(tr("Goal")).body_layout.addWidget(self.material_notice)
        self.mesh_note = QtWidgets.QLabel()
        self.mesh_note.setWordWrap(True)
        self.criteria.section(tr("Mesh")).body_layout.addWidget(self.mesh_note)
        self.regions = NonDesignRegions(workbench, self._layer_thickness)
        self.regions.changed.connect(lambda: workbench.mark_dirty("solver"))
        self.body.addWidget(self.regions)
        self._solver_issue = self.study.solver_issue()
        self._show_notes()

    def _changed(self, _name: str, _value) -> None:
        self.workbench.mark_dirty("solver")
        self._show_notes()

    def geometry_shown(self) -> None:
        self._show_notes()
        self.workbench.non_design_preview.show_layers()

    # -- notes --------------------------------------------------------------------------------
    def _show_notes(self) -> None:
        strength = design_part(self.study).material.get_property("yield_strength")
        self.material_notice.setVisible(self.settings.minimizes_mass and not strength)
        self.material_notice.setText(
            tr("The stress limit needs a yield strength.") + f" <a href='material'>{tr('Open the material')}</a>")
        text, problem, mesh = "", "", None
        try:
            mesh = self._mesh_plan()
            if mesh is not None:
                text = tr("{count:,} elements of {edge:.3g} mm", count=mesh.elements, edge=mesh.pitch)
                problem = self._mesh_problem(mesh)
        except ValueError as exc:
            problem = tr_message(exc)
        self.mesh_note.setText("\n".join(filter(None, (text, problem))))
        self.mesh_note.setVisible(bool(self.mesh_note.text()))
        set_look(self.mesh_note, tone="warning" if problem else "")
        self._show_plan(mesh)

    def _show_plan(self, mesh) -> None:
        try:
            designs = design_list(self.study)
        except StudyError as exc:
            self.plan_note.clear()
            self.problem.show_lines([tr_message(exc)])
            return
        count = len(designs)
        text = count_text(count)
        if mesh is not None and count > 1:
            text += "  ·  " + tr("{count} in parallel", count=designs_at_once(self.settings, mesh.shape, count))
        checks = count * max(1, len(self.study.load_cases))
        if checks > count:
            text += "\n" + tr("{count} load case checks", count=checks)
        self.plan_note.setText(text)
        issues = ([self._solver_issue] if self._solver_issue else []) + list(plan_issues(self.study))
        self.problem.show_lines([tr_message(issue.removeprefix("Optimization: ")) for issue in issues])

    def _mesh_problem(self, mesh) -> str:
        member = topology_length_scale(self.settings, mesh)
        if mesh.resource_error():
            return tr_message(mesh.resource_error())
        if member.raised_to_mesh:
            return tr("The minimum member size becomes {size:.3g} mm, which is three elements.",
                      size=member.minimum_solid_size)
        return tr("The free memory allows no finer mesh.") if mesh.limited_by_memory else ""

    def _mesh_plan(self):
        """The mesh of these settings, or None before the bodies are built."""
        solids = [design_part(self.study), *parts_with_role(self.study, PRESERVED)]
        corners = [mesh_bounds(self.workbench._cached_shape(part)) for part in solids]
        if any(corner is None for corner in corners):
            return None
        lower, upper = zip(*corners)
        return design_mesh(self.settings, (np.min(lower, axis=0), np.max(upper, axis=0)))

    def _layer_thickness(self) -> float:
        """Two elements, because a thinner layer can fall between their centers."""
        mesh = self._mesh_plan()
        return 1.0 if mesh is None else float(f"{2 * mesh.pitch:.2g}")


__all__ = ["CriteriaPage"]
