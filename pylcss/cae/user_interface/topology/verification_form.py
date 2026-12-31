# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Settings of the FEA that checks the result geometry."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore

from pylcss.cae.design_studio.topology_optimization.verification.fea_limits import (
    VERIFICATION_DEFAULTS,
    judge_fea,
)
from pylcss.cae.user_interface.lattice.results import is_lattice
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.forms import Field, SettingsForm
from pylcss.translation import tr


def verification_layout(*, lattice: bool, limits: bool = True) -> list[Field]:
    """The fields of the FEA. The *limits* of a generative study are among its design criteria."""
    def converges(settings) -> bool:
        return settings.get_property("fea_quality") == "Mesh Convergence"

    return [
        *([
            Field("validation_yield_safety_factor", tr("Required yield safety factor"), minimum=1.0),
            Field("validation_displacement_limit_mm", tr("Displacement limit (mm)"), minimum=0.0,
                  special_zero=tr("No limit")),
        ] if limits else []),
        Field("fea_quality", tr("Meshes"), labels={
            "Standard": tr("One mesh"), "Mesh Convergence": tr("Until the results converge")},
              tooltip=tr("Up to four meshes, each finer than the one before.")),
        Field("fea_convergence_tolerance", tr("Convergence tolerance (%)"), visible=converges, minimum=0.001,
              maximum=1.0, scale=100.0,
              tooltip=tr("Largest change of compliance and stress from one mesh to the next.")),
        Field("fea_element_order", tr("Element type"), labels={
            "C3D10": tr("Quadratic tetrahedron (Tet10 / C3D10)"), "C3D4": tr("Linear tetrahedron (Tet4 / C3D4)")}),
        Field("fea_element_size_mm", tr("Element size (mm)"), minimum=0.0, special_zero=tr("Automatic")),
        *([] if lattice else [
            Field("fea_min_element_size_mm", tr("Minimum size (mm)"), minimum=0.0, special_zero=tr("None"),
                  tooltip=tr("Smallest element at small edges and curved faces.")),
            Field("fea_mesh_grading", tr("Size grading"), minimum=0.01, maximum=1.0,
                  tooltip=tr("A smaller value gives smoother transitions between small and large elements.")),
        ]),
        Field("fea_max_elements", tr("Maximum elements"), minimum=1, maximum=100_000_000),
    ]


class VerificationForm(SectionPanel):
    """A changed limit judges the finished FEA again; a changed mesh asks for a new one."""

    changed = QtCore.Signal()

    def __init__(self, settings, result: dict[str, Any], *, limits: bool = True) -> None:
        super().__init__(tr("Settings of the FEA"), collapsed=True)
        self._settings = settings
        self.result = result
        self.form = SettingsForm(settings, verification_layout(lattice=is_lattice(result), limits=limits))
        self.form.changed.connect(self._changed)
        self.body_layout.addWidget(self.form)

    def _changed(self, name: str, _value) -> None:
        result = self.result
        if result.get("validation"):
            if name in VERIFICATION_DEFAULTS:
                judge_fea(
                    result, safety_factor=self._settings.get_property("validation_yield_safety_factor"),
                    displacement_limit=self._settings.get_property("validation_displacement_limit_mm"))
            else:
                result["fea_analysis_status"] = "settings_changed"
                judge_fea(result)
        self.changed.emit()


__all__ = ["VerificationForm", "verification_layout"]
