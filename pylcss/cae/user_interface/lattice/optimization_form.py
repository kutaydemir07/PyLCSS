# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Settings of a lattice optimization: the unit cell before the run, and the sizes to generate after it."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import topology_source
from pylcss.cae.design_studio.topology_optimization.integration.lattice_sampling import LATTICE_QUALITY_LABELS
from pylcss.cae.design_studio.topology_optimization.manufacturing.lattice_families import family_for
from pylcss.cae.design_studio.topology_optimization.manufacturing.structures import ManufacturingStructureOptions
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.forms import Field, SettingsForm
from pylcss.cae.user_interface.study.page_base import show_rows, value_rows
from pylcss.translation import tr

from .cell_view import CellView
from .results import built_design_rows, geometry_rows


def cell_layout() -> list[Field]:
    """The settings that the optimization uses."""
    return [
        Field("lattice_type", tr("Unit cell")),
        Field("lattice_min_density", tr("Minimum relative density (%)"), minimum=0.01, maximum=0.95, scale=100.0,
              tooltip=tr("Lowest relative density of a cell. The optimization can also leave regions empty.")),
        Field("lattice_max_density", tr("Maximum relative density (%)"), minimum=0.01, maximum=0.95, scale=100.0,
              tooltip=tr("Regions that need more material become solid.")),
    ]


def generation_layout(*, struts: bool) -> list[Field]:
    """The settings that only the generated geometry uses."""
    return [
        Field("lattice_cell_size_mm", tr("Cell size (mm)"), minimum=0.0, special_zero=tr("Automatic"),
              tooltip=tr("Automatic puts several cells through the thickness of the part and keeps the minimum "
                         "thickness of the walls or struts.")),
        Field("lattice_min_thickness_mm", tr("Minimum strut diameter (mm)") if struts
              else tr("Minimum wall thickness (mm)"), minimum=0.0, special_zero=tr("Automatic"),
              tooltip=tr("Reached in the cells with the lowest density.")),
        Field("lattice_skin_thickness_mm", tr("Skin thickness (mm)"), minimum=0.0, special_zero=tr("None"),
              tooltip=tr("Solid layer inside the outer surface.")),
        Field("lattice_quality", tr("Resolution"), labels=LATTICE_QUALITY_LABELS,
              tooltip=tr("A finer resolution takes more time and memory.")),
    ]


class OptimizedCellForm(QtWidgets.QWidget):
    """The unit cell of the optimization with its picture."""

    changed = QtCore.Signal(str, object)

    def __init__(self, settings, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.view = CellView()
        self.form = SettingsForm(settings, cell_layout())
        self.form.changed.connect(self._changed)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        layout.addWidget(self.form)
        self._show_cell()

    def _changed(self, name: str, value) -> None:
        self._show_cell()
        self.changed.emit(name, value)

    def _show_cell(self) -> None:
        """Draw the cell with a density in the middle of the range."""
        family = family_for(self.settings.get_property("lattice_type"))
        limits = [self.settings.get_property(f"lattice_{name}_density") for name in ("min", "max")]
        self.view.show_cell(None if family is None else ManufacturingStructureOptions(
            mode=family.key, cell_size_voxels=1.0, member_thickness_voxels=0.0, variable_density=False,
            target_relative_density=0.5 * sum(limits)))


class LatticeGenerationForm(SectionPanel):
    """Section of the results page that generates the lattice, as often as needed."""

    changed = QtCore.Signal(str, object)

    def __init__(self, settings, result: Mapping, parent: QtWidgets.QWidget | None = None):
        super().__init__(tr("Lattice geometry"), parent=parent)
        optimized = topology_source(result).get("lattice_optimization") or {}
        family = family_for(optimized.get("family") or settings.get_property("lattice_type"))
        self.form = SettingsForm(settings, generation_layout(struts=family is not None and family.has_struts))
        self.form.changed.connect(self.changed)
        self.generate = QtWidgets.QPushButton(tr("Generate lattice"))
        self.body_layout.addWidget(self.form)
        self.body_layout.addWidget(self.generate)
        self._rows = value_rows(self)

    def show_result(self, result: Mapping) -> None:
        """The generated lattice; no rows before."""
        show_rows(self._rows, geometry_rows(result) + built_design_rows(result))


__all__ = ["LatticeGenerationForm", "OptimizedCellForm", "cell_layout", "generation_layout"]
