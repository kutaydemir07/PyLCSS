# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Settings shared by topology optimization and direct lattice infill."""

from pylcss.cae.studies.settings import SettingsBlock

from ..models.study import VoxelBC


class DensityStudySettings(SettingsBlock):
    """Design-domain, non-design and display settings of a density study.

    The runner sets ``inputs["design_domain"]`` (and, for topology
    optimization, ``material``, ``supports`` and ``loads``) before ``run``.
    """

    def declare(self) -> None:
        self.create_property("non_design_enabled", True, widget_type="bool")
        self.create_property("non_design_regions", "[]", widget_type="string")
        self.create_property("density_cutoff", 0.30, widget_type="float")
        self.create_property(
            "visualization",
            "Recovered Surface",
            widget_type="combo",
            items=["CAD", "Recovered Surface", "Density", "Lattice"],
        )
        self.create_property(
            "cad_export_filename", "topology_optimized.step", widget_type="string"
        )
        self.create_property("cad_export_format", "STEP", widget_type="string")

    def _build_bc(self) -> VoxelBC:
        return VoxelBC()
