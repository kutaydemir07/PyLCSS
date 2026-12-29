# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings page of a lattice infill."""

from __future__ import annotations

from pylcss.cae.user_interface.study.page_base import Page
from pylcss.cae.user_interface.topology.non_design import NonDesignRegions
from pylcss.translation import tr

from .infill_form import LatticeInfillForm


class LatticeInfillPage(Page):
    """Cells, regions that stay solid and advanced settings."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Lattice infill"))
        self.infill = LatticeInfillForm(self.study.solver)
        self.infill.changed.connect(lambda *_: workbench.mark_dirty("solver"))
        self.body.addWidget(self.infill)
        regions = NonDesignRegions(workbench)
        regions.changed.connect(lambda: workbench.mark_dirty("solver"))
        self.body.addWidget(regions)
        self.body.addWidget(self.infill.advanced())

    def geometry_shown(self) -> None:
        self.infill.show_sizes()
        self.workbench.non_design_preview.show_layers()
