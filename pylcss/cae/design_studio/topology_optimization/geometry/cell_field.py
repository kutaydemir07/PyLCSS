# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What all types of cells have in common when they are sampled on a grid."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .cell_coordinates import CellLayout, cell_layout
from .lattice_grid import LatticeGrid


class CellField:
    """The cells of one definition (with its lengths in mm) on one sampling grid.

    ``values`` tells how far each sample is from the middle of its wall or strut, in mm. The
    material is where it is below half the wall or strut thickness. ``depth`` is the distance of the
    samples below the surface of the part, or ``None`` if the cells fill the whole box.
    """

    def __init__(self, design, grid: LatticeGrid, depth: np.ndarray | None = None):
        self.design, self.grid, self.depth = design, grid, depth
        #: Details of random and graded cells for the results
        self.report: dict = {}

    @cached_property
    def layout(self) -> CellLayout:
        layout = cell_layout(self.design, self.grid.lower, self.grid.upper)
        if layout.report:
            self.report["cell_size_grading"] = {"mode": self.design.cell_size_grading_mode, **layout.report}
        return layout

    @property
    def values(self) -> np.ndarray:
        raise NotImplementedError

    def half_thickness(self, density) -> np.ndarray:
        """Half the thickness in mm for a relative density, one value or a field.

        ``None`` asks for the thinnest walls or struts that may be built.
        """
        raise NotImplementedError

    def distance(self) -> np.ndarray:
        """Distance to the middle of the walls. A network has ``values`` that are negative inside."""
        return self.values

    def level(self, half_thickness) -> np.ndarray:
        """Level field in mm: positive inside the material."""
        return np.broadcast_to(np.asarray(half_thickness - self.distance(), dtype=np.float32), self.grid.shape).copy()


__all__ = ["CellField"]
