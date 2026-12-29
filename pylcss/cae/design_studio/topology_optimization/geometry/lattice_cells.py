# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The cells of a lattice on a sampling grid, for every type of cell."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from ..manufacturing import prismatic_cells, spinodoid
from ..manufacturing.cell_geometry import strut_distance, strut_radius
from .cell_field import CellField
from .lattice_grid import LatticeGrid
from .mesh_lattice import MeshCells
from .tpms_cells import TpmsCells
from .voronoi_foam import VoronoiCells


class StrutCells(CellField):
    """Round struts on the lines of a repeating cell."""

    @cached_property
    def values(self):
        unit = tuple(np.mod(value, 1.0) for value in self.layout.coordinates(self.grid.axes))
        return strut_distance(unit, self.design.mode, self.grid.shape, self.design.proportions) * np.float32(
            self.design.cell_size_voxels)

    def half_thickness(self, density):
        radius = 0.5 * self.design.member_thickness_voxels
        if density is not None:
            radius = np.maximum(radius, self.design.cell_size_voxels
                                * strut_radius(self.design.mode, density, self.design.proportions))
        return np.asarray(radius, dtype=np.float32)


class PrismaticCells(CellField):
    """Walls of a flat pattern that is extruded along one axis."""

    def __init__(self, design, grid, depth=None):
        super().__init__(design, grid, depth)
        self.section = prismatic_cells.SECTION_AXES[design.extrusion_axis]
        self.stretch = tuple(design.proportions[axis] for axis in self.section)

    @cached_property
    def values(self):
        coordinates = self.layout.coordinates(self.grid.axes)
        first, second = (coordinates[axis] for axis in self.section)
        return prismatic_cells.wall_distance(self.design.family.base, first, second, self.stretch
                                             ) * self.design.cell_size_voxels

    def half_thickness(self, density):
        half = 0.5 * self.design.member_thickness_voxels
        if density is not None:
            half = np.maximum(half, self.design.cell_size_voxels
                              * prismatic_cells.half_wall(self.design.family.base, density, self.stretch))
        return np.asarray(half, dtype=np.float32)


class SpinodoidCells(CellField):
    """One side of a random wavy surface."""

    @cached_property
    def values(self):
        design = self.design
        return spinodoid.random_field(
            self.grid.axes, self.grid.lower, design.cell_size_voxels, seed=design.spinodoid_seed,
            half_angles=(design.spinodoid_theta_x, design.spinodoid_theta_y, design.spinodoid_theta_z))

    def half_thickness(self, density):
        size = self.design.cell_size_voxels
        lowest = spinodoid.density_for_chord(self.design.member_thickness_voxels / size)
        return spinodoid.level_for_density(lowest if density is None else np.maximum(density, lowest), size)


_CELLS = {"tpms": TpmsCells, "strut": StrutCells, "prismatic": PrismaticCells, "spinodoid": SpinodoidCells,
          "voronoi": VoronoiCells, "mesh": MeshCells}


def lattice_cells(design, grid: LatticeGrid, depth: np.ndarray | None = None) -> CellField:
    """Return the cells of a definition whose lengths are in mm."""
    return _CELLS[design.family.kind](design, grid, depth)


__all__ = ["lattice_cells"]
