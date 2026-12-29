# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Cells on triply periodic minimal surfaces, and transitions between two of them."""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from ..manufacturing.cell_geometry import (
    GRADIENT_FLOOR,
    density_for_member,
    even_wall_half_thickness,
    tpms_amplitude,
    tpms_level,
)
from ..manufacturing.lattice_families import family_for
from .cell_field import CellField
from .lattice_grid import open_grid


def second_cell(design):
    """Second cell of a transition between two TPMS cells, or ``None``."""
    name = design.hybrid_second_family.strip()
    if not name or name.lower() == "none":
        return None
    second = family_for(name)
    if second is None or not second.is_tpms:
        raise ValueError(f"The second cell {name!r} is not a TPMS cell.")
    if second.wall_mode != design.family.wall_mode:
        raise ValueError("Combine two sheet TPMS cells or two network TPMS cells.")
    return second


def distance_from_level(values: np.ndarray, spacing) -> np.ndarray:
    """Divide a level-set function by its slope, which gives about the distance to its zero level."""
    square = np.zeros_like(values)
    for axis, step in enumerate(spacing):
        if values.shape[axis] > 1:
            square += np.gradient(values, float(step), axis=axis) ** 2
    slope = np.sqrt(square)
    # The slope is zero at the center lines of the pores.
    lowest = GRADIENT_FLOOR * float(np.median(slope[slope > 1e-12]))
    return values / np.maximum(slope, np.float32(lowest))


class TpmsCells(CellField):
    """Walls around a minimal surface (sheet), or the solid on one side of it (network)."""

    def __init__(self, design, grid, depth=None):
        super().__init__(design, grid, depth)
        self.second = second_cell(design)
        self.is_sheet = design.family.wall_mode == "sheet"
        self.even_walls = design.normalize_tpms_thickness and self.is_sheet
        self.size = design.cell_size_voxels
        #: Length of one unit of the level-set function, in mm
        self.unit = self.size / (2.0 * math.pi)

    @cached_property
    def _amplitude_ratio(self) -> float:
        # Both functions at the same amplitude, so that no wall dominates the transition
        return tpms_amplitude(self.design.family.key) / tpms_amplitude(self.second.key)

    @cached_property
    def _second_share(self) -> np.ndarray:
        """Share of the second cell in the transition, between 0 and 1."""
        design, grid = self.design, self.grid
        axis = design.hybrid_blend_axis
        x, y, z = open_grid(grid.axes, grid.lower)
        span = (grid.upper - grid.lower).tolist()
        if axis == "Surface" and self.depth is not None:
            along = np.maximum(self.depth, 0.0) / max(float(self.depth.max()), 1e-6)
        elif axis == "Radial":
            along = np.hypot(x - 0.5 * span[0], y - 0.5 * span[1]) / (0.5 * math.hypot(span[0], span[1]))
        else:
            direction = "XYZ".find(axis)
            along = (x, y, z)[direction] / span[direction]
        return 1.0 / (1.0 + np.exp(np.clip((0.5 - along) / (0.25 * design.hybrid_transition_width), -40.0, 40.0)))

    def _blend(self, first, second):
        return (1.0 - self._second_share) * first + self._second_share * second

    @cached_property
    def values(self) -> np.ndarray:
        phases = tuple(2.0 * math.pi * value for value in self.layout.coordinates(self.grid.axes))
        values = np.broadcast_to(self.design.family.implicit(*phases), self.grid.shape).astype(np.float32)
        if self.second is not None:
            values = self._blend(values, self._amplitude_ratio * self.second.implicit(*phases)).astype(np.float32)
        if self.even_walls:
            return distance_from_level(values, self.grid.spacing)
        return np.multiply(values, np.float32(self.unit), out=values)

    def distance(self):
        return np.abs(self.values) if self.is_sheet else self.values

    def half_thickness(self, density):
        half = self._half_thickness(self.design.family.key, density)
        if self.second is None:
            return half
        ratio = 1.0 if self.even_walls else self._amplitude_ratio
        return self._blend(half, ratio * self._half_thickness(self.second.key, density)).astype(np.float32)

    def _half_thickness(self, key: str, density):
        thinnest, proportions = self.design.member_thickness_voxels, self.design.proportions
        if self.even_walls:
            half = 0.5 * thinnest
            if density is not None:
                half = np.maximum(half, self.size * even_wall_half_thickness(key, density, proportions))
            return np.asarray(half, dtype=np.float32)
        level = tpms_level(key, density_for_member(key, thinnest / self.size, proportions))
        if density is not None:
            level = np.maximum(level, tpms_level(key, density))
        return np.asarray(level * self.unit, dtype=np.float32)


__all__ = ["TpmsCells", "distance_from_level", "second_cell"]
