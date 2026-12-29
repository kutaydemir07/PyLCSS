# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Cell sizes that change over the part."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .lattice_grid import open_grid
from .point_field import PointField
from .spatial_formula import evaluate_formula, position_variables

#: The names are stored in study files.
CELL_SIZE_GRADING_MODES: tuple[str, ...] = (
    "Uniform", "Linear X", "Linear Y", "Linear Z", "Radial", "Formula", "Field File",
)
#: Modes that give the size at every point
FIELD_CELL_SIZE_MODES = frozenset({"Formula", "Field File"})

SizeField = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def cell_size_field(design, lower: np.ndarray, upper: np.ndarray) -> SizeField:
    """Return a function of x, y and z for the X size of the cells, in mm."""
    mode = design.cell_size_grading_mode
    if mode == "Radial":
        center = 0.5 * (lower + upper)
        farthest = float(np.linalg.norm(upper - center))
        first, last = design.cell_size_voxels, design.cell_size_end_voxels

        def size(x, y, z):
            radius = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
            return first + (last - first) * np.minimum(radius / farthest, 1.0)
    elif mode == "Formula":
        if not design.cell_size_formula.strip():
            raise ValueError("Enter a formula for the cell size.")

        def size(x, y, z):
            return evaluate_formula(design.cell_size_formula, position_variables(x, y, z, lower, upper))
    else:
        size = PointField.read(design.cell_size_field_path, lower, upper).at

    def checked(x, y, z):
        values = np.broadcast_to(np.asarray(size(x, y, z), dtype=float), np.broadcast_shapes(x.shape, y.shape, z.shape))
        if not np.isfinite(values).all() or values.min() <= 0.0:
            raise ValueError("The cell size must be positive everywhere in the part.")
        return values

    return checked


def smallest_cell(design, lower, upper) -> float:
    """X size of the smallest cell of the part."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if design.cell_size_grading_mode in FIELD_CELL_SIZE_MODES:
        axes = [np.linspace(lower[d], upper[d], 33) for d in range(3)]
        return float(cell_size_field(design, lower, upper)(*open_grid(axes)).min())
    if design.cell_size_grading_mode != "Uniform" and design.cell_size_end_voxels > 0.0:
        return min(design.cell_size_voxels, design.cell_size_end_voxels)
    return design.cell_size_voxels


__all__ = ["CELL_SIZE_GRADING_MODES", "FIELD_CELL_SIZE_MODES", "cell_size_field", "smallest_cell"]
