# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Relative densities that change over the part."""

from __future__ import annotations

import math

import numpy as np

from .lattice_grid import LatticeGrid, coarse_axes, open_grid, resample
from .point_field import PointField
from .spatial_formula import evaluate_formula, position_variables

#: The names are stored in study files.
GRADING_MODES: tuple[str, ...] = (
    "Uniform", "Linear X", "Linear Y", "Linear Z", "Radial",
    "Surface Distance", "Attractor", "Formula", "Field File",
)
#: Percentiles of the values of a field file that get the lowest and the highest density, so that a
#: few points with a very high stress do not take all the material.
_FIELD_PERCENTILES = 5.0, 98.0


def parse_attractors(text: str) -> list[tuple[float, float, float, float]]:
    """Read ``x, y, z, radius`` in mm; points are separated by ``;`` or new lines."""
    points = []
    for item in filter(None, map(str.strip, text.replace("\n", ";").split(";"))):
        try:
            x, y, z, radius = (float(word) for word in item.replace(",", " ").split())
        except ValueError as exc:
            raise ValueError(f"The point {item!r} needs four numbers: x, y, z and a radius.") from exc
        if not all(map(math.isfinite, (x, y, z, radius))) or radius <= 0.0:
            raise ValueError(f"The point {item!r} needs a positive radius.")
        points.append((x, y, z, radius))
    if not points:
        raise ValueError("Enter at least one point with x, y, z and a radius.")
    return points


def _field_share(design, grid: LatticeGrid) -> np.ndarray:
    """Share of the density range from a field file, between 0 and 1."""
    field = PointField.read(design.grading_field_path, grid.lower, grid.upper)
    values = -field.values if design.grading_field_invert else field.values
    low, high = np.percentile(values, _FIELD_PERCENTILES)
    shares = np.clip((values - low) / (high - low), 0.0, 1.0) if high > low else np.full(len(values), 0.5)
    # The density of a cell needs only a few values per cell.
    axes = coarse_axes(grid.lower, grid.upper, 0.25 * design.cell_size_voxels, 96)
    return resample(PointField(field.points, shares).at(*open_grid(axes)), axes, grid.axes)


def graded_density(design, grid: LatticeGrid, depth: np.ndarray) -> np.ndarray:
    """Relative density at every sample. ``depth`` is the distance below the surface of the part."""
    low, high = design.grading_min_density, design.grading_max_density
    mode = design.grading_mode
    x, y, z = open_grid(grid.axes)
    center = 0.5 * (grid.lower + grid.upper)
    if mode in {"Linear X", "Linear Y", "Linear Z"}:
        axis = "XYZ".index(mode[-1])
        share = ((x, y, z)[axis] - float(grid.lower[axis])) / float(grid.upper[axis] - grid.lower[axis])
    elif mode == "Radial":
        share = np.hypot(x - float(center[0]), y - float(center[1])) / math.hypot(*(grid.upper - center)[:2])
    elif mode == "Surface Distance":
        share = 1.0 - depth / max(float(depth.max()), 1e-6)
    elif mode == "Attractor":
        share = np.zeros(grid.shape, dtype=np.float32)
        for *point, radius in parse_attractors(design.grading_attractors):
            bells = [np.exp(-0.5 * ((axis - value) / radius) ** 2) for axis, value in zip((x, y, z), point)]
            np.maximum(share, bells[0] * bells[1] * bells[2], out=share)
    elif mode in {"Field File", "FEA Field"}:  # the second name is from older study files
        share = _field_share(design, grid)
    elif mode == "Formula":
        if not design.grading_formula.strip():
            raise ValueError("Enter a formula for the relative density.")
        variables = position_variables(x, y, z, grid.lower, grid.upper)
        values = evaluate_formula(design.grading_formula, {**variables, "d": np.maximum(depth, 0.0)})
        values = np.broadcast_to(np.asarray(values, dtype=np.float32), grid.shape)
        if not np.isfinite(values[depth > 0.0]).all():
            raise ValueError("The formula has no value for a part of the body.")
        return np.clip(np.nan_to_num(values, nan=low), min(low, high), max(low, high))
    else:
        raise ValueError(f"Unknown density grading: {mode!r}.")
    values = low + (high - low) * np.clip(share, 0.0, 1.0)
    return np.broadcast_to(np.asarray(values, dtype=np.float32), grid.shape)


__all__ = ["GRADING_MODES", "graded_density", "parse_attractors"]
