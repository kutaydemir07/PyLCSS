# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How the cells are laid out in a part: Cartesian, cylindrical or spherical, turned, and graded in size.

A cell coordinate counts cells: it grows by one from one cell to the next. Each layout converts the
samples of a grid to cell coordinates, and cell coordinates to points in mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .cell_size_field import FIELD_CELL_SIZE_MODES, SizeField, cell_size_field
from .lattice_grid import coarse_axes, open_grid, resample


@dataclass(frozen=True)
class CellAxis:
    """Cells along a line whose size changes linearly from ``first`` to ``last`` over ``length``."""

    start: float
    length: float
    first: float
    last: float

    @property
    def slope(self) -> float:
        change = self.last - self.first
        return 0.0 if abs(change) <= 1e-9 * self.first else change / self.length

    def cells(self, position):
        """Number of cells up to a position: the integral of ``ds / size(s)``."""
        along = position - self.start
        if not self.slope:
            return along / self.first
        size = np.maximum(self.first + self.slope * along, 0.25 * min(self.first, self.last))
        return np.log(size / self.first) / self.slope

    def position(self, cells):
        if not self.slope:
            return self.start + cells * self.first
        return self.start + self.first * np.expm1(cells * self.slope) / self.slope


def _rotation(degrees) -> np.ndarray:
    """Turn about the fixed X axis, then the fixed Y axis, then the fixed Z axis."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(angle), math.sin(angle)) for angle in np.radians(degrees).tolist())
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    about_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    about_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return about_z @ about_y @ about_x


class CellLayout:
    """Cells in the box of a part. Turned coordinates start at the center of the box."""

    def __init__(self, design, lower, upper):
        self.design = design
        self.lower, self.upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        self.center = 0.5 * (self.lower + self.upper)
        self.half = 0.5 * (self.upper - self.lower)
        self.rotation = _rotation((design.rotation_x_deg, design.rotation_y_deg, design.rotation_z_deg))
        self.is_turned = not np.allclose(self.rotation, np.eye(3), atol=1e-12)
        signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        self.corners = signs * self.half @ self.rotation
        self.mode = design.cell_size_grading_mode if design.cell_size_end_voxels > 0.0 else "Uniform"
        #: What a result shows about cells of different sizes
        self.report: dict = {}
        if self.mode != "Uniform":
            axis = "XYZ".find(self.mode[-1]) if self.mode.startswith("Linear") else 0
            sizes = design.cell_sizes[axis], design.cell_size_end_voxels
            self.report = {"smallest_cell_mm": min(sizes), "largest_cell_mm": max(sizes)}

    def _straight_axis(self, direction: int, size: float) -> CellAxis:
        """Cells along a turned axis. A graded size reaches its end at the far side of the part."""
        if self.mode != f"Linear {'XYZ'[direction]}":
            return CellAxis(-float(self.half[direction]), 1.0, size, size)
        low, high = float(self.corners[:, direction].min()), float(self.corners[:, direction].max())
        return CellAxis(low, high - low, size, self.design.cell_size_end_voxels)

    def _radial_axis(self, farthest: float) -> CellAxis:
        first = self.design.cell_size_voxels
        last = self.design.cell_size_end_voxels if self.mode == "Radial" else first
        return CellAxis(0.0, farthest, first, last)

    def coordinates(self, axes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell coordinates of the samples, as arrays that broadcast to the grid."""
        local = open_grid(axes, self.center)
        if self.is_turned:
            local = [sum(float(self.rotation[d, i]) * local[d] for d in range(3)) for i in range(3)]
        return self._cells(*local)

    def points(self, cells: np.ndarray) -> np.ndarray:
        """Points in mm of cell coordinates with shape ``(n, 3)``."""
        return self.center + self._positions(cells) @ self.rotation.T

    def exists(self, cells: np.ndarray) -> np.ndarray:
        """Which cell coordinates have a point. There is none before the axis or past a pole."""
        return np.ones(len(cells), dtype=bool)

    def _cells(self, x, y, z):
        raise NotImplementedError

    def _positions(self, cells):
        raise NotImplementedError


class CartesianCells(CellLayout):
    def __init__(self, design, lower, upper):
        super().__init__(design, lower, upper)
        self.axes = [self._straight_axis(d, size) for d, size in enumerate(design.cell_sizes)]

    def _cells(self, x, y, z):
        return tuple(axis.cells(value) for axis, value in zip(self.axes, (x, y, z)))

    def _positions(self, cells):
        return np.column_stack([axis.position(cells[:, d]) for d, axis in enumerate(self.axes)])


class CylindricalCells(CellLayout):
    """Cells along the radius, around the axis and along the axis."""

    def __init__(self, design, lower, upper):
        super().__init__(design, lower, upper)
        self.along = "XYZ".index(design.cylindrical_axis)
        self.across = (self.along + 1) % 3, (self.along + 2) % 3
        if self.mode in {f"Linear {'XYZ'[d]}" for d in self.across}:
            raise ValueError(f"In cylindrical coordinates about {design.cylindrical_axis} the cell size can only "
                             f"change along the radius or along {design.cylindrical_axis}.")
        # A whole number of cells, so that the last one meets the first
        self.around = max(3, int(design.cylindrical_circumferential_cells)) / (2.0 * math.pi)
        self.radial = self._radial_axis(float(np.linalg.norm(self.corners[:, self.across], axis=1).max()))
        self.axial = self._straight_axis(self.along, design.cell_sizes[2])

    def _cells(self, *local):
        first, second = (local[d] for d in self.across)
        return (self.radial.cells(np.hypot(first, second)),
                np.arctan2(second, first) * self.around,
                self.axial.cells(local[self.along]))

    def _positions(self, cells):
        radius = np.maximum(self.radial.position(cells[:, 0]), 0.0)
        angle = cells[:, 1] / self.around
        result = np.empty_like(cells)
        result[:, self.across[0]], result[:, self.across[1]] = radius * np.cos(angle), radius * np.sin(angle)
        result[:, self.along] = self.axial.position(cells[:, 2])
        return result

    def exists(self, cells):
        return cells[:, 0] >= -1e-9


class SphericalCells(CellLayout):
    """Cells along the radius, around the Z axis, and from pole to pole."""

    def __init__(self, design, lower, upper):
        super().__init__(design, lower, upper)
        if self.mode.startswith("Linear"):
            raise ValueError("In spherical coordinates the cell size can only change along the radius.")
        count = max(4, int(design.cylindrical_circumferential_cells))
        self.around, self.poles = count / (2.0 * math.pi), (count // 2) / math.pi
        self.radial = self._radial_axis(float(np.linalg.norm(self.half)))

    def _cells(self, x, y, z):
        radius = np.sqrt(x * x + y * y + z * z)
        polar = np.arccos(np.clip(z / np.maximum(radius, 1e-9), -1.0, 1.0))
        return (self.radial.cells(radius), np.arctan2(y, x) * self.around,
                polar * self.poles)

    def _positions(self, cells):
        radius = np.maximum(self.radial.position(cells[:, 0]), 0.0)
        angle = cells[:, 1] / self.around
        polar = np.clip(cells[:, 2] / self.poles, 0.0, math.pi)
        side = radius * np.sin(polar)
        return np.column_stack((side * np.cos(angle), side * np.sin(angle), radius * np.cos(polar)))

    def exists(self, cells):
        polar = cells[:, 2] / self.poles
        return (cells[:, 0] >= -1e-9) & (polar >= -1e-9) & (polar <= math.pi + 1e-9)


class FittedCells(CellLayout):
    """Cells whose size follows a field ``size(x, y, z)`` as closely as possible.

    The gradient of a cell coordinate should be one over the cell size. No coordinate has that
    gradient everywhere if the size changes across the cells, so this one has the smallest mean
    square error. It solves a Poisson equation with cosine transforms on a coarse grid.
    """

    MOST_NODES = 128

    def __init__(self, design, lower, upper, size: SizeField):
        super().__init__(design, lower, upper)
        smallest = float(size(*open_grid(coarse_axes(self.lower, self.upper, np.inf, 17))).min())
        self.axes = coarse_axes(self.lower, self.upper, 0.25 * smallest, self.MOST_NODES)
        sizes = size(*open_grid(self.axes))
        proportions = design.proportions
        error, wanted = 0.0, 0.0
        self.phases = []
        for cell_axis in range(3):
            rate = 1.0 / (proportions[cell_axis] * sizes)
            target = [float(self.rotation[d, cell_axis]) * rate for d in range(3)]
            phase = self._integrate(target)
            for found, goal in zip(np.gradient(phase, *self.axes), target):
                error, wanted = error + (found - goal) ** 2, wanted + goal**2
            self.phases.append(phase)
        error = np.sqrt(error / wanted)
        self.report = {
            "smallest_cell_mm": float(sizes.min()),
            "largest_cell_mm": float(sizes.max()),
            "cell_size_error_rms": float(np.sqrt(np.mean(error**2))),
            "cell_size_error_max": float(error.max()),
        }

    def _integrate(self, gradient) -> np.ndarray:
        """Return the field whose gradient is closest to ``gradient`` and that is 0 at the center."""
        shape = gradient[0].shape
        source, eigenvalues = np.zeros(shape), np.zeros(shape)
        for d in range(3):
            step = self.axes[d][1] - self.axes[d][0]
            values = np.moveaxis(gradient[d], d, 0)
            flow = np.zeros((shape[d] + 1, *values.shape[1:]))
            flow[1:-1] = 0.5 * (values[1:] + values[:-1])
            source -= np.moveaxis(np.diff(flow, axis=0), 0, d) / step
            wave = (2.0 - 2.0 * np.cos(np.pi * np.arange(shape[d]) / shape[d])) / step**2
            eigenvalues += wave.reshape([-1 if i == d else 1 for i in range(3)])
        eigenvalues[0, 0, 0] = np.inf
        field = idctn(dctn(source, norm="ortho") / eigenvalues, norm="ortho")
        return field - field[tuple(count // 2 for count in shape)]

    def coordinates(self, axes):
        return tuple(resample(phase, self.axes, axes, extrapolate=True) for phase in self.phases)

    def points(self, cells):
        """Solve ``coordinates(point) = cells`` with Newton's method, from the nearest node of the grid."""
        nodes = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape((-1, 3))
        at_nodes = np.stack(self.phases, axis=-1)
        points = nodes[cKDTree(at_nodes.reshape((-1, 3))).query(cells)[1]]
        coordinates = RegularGridInterpolator(self.axes, at_nodes, bounds_error=False, fill_value=None)
        step = min(float(axis[1] - axis[0]) for axis in self.axes)
        shifts = 0.25 * step * np.eye(3)
        for _ in range(60):
            found = coordinates(points)
            missing = cells - found
            if np.abs(missing).max(initial=0.0) < 1e-7:
                break
            slopes = np.stack([(coordinates(points + shift) - found) / (0.25 * step) for shift in shifts], axis=-1)
            move = np.linalg.solve(slopes, missing[:, :, None])[:, :, 0]
            length = np.linalg.norm(move, axis=1, keepdims=True)
            points = points + move * np.minimum(1.0, 2.0 * step / np.maximum(length, 1e-30))
        return points


def cell_layout(design, lower, upper) -> CellLayout:
    """Return the layout of a cell definition whose lengths are in mm."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    mode, system = design.cell_size_grading_mode, design.coordinate_system
    if system == "Cartesian":
        if mode in FIELD_CELL_SIZE_MODES or mode == "Radial" and design.cell_size_end_voxels > 0.0:
            return FittedCells(design, lower, upper, cell_size_field(design, lower, upper))
        return CartesianCells(design, lower, upper)
    if mode in FIELD_CELL_SIZE_MODES:
        raise ValueError(f"A cell size from a formula or a file needs Cartesian coordinates, not {system.lower()} ones.")
    if system == "Cylindrical":
        return CylindricalCells(design, lower, upper)
    if system == "Spherical":
        return SphericalCells(design, lower, upper)
    raise ValueError(f"Unknown coordinate system: {system!r}.")


__all__ = ["CellLayout", "cell_layout"]
