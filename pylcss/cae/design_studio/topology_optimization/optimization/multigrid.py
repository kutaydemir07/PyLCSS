# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Geometric multigrid cycle in single precision, the preconditioner of the elastic solve.

Every coarser grid has half the elements per axis, with the material averaged over the volume.
The cycle only guides conjugate gradients, which work in double precision on the finest grid, so
neither the averaging nor the precision limits the accuracy of the displacements.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .grid_kernels import (
    add_interpolated,
    diagonal_bound,
    free_residual,
    reflection_blocks,
    restrict,
    smooth,
    start_smoothing,
    stiffness_product,
)

# A grid with at most this many elements is solved directly.
COARSEST_ELEMENTS = 216

_CORNERS = np.array([(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)])


def element_matrices(element_size: np.ndarray, constitutive: list[np.ndarray]) -> np.ndarray:
    """Stiffness matrix of a box element for every constitutive tensor (Voigt xx yy zz xy yz zx).

    Two Gauss points per axis integrate it exactly.
    """
    size = np.asarray(element_size, dtype=float)
    signs = 2.0 * _CORNERS - 1.0
    matrices = np.zeros((len(constitutive), 24, 24))
    for point in signs / np.sqrt(3.0):
        factors = 0.5 * (1.0 + signs * point)
        dx, dy, dz = (
            signs[:, axis] / size[axis] * np.prod(np.delete(factors, axis, axis=1), axis=1)
            for axis in range(3))
        strain = np.zeros((6, 24))
        strain[0, 0::3], strain[1, 1::3], strain[2, 2::3] = dx, dy, dz
        strain[3, 0::3], strain[3, 1::3] = dy, dx
        strain[4, 1::3], strain[4, 2::3] = dz, dy
        strain[5, 0::3], strain[5, 2::3] = dz, dx
        for matrix, tensor in zip(matrices, constitutive):
            matrix += np.prod(size) / 8.0 * strain.T @ tensor @ strain
    return matrices


def _chebyshev_weights(lowest: float, highest: float) -> tuple[np.float32, np.float32, np.float32]:
    """First step, momentum and second step of a Chebyshev iteration of degree two."""
    centre, half = 0.5 * (highest + lowest), 0.5 * (highest - lowest)
    ratio = half / centre
    momentum = 1.0 / (2.0 / ratio - ratio)
    return np.float32(1.0 / centre), np.float32(momentum * ratio), np.float32(2.0 * momentum / half)


# The smoother damps the upper nine tenths of the spectrum and the coarser grids the rest.
_FIRST, _MOMENTUM, _SECOND = _chebyshev_weights(0.1, 1.0)


class Grid:
    """One grid of the multigrid cycle, with its supports and the next coarser grid."""

    def __init__(self, shape: tuple[int, int, int], element_size: np.ndarray,
                 constitutive: list[np.ndarray], fixed: np.ndarray,
                 coarsest_elements: int = COARSEST_ELEMENTS) -> None:
        self.shape = tuple(int(count) for count in shape)
        self.element_size = np.asarray(element_size, dtype=float)
        self.nodes = int(np.prod(np.add(self.shape, 1)))
        self.elements = int(np.prod(self.shape))
        self.matrices = element_matrices(self.element_size, constitutive)
        self.blocks = reflection_blocks(self.matrices, _CORNERS)
        self.fixed = np.asarray(fixed, dtype=bool)
        self._free = (~self.fixed).astype(np.float32)
        self.coarser: Grid | None = None
        self._single_blocks = self.blocks.astype(np.float32)
        self._solution, self._step, self._product, self._residual = np.zeros(
            (4, 3 * self.nodes), dtype=np.float32)
        if self.elements <= coarsest_elements:
            self._direct = CoarsestSolver(self.shape, self.matrices, self.fixed)
        else:
            coarse = tuple(max(1, (count + 1) // 2) for count in self.shape)
            self._average = [_average(fine, new) for fine, new in zip(self.shape, coarse)]
            self._interpolation = _interpolation(self.shape, coarse)
            self.coarser = Grid(
                coarse, self.element_size * self.shape / np.asarray(coarse), constitutive,
                _coarse_supports(self.fixed, self.shape, coarse), coarsest_elements)
            self._load = np.zeros(3 * self.coarser.nodes, dtype=np.float32)

    def update(self, scales: np.ndarray) -> None:
        """Use the material [term, element]."""
        self.scales = scales
        self._single_scales = scales.astype(np.float32)
        bound = diagonal_bound(self.shape, self.blocks, scales)
        if np.any(bound[~self.fixed] <= 0.0):
            raise ValueError("The stiffness of the elements must be positive.")
        # The stiffness matrix times this scaling has no eigenvalue above one, for every density
        # field, so the smoother converges. It is zero at the supports, which then stay at rest.
        self.scaling = np.where(self.fixed, 0.0, 1.0 / np.where(self.fixed, 1.0, bound))
        self._single_scaling = self.scaling.astype(np.float32)
        if self.coarser is None:
            self._direct.update(scales)
            return
        fields = scales.reshape(len(scales), *self.shape[::-1])
        for axis, average in zip((3, 2, 1), self._average):
            fields = np.moveaxis(np.tensordot(fields, average, axes=(axis, 1)), -1, axis)
        self.coarser.update(np.ascontiguousarray(fields.reshape(len(scales), -1)))

    def cycle(self, load: np.ndarray) -> np.ndarray:
        """Approximate displacements of a load; the array belongs to the grid."""
        if self.coarser is None:
            return self._direct.solve(load)
        shape, coarse = self.shape, self.coarser.shape
        scaling, solution, step = self._single_scaling, self._solution, self._step
        start_smoothing(_FIRST, scaling, load, step, solution)
        smooth(_MOMENTUM, _SECOND, scaling, load, self._multiply(solution), step, solution)
        free_residual(self._free, load, self._multiply(solution), self._residual)
        left, fraction, nodes, weights = self._interpolation
        restrict(coarse, shape, nodes, weights, self._residual, self._load)
        add_interpolated(coarse, shape, left, fraction, self._free, self.coarser.cycle(self._load), solution)
        smooth(np.float32(0.0), _FIRST, scaling, load, self._multiply(solution), step, solution)
        smooth(_MOMENTUM, _SECOND, scaling, load, self._multiply(solution), step, solution)
        return solution

    def _multiply(self, vector: np.ndarray) -> np.ndarray:
        stiffness_product(self.shape, self._single_blocks, self._single_scales, vector, self._product)
        return self._product


class CoarsestSolver:
    """Direct solve of the coarsest grid with a banded Cholesky factor."""

    def __init__(self, shape: tuple[int, int, int], matrices: np.ndarray, fixed: np.ndarray) -> None:
        # The band is narrowest with the longest axis as the slowest index.
        counts, axes = np.add(shape, 1), np.argsort(shape, kind="stable")
        strides = np.empty(3, dtype=int)
        strides[axes] = np.cumprod([1, *counts[axes][:2]])
        nodes = np.stack(np.unravel_index(np.arange(np.prod(counts)), counts, order="F"), axis=1)
        self._order = (3 * (nodes @ strides) + np.arange(3)[:, None]).ravel()
        elements = np.stack(np.unravel_index(np.arange(np.prod(shape)), shape, order="F"), axis=1)
        corners = (elements[:, None] + _CORNERS) @ strides
        rows = (3 * corners[:, :, None] + np.arange(3)).reshape(-1, 24)
        row, column = np.repeat(rows, 24, axis=1), np.tile(rows, 24)
        free = np.empty(3 * len(nodes), dtype=bool)
        free[self._order] = ~fixed
        self._used = np.flatnonzero((row >= column) & free[row] & free[column])
        row, column = row.ravel()[self._used], column.ravel()[self._used]
        self._shape = (int(np.max(row - column, initial=0)) + 1, 3 * len(nodes))
        self._place = (row - column) * self._shape[1] + column
        self._fixed = ~free
        self._matrices = matrices.reshape(len(matrices), -1)

    def update(self, scales: np.ndarray) -> None:
        values = (scales.T @ self._matrices).ravel()[self._used]
        band = np.bincount(self._place, values, minlength=self._shape[0] * self._shape[1])
        band = band.reshape(self._shape)
        # Coarsening can merge the supports into too few nodes to hold the grid. The added term
        # affects only the preconditioner.
        band[0] += 1e-9 * band[0].max()
        band[0, self._fixed] = 1.0
        self._factor = cholesky_banded(band, lower=True, check_finite=False).astype(np.float32)

    def solve(self, load: np.ndarray) -> np.ndarray:
        ordered = np.empty(load.size, dtype=np.float32)
        ordered[self._order] = load
        ordered[self._fixed] = 0.0
        return cho_solve_banded((self._factor, True), ordered, check_finite=False)[self._order]


def _average(fine: int, coarse: int) -> np.ndarray:
    """Share of every fine element in the length of every coarse element along one axis."""
    edges = np.linspace(0.0, fine, coarse + 1)
    low = np.arange(fine)
    overlap = np.minimum(edges[1:, None], low + 1) - np.maximum(edges[:-1, None], low)
    return np.maximum(overlap, 0.0) * coarse / fine


def _interpolation(fine: tuple[int, ...], coarse: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """Linear interpolation per axis: the left coarse node and the fraction of every fine node, and
    the same as the fine nodes and weights of every coarse node.
    """
    left = np.zeros((3, max(fine) + 1), dtype=np.int64)
    fraction = np.zeros((3, max(fine) + 1), dtype=np.float32)
    nodes = np.zeros((3, max(coarse) + 1, 4), dtype=np.int64)
    weights = np.zeros((3, max(coarse) + 1, 4), dtype=np.float32)
    for axis, (old, new) in enumerate(zip(fine, coarse)):
        position = np.arange(old + 1) * new / old
        start = np.minimum(position.astype(int), new - 1)
        left[axis, :old + 1], fraction[axis, :old + 1] = start, position - start
        for node in range(new + 1):
            share = 1.0 - np.abs(position - node)
            near = np.flatnonzero(share > 0.0)
            nodes[axis, node, :len(near)], weights[axis, node, :len(near)] = near, share[near]
    return left, fraction, nodes, weights


def _coarse_supports(fixed: np.ndarray, fine: tuple[int, ...], coarse: tuple[int, ...]) -> np.ndarray:
    """Fix the nearest coarse node of every fixed fine node."""
    component, node = np.nonzero(fixed.reshape(3, -1))
    line, plane = fine[0] + 1, (fine[0] + 1) * (fine[1] + 1)
    position = np.stack([node % line, node % plane // line, node // plane])
    near = np.rint(position * np.reshape(coarse, (3, 1)) / np.reshape(fine, (3, 1))).astype(int)
    result = np.zeros((3, int(np.prod(np.add(coarse, 1)))), dtype=bool)
    result[component, near[0] + (coarse[0] + 1) * (near[1] + (coarse[1] + 1) * near[2])] = True
    return result.ravel()
