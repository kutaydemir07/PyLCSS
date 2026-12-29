# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shaded picture of the unit cell of a lattice, traced through its sampled level field."""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy import ndimage as ndi

from ..manufacturing.structures import ManufacturingStructureOptions
from .lattice_cells import lattice_cells
from .lattice_connectivity import CRUMB_SHARE
from .lattice_grid import LatticeGrid

#: Samples along the longest edge of the shown block.
SAMPLES = 72
#: Cells along each edge of the shown block: a flat pattern or a random structure needs more than one.
CELLS_SHOWN = {"prismatic": 2, "spinodoid": 3, "voronoi": 3}
#: Direction to the viewer and to the lamp; the 3D view opens from the same side.
VIEWER = (1.0, -1.35, 0.95)
LAMP = (0.35, -0.8, 1.1)
AMBIENT = 0.35
#: Loss of light at the back of the block, so that the depth can be seen.
DEPTH_SHADE = 0.45


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _block(design: ManufacturingStructureOptions):
    """Level field of a few cells and the edges of their block in cell sizes. Positive is material."""
    edges = np.asarray(design.proportions) * CELLS_SHOWN.get(design.family.kind, 1)
    counts = np.maximum(np.rint(SAMPLES * edges / edges.max()).astype(int), 8)
    axes = tuple(np.linspace(0.0, edge, count + 1) for edge, count in zip(edges, counts))
    density = design.target_relative_density
    if density >= 1.0:
        return np.ones(counts + 1, dtype=np.float32), edges
    cells = lattice_cells(design, LatticeGrid(axes, np.zeros(3), edges))
    level = np.array(np.broadcast_to(cells.level(cells.half_thickness(density)), counts + 1), dtype=np.float32)
    pieces, _ = ndi.label(level > 0.0)
    sizes = np.bincount(pieces.ravel())
    crumbs = sizes < CRUMB_SHARE * sizes[1:].sum()
    level[crumbs[pieces] & (pieces > 0)] = -1.0
    return level, edges


@njit(cache=True)
def _sample(level, x, y, z):
    """Trilinear value of the field at grid coordinates."""
    i = min(max(int(x), 0), level.shape[0] - 2)
    j = min(max(int(y), 0), level.shape[1] - 2)
    k = min(max(int(z), 0), level.shape[2] - 2)
    u, v, w = x - i, y - j, z - k
    low = ((level[i, j, k] * (1 - u) + level[i + 1, j, k] * u) * (1 - v)
           + (level[i, j + 1, k] * (1 - u) + level[i + 1, j + 1, k] * u) * v)
    high = ((level[i, j, k + 1] * (1 - u) + level[i + 1, j, k + 1] * u) * (1 - v)
            + (level[i, j + 1, k + 1] * (1 - u) + level[i + 1, j + 1, k + 1] * u) * v)
    return low * (1 - w) + high * w


@njit(cache=True, nogil=True)
def _trace(level, edges, right, up, toward, lamp, half_width, pixels):
    """Light of every pixel from 0 to 1, or -1 beside the cell."""
    light = np.full((pixels, pixels), -1.0, dtype=np.float32)
    scale = np.array([(level.shape[d] - 1) / edges[d] for d in range(3)])
    step = 0.5 / scale.max()
    diagonal = math.sqrt((edges**2).sum())
    start, normal, point = np.zeros(3), np.zeros(3), np.zeros(3)
    for row in range(pixels):
        for column in range(pixels):
            across = (2.0 * (column + 0.5) / pixels - 1.0) * half_width
            above = (1.0 - 2.0 * (row + 0.5) / pixels) * half_width
            near, far, face = -1e30, 1e30, 0
            for d in range(3):
                start[d] = 0.5 * edges[d] + across * right[d] + above * up[d] + diagonal * toward[d]
                first, last = (edges[d] - start[d]) / -toward[d], -start[d] / -toward[d]
                if first > last:
                    first, last = last, first
                if first > near:
                    near, face = first, d
                far = min(far, last)
            if far <= near:
                continue
            distance, before, hit = near, -1.0, False
            while distance <= far:
                for d in range(3):
                    point[d] = (start[d] - distance * toward[d]) * scale[d]
                value = _sample(level, point[0], point[1], point[2])
                if value > 0.0:
                    hit = True
                    break
                before = value
                distance += step
            if not hit:
                continue
            if distance == near:  # a wall that the block cuts
                normal[:] = 0.0
                normal[face] = 1.0 if toward[face] > 0.0 else -1.0
            else:
                distance -= step * value / (value - before)
                for d in range(3):
                    point[d] = (start[d] - distance * toward[d]) * scale[d]
                for d in range(3):
                    point[d] += 0.75
                    ahead = _sample(level, point[0], point[1], point[2])
                    point[d] -= 1.5
                    normal[d] = (_sample(level, point[0], point[1], point[2]) - ahead) * scale[d]
                    point[d] += 0.75
                length = math.sqrt((normal**2).sum())
                if length > 0.0:
                    normal /= length
            shade = AMBIENT + (1.0 - AMBIENT) * max((normal * lamp).sum(), 0.0)
            depth = min(max(distance / diagonal - 0.5, 0.0), 1.0)
            light[row, column] = min(shade * (1.0 - DEPTH_SHADE * depth), 1.0)
    return light


def cell_picture(design: ManufacturingStructureOptions, pixels: int) -> np.ndarray:
    """Return the light of a square picture from 0 to 1, with -1 where there is no cell.

    ``design`` needs a cell size of 1 and a target density.
    """
    level, edges = _block(design)
    toward = _unit(VIEWER)
    right = _unit(np.cross((0.0, 0.0, 1.0), toward))
    up = np.cross(toward, right)
    corners = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * edges
    half_width = 1.02 * max(np.abs(corners @ right).max(), np.abs(corners @ up).max())
    return _trace(level, edges, right, up, toward, _unit(LAMP), half_width, pixels)


__all__ = ["cell_picture"]
