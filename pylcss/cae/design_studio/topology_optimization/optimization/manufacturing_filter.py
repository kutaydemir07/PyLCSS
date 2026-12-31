# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Shapes that a 3D printer can build without supports or that a mill can reach.

Both filters turn the filtered densities into the densities of the part that comes out of the machine:

* A printer cannot build material with nothing below it. The density of a voxel is limited to the largest one
  that supports it from the layers below, as in Langelaar, "An additive manufacturing filter for topology
  optimization of print-ready designs", Struct. Multidisc. Optim. 55, 2017.
* A mill cannot take away what its tool does not reach. For every tool direction, the tool stands at a position
  only if nothing is in the way of the tool or of the wider head above it. A voxel stays solid when no position
  of any direction clears it, as in Langelaar, "Topology optimization for multi-axis machining", Comput. Methods
  Appl. Mech. Eng. 351, 2019.

The papers use smooth maxima and minima. Here they are exact, and the filter remembers which voxel gave every
value. The derivative goes to this voxel. So the filter maps a design of zeros and ones to one of zeros and ones,
and a threshold gives the same shape before and after it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, prange

from .problem import SIDES
from .pymoto_runtime import import_pymoto

pym = import_pymoto()

# The owner of a value that no voxel gives: the empty space around the part, or the build plate
_NOBODY = -1
_ROUNDING = 1e-9
# Two passes are nearly always enough.
_MOST_PASSES = 6


@dataclass(frozen=True)
class Printing:
    """Layers that grow along *direction*."""

    direction: str = "+Z"
    # Smallest angle in degrees between a surface and the build plate that needs no support
    angle: float = 45.0

    def __post_init__(self) -> None:
        if self.direction not in SIDES:
            raise ValueError(f"The build direction must be one of {', '.join(SIDES)}.")
        if not 30.0 <= self.angle <= 70.0:
            raise ValueError("The overhang angle must lie between 30 and 70 degrees.")


@dataclass(frozen=True)
class Milling:
    """Milling with a flat tool from several sides; "+Z" is a tool that comes from above."""

    directions: tuple[str, ...] = ("+Z",)
    diameter: float = 10.0
    # Length of the tool below the head, and diameter of the head
    length: float = 60.0
    head_diameter: float = 50.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "directions", tuple(dict.fromkeys(self.directions)))
        if not self.directions or any(side not in SIDES for side in self.directions):
            raise ValueError(f"The tool directions must be some of {', '.join(SIDES)}.")
        for value, name in ((self.diameter, "tool diameter"), (self.length, "tool length"),
                            (self.head_diameter, "head diameter")):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"The {name} must be greater than zero.")
        if self.head_diameter < self.diameter:
            raise ValueError("The head diameter cannot be smaller than the tool diameter.")


Manufacturing = Printing | Milling


# -- the largest value under a disk ---------------------------------------------------------
def _half_widths(radius: float, spacing: tuple[float, float]) -> np.ndarray:
    """The rows of a disk on the grid: how many voxels it reaches to each side of its middle column."""
    count = int((radius + _ROUNDING) / spacing[0])
    offsets = spacing[0] * np.arange(-count, count + 1)
    return ((np.sqrt(np.maximum(radius**2 - offsets**2, 0.0)) + _ROUNDING) / spacing[1]).astype(np.int64)


@njit(cache=True, parallel=True)
def _largest_under_disk(values, owners, widths, margin, result, result_owners):
    """The largest value under a disk around each place, and its owner.

    *result* has *margin* more places on every side than *values*, or fewer if it is negative. Outside of
    *values* there is nothing. The value in the middle wins a tie.
    """
    layers, rows, columns = values.shape
    reach = len(widths) // 2
    levels = 1
    while (1 << levels) <= 2 * widths[reach] + 1:
        levels += 1
    for layer in prange(layers):
        # place[k][a, b] is where the largest of the 2**k values from (a, b) on along the row is.
        place = np.empty((levels, rows, columns), dtype=np.int32)
        for a in range(rows):
            for b in range(columns):
                place[0, a, b] = b
            for level in range(1, levels):
                half = 1 << (level - 1)
                for b in range(columns):
                    first = place[level - 1, a, b]
                    place[level, a, b] = first
                    if b + half < columns:
                        second = place[level - 1, a, b + half]
                        if values[layer, a, second] > values[layer, a, first]:
                            place[level, a, b] = second
        for a in range(result.shape[1]):
            for b in range(result.shape[2]):
                row, column = a - margin, b - margin
                best, owner = 0.0, _NOBODY
                if 0 <= row < rows and 0 <= column < columns:
                    best, owner = values[layer, row, column], owners[layer, row, column]
                for step in range(-reach, reach + 1):
                    other = row + step
                    if other < 0 or other >= rows:
                        continue
                    start = max(column - widths[step + reach], 0)
                    stop = min(column + widths[step + reach], columns - 1)
                    if start > stop:
                        continue
                    level = 0
                    while (1 << (level + 1)) <= stop - start + 1:
                        level += 1
                    for found in (place[level, other, start], place[level, other, stop + 1 - (1 << level)]):
                        if values[layer, other, found] > best:
                            best, owner = values[layer, other, found], owners[layer, other, found]
                result[layer, a, b], result_owners[layer, a, b] = best, owner


def _under_disk(values: np.ndarray, owners: np.ndarray, widths: np.ndarray, margin: int) -> tuple[np.ndarray, np.ndarray]:
    shape = (values.shape[0], values.shape[1] + 2 * margin, values.shape[2] + 2 * margin)
    result, result_owners = np.empty(shape), np.empty(shape, dtype=np.int64)
    _largest_under_disk(values, owners, widths, margin, result, result_owners)
    return result, result_owners


# -- printing ---------------------------------------------------------------------------------
def _supporting_voxels(angle: float, height: float, spacing: tuple[float, float]) -> np.ndarray:
    """The voxels below that can hold a voxel, as offsets [layers down, row, column].

    A layer reaches ``height / tan(angle)`` beyond the one below. At a steep angle this is less than a voxel,
    so the offset to the next column comes from a layer further down.
    """
    reach = height / math.tan(math.radians(angle))
    offsets, seen = [(1, 0, 0)], {(0, 0)}
    layers = max(1, math.ceil(min(spacing) / reach - _ROUNDING))
    for down in range(1, layers + 1):
        radius = down * reach + _ROUNDING
        rows, columns = (int(radius / size) for size in spacing)
        for a in range(-rows, rows + 1):
            for b in range(-columns, columns + 1):
                if (a, b) not in seen and math.hypot(a * spacing[0], b * spacing[1]) <= radius:
                    offsets.append((down, a, b))
                    seen.add((a, b))
    return np.array(offsets, dtype=np.int64)


@njit(cache=True, parallel=True)
def _limit_to_supported(values, owners, kept, offsets):
    """Lower every value to the largest one that supports it. The first layer lies on the build plate."""
    layers, rows, columns = values.shape
    for layer in range(1, layers):
        for a in prange(rows):
            for b in range(columns):
                if kept[layer, a, b]:
                    continue
                best, owner = 0.0, _NOBODY
                for index in range(len(offsets)):
                    down, row, column = offsets[index, 0], a + offsets[index, 1], b + offsets[index, 2]
                    if down > layer or row < 0 or row >= rows or column < 0 or column >= columns:
                        continue
                    if values[layer - down, row, column] > best:
                        best, owner = values[layer - down, row, column], owners[layer - down, row, column]
                if best < values[layer, a, b]:
                    values[layer, a, b], owners[layer, a, b] = best, owner


# -- milling ----------------------------------------------------------------------------------
@njit(cache=True, parallel=True)
def _largest_above(values, owners):
    """The largest value between the tool side, which is the first layer, and every voxel."""
    layers, rows, columns = values.shape
    for a in prange(rows):
        for layer in range(1, layers):
            for b in range(columns):
                if values[layer - 1, a, b] > values[layer, a, b]:
                    values[layer, a, b], owners[layer, a, b] = values[layer - 1, a, b], owners[layer - 1, a, b]


def _left_by_tool(values: np.ndarray, owners: np.ndarray, tool: Milling, height: float,
                  spacing: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """What a tool from the side of the first layer leaves."""
    values, owners = values.copy(), owners.copy()
    _largest_above(values, owners)
    disk = _half_widths(0.5 * tool.diameter, spacing)
    margin = max(len(disk) // 2, int(disk.max()))
    # What is in the way of the tool at every position, also beside the part
    blocked, by = _under_disk(values, owners, disk, margin)
    below_head = int((tool.length + _ROUNDING) / height)
    if below_head < len(values):
        head = _half_widths(0.5 * tool.head_diameter, spacing)
        hit, hit_by = _under_disk(values[: len(values) - below_head], owners[: len(values) - below_head], head, margin)
        deeper = hit > blocked[below_head:]
        blocked[below_head:][deeper], by[below_head:][deeper] = hit[deeper], hit_by[deeper]
    # The position that is blocked least among all that cover the voxel
    left, left_by = _under_disk(-blocked, by, disk, -margin) if margin else (-blocked, by)
    return -left, left_by


# -- both ---------------------------------------------------------------------------------------
class ManufacturingFilter(pym.Module):
    """Densities of the part as it comes out of the machine."""

    def __init__(self, elements: np.ndarray, method: Manufacturing, part: np.ndarray, kept: np.ndarray,
                 edges: tuple[float, float, float]) -> None:
        super().__init__()
        self.elements, self.method, self.part, self.kept, self.edges = elements, method, part, kept, edges

    def __call__(self, density: Any) -> np.ndarray:
        density = np.asarray(density, dtype=float)
        grid, owners = made_by(self.method, density[self.elements], self.part, self.kept, self.edges)
        self._owners = owners.ravel()
        result = density.copy()
        result[self.elements[self.part]] = grid[self.part]
        return result

    def _sensitivity(self, derivative: Any) -> list[np.ndarray]:
        derivative = np.asarray(derivative, dtype=float)
        weights = np.where(self.part, derivative[self.elements], 0.0).ravel()
        given = self._owners != _NOBODY
        gradient = np.bincount(self._owners[given], weights=weights[given], minlength=weights.size)
        result = np.empty_like(derivative)
        result[self.elements] = np.where(self.part, gradient.reshape(self.part.shape), derivative[self.elements])
        return [result]


def _turned(values: np.ndarray, side: str, *, from_side: bool) -> np.ndarray:
    """A view with the layers along *side* first, from that side on or toward it."""
    turned = np.moveaxis(values, "XYZ".index(side[-1]), 0)
    return turned[::-1] if (side[0] == "+") == from_side else turned


def made_by(method: Manufacturing, values: np.ndarray, part: np.ndarray, kept: np.ndarray,
            edges: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The grid [ix, iy, iz] that comes out of the machine, and the flat index of the voxel behind every value.

    *kept* marks the material that has to stay as it is.
    """
    start = np.where(part, values, 0.0)
    owners = np.where(part, np.arange(part.size).reshape(part.shape), _NOBODY)
    used = tuple(slice(int(found.min()), int(found.max()) + 1) for found in np.nonzero(part))
    if isinstance(method, Printing):
        axis = "XYZ".index(method.direction[-1])
        spacing = tuple(edge for place, edge in enumerate(edges) if place != axis)
        layers = [np.ascontiguousarray(_turned(array[used], method.direction, from_side=False))
                  for array in (start, owners, kept)]
        _limit_to_supported(*layers, _supporting_voxels(method.angle, edges[axis], spacing))
        for array, layer in zip((start, owners), layers):
            _turned(array[used], method.direction, from_side=False)[...] = layer
        return start, owners
    # Material that no tool reaches can be in the way of a head, so what is left is checked again.
    for _ in range(_MOST_PASSES):
        left, owners = _milled(method, start, owners, part, kept, edges, used)
        if np.array_equal(left, start):
            break
        start = left
    return left, owners


def _milled(tool: Milling, start: np.ndarray, index: np.ndarray, part: np.ndarray, kept: np.ndarray,
            edges: tuple[float, float, float], used: tuple[slice, ...]) -> tuple[np.ndarray, np.ndarray]:
    """What the tools leave when *start* is in their way. *index* holds the owners of its values."""
    result, owners = np.full_like(start, np.inf), index.copy()
    for side in tool.directions:
        axis = "XYZ".index(side[-1])
        spacing = tuple(edge for place, edge in enumerate(edges) if place != axis)
        left, left_by = _left_by_tool(
            np.ascontiguousarray(_turned(start[used], side, from_side=True)),
            np.ascontiguousarray(_turned(index[used], side, from_side=True)), tool, edges[axis], spacing)
        best, best_by = (_turned(array[used], side, from_side=True) for array in (result, owners))
        less = left < best
        best[less], best_by[less] = left[less], left_by[less]
    # The voxel itself explains its value when no other one changed it.
    same = (part & (result <= start)) | kept
    owners[same] = index[same]
    result[kept] = start[kept]
    return np.where(part, result, 0.0), owners


def wrong_voxels(method: Manufacturing, solid: np.ndarray, part: np.ndarray, edges: tuple[float, float, float]) -> np.ndarray:
    """The voxels of a finished design that the machine cannot make: unsupported ones, or empty ones out of reach."""
    nothing_kept = np.zeros_like(solid)
    made, _owners = made_by(method, (solid & part).astype(float), part, nothing_kept, edges)
    return part & ((made > 0.5) != (solid & part))
