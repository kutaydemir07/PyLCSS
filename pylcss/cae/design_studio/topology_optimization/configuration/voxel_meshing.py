# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The voxel grid of a topology optimization: element size, number of elements and memory.

The element size is found as in other topology programs: an explicit element size wins; otherwise
the resolution gives the finest cubic grid inside its number of elements, and a minimum member size
below three of its elements makes it finer (Altair Inspire and OptiStruct keep the minimum member
at three elements or more). The numbers of elements are choices of PyLCSS and say nothing about the
accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, prod
from typing import Sequence

import numpy as np
import psutil

from .length_scale import MIN_FEATURE_ELEMENTS

# Largest number of elements of the grid around the part.
VOXEL_MESH_ELEMENT_BUDGETS = {
    "Coarse": 10_000,
    "Medium": 40_000,
    "Fine": 160_000,
    "Very Fine": 640_000,
}
DEFAULT_VOXEL_MESH_QUALITY = "Medium"
# Measured peak memory: 236 MB before the first iteration; then 1.0 to 1.6 kB per element for the
# stiffness, and 4.4 kB with a stress limit and four load cases.
_BYTES_AT_START = 256 * 1024**2
_BYTES_PER_ELEMENT = 5_000
# The automatic element size leaves this share of the free memory to other programs.
_MEMORY_SHARE = 0.5


def available_voxel_memory_bytes() -> int:
    """The memory that is free now."""
    return int(psutil.virtual_memory().available)


def estimated_voxel_memory_bytes(shape: Sequence[int]) -> int:
    """Estimate of the memory that a run needs, on the high side."""
    return _BYTES_AT_START + _BYTES_PER_ELEMENT * prod(shape)


def voxel_mesh_quality(value: object) -> str:
    """Return the current name of a resolution setting, or raise an error."""
    text = str(value or "").replace("_", " ").replace("-", " ").strip()
    if not text:
        return DEFAULT_VOXEL_MESH_QUALITY
    for choice in VOXEL_MESH_ELEMENT_BUDGETS:
        if text.casefold() == choice.casefold():
            return choice
    raise ValueError("The resolution must be Coarse, Medium, Fine or Very Fine.")


def voxel_grid_from_size(span: Sequence[float], size: float) -> tuple[int, int, int]:
    """Return the number of cells, rounded up; the bounds are extended to fit."""
    if not isfinite(size) or size <= 0:
        raise ValueError("The element size must be a positive number.")
    counts = []
    for extent in span:
        ratio = float(extent) / size
        if not isfinite(ratio) or ratio > np.iinfo(np.int32).max:
            raise ValueError("The element size is too small for this design space.")
        count = max(2, ceil(ratio - 1e-12 * max(1.0, ratio)))
        # Two coarser grids of the multigrid solver need a multiple of four.
        alignment = 4 if count >= 4 else 2
        counts.append(alignment * ceil(count / alignment))
    return tuple(counts)


def budget_voxel_size(span: Sequence[float], budget: int) -> float:
    """Find the smallest cubic pitch whose rounded grid fits the budget."""
    longest = float(max(span))
    # The two shorter axes need at least two cells each. These bounds cover
    # both nearly flat CAD and compact bodies without a volume-based guess.
    lower_pitch = longest / (budget // 4)
    upper_pitch = longest / 2
    for _ in range(60):
        candidate = (lower_pitch + upper_pitch) / 2
        if prod(voxel_grid_from_size(span, candidate)) > budget:
            lower_pitch = candidate
        else:
            upper_pitch = candidate
    shape = voxel_grid_from_size(span, upper_pitch)
    # Correct the round-off if the grid is slightly smaller than the part.
    pitch = max(float(extent) / count for extent, count in zip(span, shape))
    if any(count * pitch < float(extent) for extent, count in zip(span, shape)):
        pitch = float(np.nextafter(pitch, np.inf))
    return float(pitch)


@dataclass(frozen=True)
class VoxelMeshPlan:
    """A grid of equal cubes around the part. Nothing is created yet."""

    shape: tuple[int, int, int]
    # Bounds of the grid, and of the part inside it
    bounds: tuple[np.ndarray, np.ndarray]
    source_bounds: tuple[np.ndarray, np.ndarray]
    pitch: float
    available_memory_bytes: int
    # The free memory, and not the resolution, set the element size.
    limited_by_memory: bool = False

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def voxel_edges(self) -> list[float]:
        return ((self.bounds[1] - self.bounds[0]) / np.asarray(self.shape)).tolist()

    def resource_error(self) -> str | None:
        needed = estimated_voxel_memory_bytes(self.shape)
        if needed <= self.available_memory_bytes:
            return None
        return (
            f"The mesh of {self.elements:,} elements needs about {needed / 1024**3:.1f} GB of memory, and "
            f"{self.available_memory_bytes / 1024**3:.1f} GB is free. Increase the element size or the "
            "minimum member size."
        )


def _length(value: object, label: str) -> float:
    number = float(value or 0.0)
    if not isfinite(number) or number < 0:
        raise ValueError(f"The {label} must be a positive number, or 0 for automatic.")
    return number


def voxel_mesh_plan(
    bounds: tuple[Sequence[float], Sequence[float]], quality: object = None,
    *, voxel_size: float = 0, minimum_member_size: float = 0,
    available_memory_bytes: int,
) -> VoxelMeshPlan:
    """The grid of a part with these *bounds*."""
    lower, upper = (np.asarray(value, dtype=float)[:3].copy() for value in bounds)
    span = upper - lower
    if span.shape != (3,) or not np.all(np.isfinite(span)) or np.any(span <= 0):
        raise ValueError("The design space must have a length, a width and a height.")
    size = _length(voxel_size, "element size")
    member = _length(minimum_member_size, "minimum member size")
    limited = False
    if size > 0:
        pitch = size
    else:
        # As in Inspire, the automatic element size follows the resolution and not the minimum
        # member size: a mesh derived from the member would always be the coarsest one.
        budget = VOXEL_MESH_ELEMENT_BUDGETS[voxel_mesh_quality(quality)]
        fitting = max(8, int(_MEMORY_SHARE * available_memory_bytes - _BYTES_AT_START) // _BYTES_PER_ELEMENT)
        limited = fitting < budget
        pitch = budget_voxel_size(span, min(budget, fitting))
        if member > 0:
            pitch = min(pitch, member / MIN_FEATURE_ELEMENTS)
    shape = voxel_grid_from_size(span, pitch)
    # The grid starts at the lower corner of the part and extends beyond its far sides, so that
    # every cell is a cube of the same size.
    grid_bounds = lower, lower + np.asarray(shape) * pitch
    return VoxelMeshPlan(shape, grid_bounds, (lower, upper), pitch, int(available_memory_bytes), limited)
