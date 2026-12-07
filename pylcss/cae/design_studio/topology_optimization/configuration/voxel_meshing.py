# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Element size, resolution presets, cubic-grid plans and resource estimates.

The element size is resolved the way commercial density codes size their
design-space mesh: an explicit element size wins; otherwise a requested
minimum member size sets the element size to a third of it (Altair Inspire
and OptiStruct keep the minimum member at three elements or more); otherwise
the resolution preset picks the finest cubic grid inside its element budget.
Preset budgets are PyLCSS policy, not standardized accuracy guarantees.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from math import ceil, isfinite, prod
import os
from typing import Sequence

import numpy as np

# Whole bounding-grid element budgets; every voxel has the same cubic pitch.
VOXEL_MESH_ELEMENT_BUDGETS = {
    "Coarse": 10_000,
    "Medium": 40_000,
    "Fine": 160_000,
    "Very Fine": 640_000,
}
DEFAULT_VOXEL_MESH_QUALITY = "Medium"
DEFAULT_MAX_VOXEL_ELEMENTS = 1_000_000
# Voxel count at which automatic execution switches from assembled sparse
# direct solves to the compiled matrix-free multigrid solver.
MATRIX_FREE_THRESHOLD_ELEMENTS = 4096
ASSEMBLED_VOXEL_BYTES_PER_ELEMENT = 65_536
MATRIX_FREE_VOXEL_BYTES_PER_ELEMENT = 16_384
# With at least two cells per axis, nodes/elements is at most (3/2)**3.
# Automatic resolution budgets above 4,096 voxels run matrix-free single-branch
# SIMP/lattice optimization, so budget against the matrix-free working set.
AUTOMATIC_VOXEL_BYTES_PER_ELEMENT = MATRIX_FREE_VOXEL_BYTES_PER_ELEMENT + 512 * 27 // 8
# Small robust-SIMP RSS probes include about 100 MiB of one-time runtime/import
# overhead beyond the element estimate. Reserve 128 MiB for cold startup.
# This remains a planning allowance, not a factorization-memory guarantee.
VOXEL_SOLVER_STARTUP_BYTES = 128 * 1024**2
# Fewest elements across the minimum member; a coarser automatic mesh is
# refined to it.
ELEMENTS_PER_MINIMUM_MEMBER = 3


if os.name == "nt":
    class _WindowsMemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *(
                (name, ctypes.c_ulonglong)
                for name in (
                    "total_physical",
                    "available_physical",
                    "total_page",
                    "available_page",
                    "total_virtual",
                    "available_virtual",
                    "extended",
                )
            ),
        ]


def available_voxel_memory_bytes() -> int | None:
    """Read available RAM without requiring an optional monitoring package."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        if os.name == "nt":
            try:
                status = _WindowsMemoryStatus()
                status.length = ctypes.sizeof(status)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    return int(status.available_physical)
            except Exception:
                pass
        elif hasattr(os, "sysconf"):
            try:
                pages = os.sysconf("SC_AVPHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                if pages > 0 and page_size > 0:
                    return int(pages * page_size)
            except (ValueError, OSError):
                pass
    return None


def estimated_voxel_memory_bytes(shape: Sequence[int]) -> int:
    """Conservative planning allowance, not a measured allocation guarantee."""
    elements = prod(shape)
    nodes = prod(count + 1 for count in shape)
    bytes_per_element = (
        MATRIX_FREE_VOXEL_BYTES_PER_ELEMENT
        if elements >= MATRIX_FREE_THRESHOLD_ELEMENTS
        else ASSEMBLED_VOXEL_BYTES_PER_ELEMENT
    )
    return VOXEL_SOLVER_STARTUP_BYTES + bytes_per_element * elements + 512 * nodes


def voxel_mesh_quality(value: object) -> str:
    """Normalize saved/API choices; reject unrecognized mesh requests."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_VOXEL_MESH_QUALITY
    if not isinstance(value, str):
        raise ValueError("Voxel mesh quality must be Coarse, Medium, Fine, or Very Fine.")
    normalized = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
    for choice in VOXEL_MESH_ELEMENT_BUDGETS:
        if normalized == choice.lower():
            return choice
    raise ValueError("Voxel mesh quality must be Coarse, Medium, Fine, or Very Fine.")


def voxel_element_limit(value: object) -> int:
    """Return the separate configurable safeguard; zero disables it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Maximum voxel elements must be a non-negative integer (0 is unlimited).")
    try:
        number = float(DEFAULT_MAX_VOXEL_ELEMENTS if value is None else value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Maximum voxel elements must be a non-negative integer (0 is unlimited).") from exc
    if not isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError("Maximum voxel elements must be a non-negative integer (0 is unlimited).")
    return int(number)


def voxel_grid_from_size(span: Sequence[float], size: float) -> tuple[int, int, int]:
    """Round grid counts up; the caller pads bounds to keep the exact pitch."""
    if isinstance(size, (bool, np.bool_)) or not isfinite(size) or size <= 0:
        raise ValueError("Voxel size must be finite and positive.")
    counts = []
    for extent in span:
        ratio = float(extent) / size
        if not isfinite(ratio) or ratio > np.iinfo(np.int32).max:
            raise ValueError("Voxel size is too small for the supported grid index range.")
        if ratio <= 0:
            raise ValueError("Voxel meshing needs three finite, positive domain extents.")
        count = max(2, ceil(ratio - 1e-12 * max(1.0, ratio)))
        alignment = 4 if count >= 4 else 2
        counts.append(alignment * ceil(count / alignment))
    if len(counts) != 3:
        raise ValueError("Voxel meshing needs three domain extents.")
    return tuple(counts)


def budget_voxel_size(span: Sequence[float], budget: int) -> float:
    """Find the smallest cubic pitch whose rounded grid fits the budget."""
    if isinstance(budget, (bool, np.bool_)) or budget < 8:
        raise ValueError("Automatic voxel meshing needs a budget of at least 8 elements.")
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
    # Undo rounding tolerance at the boundary only when IEEE division rounded
    # below the domain extent, so exact pitches remain exact.
    pitch = max(float(extent) / count for extent, count in zip(span, shape))
    if any(count * pitch < float(extent) for extent, count in zip(span, shape)):
        pitch = float(np.nextafter(pitch, np.inf))
    return float(pitch)


@dataclass(frozen=True)
class VoxelMeshPlan:
    shape: tuple[int, int, int]
    bounds: tuple[np.ndarray, np.ndarray]
    source_bounds: tuple[np.ndarray, np.ndarray]
    pitch: float | None
    quality: str
    mode: str
    element_limit: int
    preset_element_budget: int | None = None
    automatic_element_budget: int | None = None
    resource_limited: bool = False
    memory_fraction: float = 0.5

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def voxel_edges(self) -> list[float]:
        return ((self.bounds[1] - self.bounds[0]) / np.asarray(self.shape)).tolist()

    @property
    def estimated_memory_bytes(self) -> int:
        # Planning allowance for assembled 3-D stiffness/filter operators,
        # assembly buffers, solver vectors and sensitivities. Not a measured
        # allocation or a guarantee for sparse direct-factorization fill-in.
        return estimated_voxel_memory_bytes(self.shape)

    def resource_error(self) -> str | None:
        if self.element_limit and self.elements > self.element_limit:
            return (
                f"Requested voxel mesh needs {self.elements:,} elements; the configured "
                f"maximum is {self.element_limit:,}. Increase Maximum Elements, the "
                "element size or the minimum member size. The requested size was preserved."
            )
        return None


def voxel_mesh_plan(
    bounds: tuple[Sequence[float], Sequence[float]], quality: object = None,
    *, voxel_size: float = 0, minimum_member_size: float = 0,
    max_elements: object = None,
    available_memory_bytes: int | None = None,
    memory_fraction: float | None = 0.5,
) -> VoxelMeshPlan:
    """Plan counts, padding and resources without allocating or voxelizing."""
    lower, upper = (np.asarray(value, dtype=float)[:3].copy() for value in bounds)
    span = upper - lower
    quality = voxel_mesh_quality(quality)
    limit = voxel_element_limit(max_elements)
    if isinstance(memory_fraction, (bool, np.bool_)):
        raise ValueError("Available RAM allocation must be greater than 0 and at most 1.")
    fraction = float(0.5 if memory_fraction is None else memory_fraction)
    if not isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Available RAM allocation must be greater than 0 and at most 1.")
    sizes = []
    for label, raw in (("Element size", voxel_size), ("Minimum member size", minimum_member_size)):
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"{label} must be finite and non-negative (0 is automatic).")
        value = float(raw or 0.0)
        if not isfinite(value) or value < 0:
            raise ValueError(f"{label} must be finite and non-negative (0 is automatic).")
        sizes.append(value)
    size, member = sizes
    if not np.all(np.isfinite(span)) or np.any(span <= 0) or span.shape != (3,):
        raise ValueError("Voxel meshing needs three finite, positive domain extents.")
    preset_budget = automatic_budget = None
    if size > 0:
        pitch, mode = size, "Element Size"
    else:
        # As in Inspire, the automatic element size follows the Resolution
        # setting, not the minimum member size: deriving the mesh from the
        # member would fix the filter radius (half the member) at 1.5 elements.
        preset_budget = VOXEL_MESH_ELEMENT_BUDGETS[quality]
        budgets = [preset_budget]
        if limit:
            budgets.append(limit)
        if available_memory_bytes is not None:
            allocation = int(int(available_memory_bytes) * fraction) - VOXEL_SOLVER_STARTUP_BYTES
            budgets.append(max(8, max(0, allocation) // AUTOMATIC_VOXEL_BYTES_PER_ELEMENT))
        automatic_budget = min(budgets)
        pitch = budget_voxel_size(span, max(8, automatic_budget))
        mode = "Resolution"
        if member > 0 and member / ELEMENTS_PER_MINIMUM_MEMBER < pitch:
            # The member must span at least three elements (OptiStruct MINDIM):
            # refine a coarser Resolution mesh to it, never coarsen a finer one.
            pitch, mode = member / ELEMENTS_PER_MINIMUM_MEMBER, "Minimum Member Size"
    shape = voxel_grid_from_size(span, pitch)
    # Anchor at the CAD minimum; only extend the far sides. Source
    # geometry defines solids, and every cell has the exact same pitch.
    grid_bounds = lower, lower + np.asarray(shape) * pitch
    return VoxelMeshPlan(shape, grid_bounds, (lower, upper), pitch, quality, mode, limit,
                         preset_budget, automatic_budget,
                         bool(preset_budget is not None and automatic_budget < preset_budget), fraction)
