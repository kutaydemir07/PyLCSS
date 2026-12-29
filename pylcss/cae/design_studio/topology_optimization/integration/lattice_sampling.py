# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose the grid on which the surface of a lattice is sampled."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..manufacturing.cell_geometry import thinnest_member


@dataclass(frozen=True)
class LatticeResolution:
    """Samples of a resolution. With fewer than two samples a wall gets holes."""

    through_wall: float
    through_strut: float
    along_tpms_cell: float
    #: Factor on the ``samples`` of the other cells.
    cell_factor: float


LATTICE_RESOLUTIONS = {
    "Standard": LatticeResolution(2.0, 4.0, 30.0, 1.0),
    "High": LatticeResolution(2.5, 5.0, 40.0, 1.5),
    "Professional": LatticeResolution(3.5, 7.0, 60.0, 2.0),
}
#: Largest grid, and the grid that automatic cells may use; it takes a few seconds.
MOST_SAMPLES = 128_000_000
AUTOMATIC_SAMPLES = 16_000_000
DEFAULT_LATTICE_QUALITY = "Standard"
# Shown names on the Coarse / Medium / Fine / Very Fine scale of the other resolution settings;
# the stored values stay as they are.
LATTICE_QUALITY_LABELS = {"Standard": "Medium", "High": "Fine", "Professional": "Very Fine"}

#: Working memory of a build per sample, and of the program itself.
BYTES_PER_SAMPLE = 80
FIXED_BYTES = 512 * 1024**2


class LatticeSamplingBudgetError(ValueError):
    """The grid for the surface would have too many samples."""


def resolve_lattice_quality(value=None) -> str:
    """Return the stored name of a resolution."""
    text = str(value or DEFAULT_LATTICE_QUALITY).strip().lower()
    for name in LATTICE_RESOLUTIONS:
        if text == name.lower():
            return name
    raise ValueError(f"The resolution must be one of {', '.join(LATTICE_RESOLUTIONS)}.")


def lowest_cell_density(options) -> float:
    """Lowest relative density that the cells of ``options`` can have."""
    if options.variable_density:
        return options.minimum_relative_density
    if options.grading_mode != "Uniform":
        return min(options.grading_min_density, options.grading_max_density)
    return options.target_relative_density


def cell_dimensions(options, bounds) -> tuple[float, float]:
    """Smallest cell edge and thinnest designed wall or strut, in the units of ``options``."""
    from ..geometry.cell_size_field import smallest_cell
    from ..geometry.mesh_lattice import file_lattice_dimensions
    from ..geometry.tpms_cells import second_cell

    density = lowest_cell_density(options)
    if options.family.is_mesh_lattice and options.mesh_lattice_file.strip():
        return file_lattice_dimensions(options, density)
    x, proportions = smallest_cell(options, *bounds), options.proportions
    cells = [family for family in (options.family, second_cell(options)) if family is not None]
    member = min(thinnest_member(family, density, proportions, even_walls=options.normalize_tpms_thickness)
                 for family in cells) if density > 0.0 else 0.0
    return x * min(proportions), max(member * x, options.member_thickness_voxels)


def samples_per_cell(family, member: float, quality: str) -> float:
    """Samples along a cell edge that show the cell and its thinnest ``member``, a fraction of the edge."""
    resolution = LATTICE_RESOLUTIONS[resolve_lattice_quality(quality)]
    through_member = resolution.through_wall if family.has_walls else resolution.through_strut
    along_cell = resolution.along_tpms_cell if family.is_tpms else resolution.cell_factor * family.samples
    return max(along_cell, through_member / member)


def plan_lattice_sampling(span, cell, member, family, quality=DEFAULT_LATTICE_QUALITY, *,
                          most_samples=MOST_SAMPLES, check_resources=True):
    """Return ``(intervals, spacing, report)`` of the sampling grid.

    ``cell`` is the smallest cell edge and ``member`` the thinnest wall or strut, in mm. The grid
    has one more sample outside the part on each side.
    """
    span = np.asarray(span, dtype=float)
    if span.shape != (3,) or not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("Lattice sampling needs finite positive 3D bounds.")
    if not np.isfinite([cell, member]).all() or min(cell, member) <= 0:
        raise ValueError("Lattice sampling needs positive cell size and wall/strut thickness.")
    quality = resolve_lattice_quality(quality)
    edge = float(cell) / samples_per_cell(family, float(member) / float(cell), quality)
    counts = np.maximum(2.0, np.ceil(span / edge)) + 3.0
    required = float(np.prod(counts))
    if not np.isfinite(required) or required > most_samples:
        raise LatticeSamplingBudgetError(
            f"{float(cell):.3g} mm cells with {float(member):.2g} mm walls or struts are too fine for a part of this "
            "size. Use larger cells, a higher relative density or a coarser resolution."
        )
    memory = int(required) * BYTES_PER_SAMPLE + FIXED_BYTES
    if check_resources:
        from ..configuration.voxel_meshing import available_voxel_memory_bytes

        available = available_voxel_memory_bytes()
        if available is not None and memory > 0.65 * available:
            raise ValueError(
                f"The lattice needs about {memory / 1024**3:.1f} GB of memory, and "
                f"{available / 1024**3:.1f} GB is free. Use larger cells or a coarser resolution."
            )
    intervals = counts.astype(np.int64) - 3
    spacing = span / intervals
    return intervals, spacing, {
        "quality": quality,
        "required_grid_samples": int(required),
        "grid_shape": counts.astype(int).tolist(),
        "sampling_spacing_mm": spacing.tolist(),
        "samples_along_cell": float(cell) / float(np.max(spacing)),
        "samples_through_member": float(member) / float(np.max(spacing)),
        "estimated_working_memory_bytes": memory,
    }


def finest_edge(span, budget: int) -> float:
    """Smallest cubic sampling edge whose grid stays within ``budget`` samples."""
    span = np.asarray(span, dtype=float)
    edge = float(np.cbrt(np.prod(span) / budget))
    for _ in range(20):
        counts = np.ceil(span / edge) + 3
        if np.prod(counts) <= budget:
            return edge
        edge *= max(1.002, float(np.cbrt(np.prod(counts) / budget)))
    return edge


__all__ = [
    "DEFAULT_LATTICE_QUALITY",
    "LATTICE_QUALITY_LABELS",
    "LATTICE_RESOLUTIONS",
    "LatticeResolution",
    "LatticeSamplingBudgetError",
    "cell_dimensions",
    "finest_edge",
    "lowest_cell_density",
    "plan_lattice_sampling",
    "resolve_lattice_quality",
    "samples_per_cell",
]
