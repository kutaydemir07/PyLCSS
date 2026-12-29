# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Zones of an optimized lattice on the voxels of the optimization: graded cells and solid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.lattice_boundary import geometry_triangle_mesh
from ..geometry.triangle_distance import TriangleDistance
from ..manufacturing.lattice_families import HOMOGENIZED_FAMILIES, LatticeFamily, family_for


@dataclass(frozen=True)
class LatticeZones:
    """The optimized design, one value per voxel."""

    family: LatticeFamily
    minimum_density: float
    maximum_density: float
    bounds: tuple[np.ndarray, np.ndarray]
    #: Relative density of the cells
    density: np.ndarray
    #: Voxels inside the optimized body
    body: np.ndarray
    #: Voxels of the non-design regions
    preserved: np.ndarray
    #: Voxels that are built solid because their cells would be too dense
    dense: np.ndarray

    @property
    def solid(self) -> np.ndarray:
        return self.preserved | self.dense

    @property
    def graded_density(self) -> np.ndarray:
        """Density that is built: void 0, cells between their limits, solid 1."""
        graded = np.where(self.body, np.clip(self.density, self.minimum_density, self.maximum_density), 0.0)
        graded[self.solid] = 1.0
        return graded


def _voxels_inside(geometry, shape, bounds) -> np.ndarray:
    """Voxels whose centers lie inside a closed body."""
    lower, upper = bounds
    spacing = (upper - lower) / np.asarray(shape)
    axes = tuple(lower[d] + (np.arange(shape[d]) + 0.5) * spacing[d] for d in range(3))
    mesh = geometry_triangle_mesh(geometry, max(0.1, 0.35 * float(np.min(spacing))))
    return TriangleDistance(mesh.vertices, mesh.faces).on_grid(axes) > 0.0


def _bounds(source: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    saved = source.get("bounds") or {}
    lower, upper = (np.asarray(saved.get(name), dtype=float) for name in ("min", "max"))
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError("The lattice result has no valid bounds. Run the optimization again.")
    return lower, upper


def _region_voxels(source: dict[str, Any], name: str, shape) -> np.ndarray:
    saved = source.get(name)
    if saved is None:
        return np.zeros(shape, dtype=bool)
    if np.shape(saved) != shape:
        raise ValueError("The non-design regions of the result have another voxel mesh. Run the optimization again.")
    return np.array(saved, dtype=bool)


def lattice_zones(source: dict[str, Any], body) -> LatticeZones:
    """Read the zones from the result of a lattice optimization and its finished ``body``."""
    lattice = source.get("lattice_optimization")
    if not isinstance(lattice, dict):
        raise ValueError("Run the optimization with the type Lattice before you generate cells.")
    family = family_for(str(lattice.get("family") or ""))
    if family is None or family.key not in HOMOGENIZED_FAMILIES:
        raise ValueError("The lattice result has no known cell type.")
    minimum = float(lattice.get("minimum_density", np.nan))
    maximum = float(lattice.get("maximum_density", np.nan))
    if not 0.0 < minimum < maximum < 1.0:
        raise ValueError("The lattice result has no valid density limits.")
    if source.get("lattice_cell_density") is None:
        raise ValueError("This result has no cell densities. Run the optimization again.")
    density = np.asarray(source["lattice_cell_density"], dtype=float)
    if density.ndim != 3 or not np.isfinite(density).all():
        raise ValueError("The cell densities of the result are not valid. Run the optimization again.")
    bounds = _bounds(source)
    preserved = _region_voxels(source, "passive_solid_mask", density.shape)
    inside = _voxels_inside(body, density.shape, bounds) | preserved
    # Older results were built solid from the maximum density on.
    dense = inside & ~preserved & (density > float(lattice.get("solid_density", maximum)))
    if not np.any(inside & ~preserved & ~dense):
        raise ValueError("The optimized design has no cells between the minimum and maximum density. Lower the "
                         "minimum density or raise the maximum density and run the optimization again.")
    return LatticeZones(family, minimum, maximum, bounds, density, inside, preserved, dense)


__all__ = ["LatticeZones", "lattice_zones"]
