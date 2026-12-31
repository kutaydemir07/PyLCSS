# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The voxels that the optimization may change, and the material left for them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .problem import TopologyOptVoxelProblem
from .pymoto_runtime import PyMotoDomain
from .shape_controls import check_shape_controls, material_behind

# Lowest density of a voxel. It keeps the stiffness and its derivative above zero.
MINIMUM_DENSITY = 1e-3


@dataclass(frozen=True)
class DesignRegion:
    """Masks and volumes in the element order of pyMOTO."""

    # Voxels of the part
    part: np.ndarray
    # Voxels of the part that are not prescribed
    active: np.ndarray
    # Densities of the prescribed voxels: 1 in non-design material, the lowest density outside
    prescribed: np.ndarray
    # Mean density of the active voxels at the volume limit
    active_fraction: float
    # Sum of the densities of the part at the volume limit
    part_target: float
    # Smallest volume fraction that the non-design material allows
    minimum_fraction: float

    @property
    def fraction_limit(self) -> float:
        """The volume limit as a fraction of the part."""
        return min(1.0, self.part_target / np.count_nonzero(self.part))

    @property
    def prescribed_fraction(self) -> float:
        """Non-design material as a fraction of the part."""
        return float(np.sum(self.prescribed[self.part & ~self.active]) / np.count_nonzero(self.part))

    def clamp(self, density: np.ndarray) -> np.ndarray:
        """A copy of the densities with the prescribed values."""
        return np.where(self.active, density, self.prescribed)


def design_region(domain: PyMotoDomain, problem: TopologyOptVoxelProblem) -> DesignRegion:
    """Find the voxels to optimize; raise an error if the volume limit cannot be reached."""
    part = np.ones(domain.nel, dtype=bool)
    if problem.design_domain is not None:
        part[domain.elements] = problem.design_domain
    kept = np.zeros(domain.nel, dtype=bool)
    if problem.passive_solid_mask is not None:
        kept[domain.elements] = problem.passive_solid_mask
    if problem.has_shape_controls:
        check_shape_controls(part[domain.elements], kept[domain.elements], problem)
    if problem.draw_direction != "None":
        # No die can remove the material behind a non-design region.
        kept[domain.elements] |= (
            part[domain.elements] & material_behind(kept[domain.elements], problem.draw_direction))
    active = part & ~kept
    if not np.any(active):
        raise ValueError("The non-design regions fill the whole part, so no voxels are left to optimize.")
    prescribed = np.where(kept, 1.0, MINIMUM_DENSITY)
    count = np.count_nonzero(part)
    active_count = np.count_nonzero(active)
    fixed_sum = float(np.sum(prescribed[part & ~active]))
    minimum = (fixed_sum + MINIMUM_DENSITY * active_count) / count
    # The volume of the lightest design is not given, and the search needs some free material to start with.
    volume = problem.volfrac if problem.limits is None else min(1.0, max(problem.volfrac, 1.3 * minimum + 0.05))
    if minimum > volume + 1e-9:
        raise ValueError(
            f"Maximum volume fraction {problem.cad_fraction(problem.volfrac):.1%} is below the "
            f"minimum {problem.cad_fraction(minimum):.1%} that the non-design material needs. "
            "Raise it or make the non-design regions smaller."
        )
    active_sum = min(volume * count - fixed_sum, float(active_count))
    return DesignRegion(
        part=part,
        active=active,
        prescribed=prescribed,
        active_fraction=max(active_sum / active_count, MINIMUM_DENSITY),
        part_target=fixed_sum + active_sum,
        minimum_fraction=minimum,
    )


def empty_surroundings(domain: PyMotoDomain, region: DesignRegion, held_nodes: np.ndarray, extrusion_axis: str,
                       margin: int) -> np.ndarray:
    """The voxels that are empty for the density filter, on the grid with *margin* more voxels on each side.

    These are the voxels in front of a free face of the design region. At a face with supports or loads
    and at the ends of an extrusion the material goes on: in the other half of a symmetric part, or in the
    part that holds or loads this one. *held_nodes* marks the nodes with supports or loads.
    """
    part, active = region.part[domain.elements], region.active[domain.elements]
    held = held_nodes[domain.nodes]
    padded = np.pad(part, margin)
    nearest = distance_transform_edt(~padded, sampling=domain.element_size, return_distances=False, return_indices=True)
    empty = np.zeros_like(padded)
    for axis in range(3):
        offset = np.indices(padded.shape)[axis] - nearest[axis]
        for side, beyond in enumerate((offset < 0, offset > 0)):
            # The voxels of the design region whose face on this side is free
            corners = np.take(held, np.arange(part.shape[axis]) + side, axis=axis)
            for other in range(3):
                if other != axis:
                    first = np.arange(part.shape[other])
                    corners = np.take(corners, first, axis=other) & np.take(corners, first + 1, axis=other)
            free = active & ~corners & ("XYZ"[axis] != extrusion_axis)
            empty |= beyond & np.pad(free, margin)[tuple(nearest)]
    return empty
