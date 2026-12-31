# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The surface of an optimized design and the density field it was made from."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from ..geometry.non_design import design_domain_shape
from ..geometry.surface_recovery import SurfaceRecovery
from ..optimization.projection import filtered_level, project
from ..optimization.results import TopologyOptVoxelResult
from .execution_setup import PreparedTopologyStudy
from .material_bodies import material_body_sizes

# Width in voxels of the Gaussian filter for the projected densities
STEP_SMOOTHING = 0.5


@dataclass(frozen=True)
class RecoveredDesign:
    # None if no surface could be made; *error* then has the reason.
    surface: dict[str, Any] | None
    # The surface is where *field* reaches *level*.
    field: np.ndarray
    level: float
    # Projected density from which a voxel belongs to the design, and the separate bodies of these
    # voxels, largest first
    threshold: float
    body_sizes: list[int] = field(default_factory=list)
    # The part that cuts the surface, which can have round outer edges
    part: Any = None
    error: str = ""
    # The smooth field lost a connection of the design, so the projected densities were used.
    from_projected_density: bool = False
    # What the surface was made from. A CAD body of the same design does not have to make it again.
    recovery: SurfaceRecovery | None = None

    @property
    def volume(self) -> float | None:
        return (self.surface or {}).get("volume")

    @property
    def wrong_bodies(self) -> int:
        """Difference between the bodies of the surface and those of the voxels."""
        bodies = self.surface["surface_quality"]["positive_outer_shell_count"] if self.surface else 0
        return abs(bodies - len(self.body_sizes))


def recover_design(
    study: PreparedTopologyStudy,
    result: TopologyOptVoxelResult,
    stage: Callable[[str], None] = lambda label: None,
) -> RecoveredDesign:
    """Make the surface of a solved design.

    A threshold of the study decides which densities are kept. Without one, the surface gets the
    volume of the optimized densities. A fixed threshold would add or remove material, because an
    optimized field still has some grey voxels; Sigmund, "On benchmarking and good scientific
    practise in topology optimization", Struct. Multidisc. Optim. 65, 2022.

    The projected densities are nearly 0 or 1 and give a stepped surface. The filtered densities
    before the projection are smoother, and their surface at the inverse of the projection is the same
    boundary. A strut that is narrow and still grey can get lost there. When the surface does not
    have as many bodies as the design, the projected densities are used if they are closer.
    """
    problem = study.problem
    inside = problem.design_domain
    design_space = inside & ~np.asarray(problem.passive_solid_mask, dtype=bool)
    volume = float(np.sum(result.density[inside])) * float(np.prod(problem.edges))
    if problem.is_lattice:
        from ..optimization.lattice_material import lattice_threshold

        # The body of a lattice is where its cells exist.
        projected = np.asarray(result.lattice_existence, dtype=float)
        fixed = lattice_threshold(problem, projected, result.lattice_cell_density, inside)
    else:
        projected, fixed = np.asarray(result.density, dtype=float), problem.retained_threshold
    projection = result.projection_beta, result.projection_eta

    def recover(smooth: bool) -> RecoveredDesign:
        values = (np.asarray(result.recovery_density, dtype=float) if smooth
                  else gaussian_filter(projected, STEP_SMOOTHING, mode="nearest"))
        threshold = 0.5 if fixed is None else fixed
        level = filtered_level(threshold, *projection) if smooth else threshold
        surface, part, error, smoothed = None, study.part, "", None
        try:
            stage("Meshing the solid surface")
            recovery = SurfaceRecovery(
                values, design_space, study.bounds, design_domain_shape(study.part), study.non_design_shapes,
                study.sharp_faces, projected if problem.keeps_member_volume else None)
            # Members that keep their own volume need no level that gives the volume of the whole design.
            if fixed is None and not problem.keeps_member_volume:
                level = recovery.level_with_volume(volume)
                threshold = float(project(level, *projection)) if smooth else level
            smoothed = recovery.smoothed(level)
            surface, part = smoothed.surface(0.0), smoothed.boundary.shape
        except InterruptedError:
            raise
        except Exception as exc:
            # The optimization is finished and is worth keeping without its surface.
            error = str(exc) or type(exc).__name__
        return RecoveredDesign(
            surface, values, level, threshold,
            material_body_sizes(projected, threshold, inside, problem.passive_solid_mask), part,
            error, from_projected_density=not smooth, recovery=smoothed)

    design = recover(smooth=True)
    if design.wrong_bodies == 0:
        return design
    stepped = recover(smooth=False)
    if stepped.surface is None or stepped.wrong_bodies >= design.wrong_bodies:
        return design
    return stepped
