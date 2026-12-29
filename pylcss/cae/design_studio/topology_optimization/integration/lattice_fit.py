# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose the cell size of an optimized lattice."""

from __future__ import annotations

import numpy as np

from ..manufacturing.cell_geometry import thinnest_member
from .geometry_mapping import mesh_bounds
from .lattice_infill import CELLS_THROUGH_WALL, part_size
from .lattice_sampling import AUTOMATIC_SAMPLES, finest_edge, samples_per_cell


def fit_cell_size(body, family, minimum_density: float, *, requested: float = 0.0, thinnest: float = 0.0,
                  skin: float = 0.0, quality: str) -> float:
    """Return the cell size in mm that is built.

    ``thinnest`` is the smallest wall or strut that may be built, and 0 if there is no limit. A
    ``requested`` size of 0 is chosen here: several cells through the wall of the body, if the walls
    are then thick enough for the limit and for the resolution.
    """
    member = thinnest_member(family, minimum_density)
    printable = thinnest / member
    if requested > 0.0:
        if requested < printable * (1.0 - 1e-9):
            raise ValueError(
                f"{requested:.3g} mm cells have {requested * member:.2g} mm walls or struts at {minimum_density:.0%} "
                f"density, less than the minimum of {thinnest:.2g} mm. Use cells of at least {printable:.3g} mm or "
                "a higher minimum density.")
        return requested
    span = np.subtract(*reversed(mesh_bounds(body)))
    # Leave room for rounding up to whole samples.
    resolved = 1.02 * finest_edge(span, AUTOMATIC_SAMPLES) * samples_per_cell(family, member, quality)
    wall = part_size(body)[1] - 2.0 * skin
    return max(wall / CELLS_THROUGH_WALL, printable, resolved)


__all__ = ["fit_cell_size"]
