# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Minimum member size and density-filter radius.

The radius of the density filter is the minimum member size: with one projection of the filtered densities,
members come out about as thick as the radius. Half the size would let them become half as thick.

The size is at least three elements, as in Altair OptiStruct (MINDIM) and Altair Inspire. The classic radius
of 1.5 elements prevents checkerboards, but not waves and ribs that are as small as the elements. Two brackets
that were optimized with 1.5 and 2.5 elements differ by less than 1.5 % in the compliance of their solid parts
at the same volume, and only the second ones have smooth surfaces. nTop filters over 2 elements by default, and
the 3D code of Aage, Andreassen and Lazarov (Struct. Multidisc. Optim. 51, 2015) over 2.56.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


MIN_FEATURE_ELEMENTS = 3.0


@dataclass(frozen=True)
class LengthScale:
    """Radius of the density filter and the minimum member size that follows from it."""

    filter_radius: float
    minimum_solid_size: float
    requested_minimum_solid_size: float = 0.0
    raised_to_mesh: bool = False


def coarsest_active_edge(
    voxel_edges: Sequence[float],
) -> float:
    """Largest voxel edge across the three grid axes."""
    edges = np.asarray(tuple(voxel_edges)[:3], dtype=float)
    if edges.size != 3 or not np.all(np.isfinite(edges)) or np.any(edges <= 0.0):
        raise ValueError("Voxel edge lengths must be three finite, positive numbers.")
    return float(np.max(edges))


def voxel_edge_lengths(
    bounds: tuple[Sequence[float], Sequence[float]],
    shape: Sequence[int],
) -> np.ndarray:
    """Return the three physical voxel edge lengths."""
    mins = np.asarray(bounds[0], dtype=float)[:3]
    maxs = np.asarray(bounds[1], dtype=float)[:3]
    span = maxs - mins
    if span.shape != (3,) or not np.all(np.isfinite(span)) or np.any(span <= 0.0):
        raise ValueError("The minimum member size needs three finite, positive domain extents.")
    dims = np.asarray(tuple(shape)[:3], dtype=float)
    if (
        dims.shape != (3,)
        or not np.all(np.isfinite(dims))
        or np.any(dims < 1.0)
        or np.any(dims != np.floor(dims))
    ):
        raise ValueError("The minimum member size needs three positive integer grid counts.")
    return span / dims


def minimum_member_size(value: object) -> float:
    """Normalize a requested minimum member size; 0 means automatic."""
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Minimum member size must be finite and non-negative.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Minimum member size must be finite and non-negative.") from exc
    if not np.isfinite(number) or number < 0.0:
        raise ValueError("Minimum member size must be finite and non-negative.")
    return number


def resolve_physical_length_scale(
    bounds: tuple[Sequence[float], Sequence[float]],
    shape: Sequence[int],
    minimum_solid_size: float | None,
) -> LengthScale:
    """Resolve the minimum member size and filter radius on a voxel grid.

    An unspecified size is three elements. A smaller request is raised to three elements, as OptiStruct
    does for MINDIM; the report keeps the requested value next to the resolved one.
    """
    edge = coarsest_active_edge(voxel_edge_lengths(bounds, shape))
    requested = minimum_member_size(minimum_solid_size)
    floor = MIN_FEATURE_ELEMENTS * edge
    raised = 0.0 < requested < floor * (1.0 - 1e-9)
    resolved = max(requested, floor)
    return LengthScale(
        filter_radius=float(resolved),
        minimum_solid_size=float(resolved),
        requested_minimum_solid_size=float(requested),
        raised_to_mesh=bool(raised),
    )
