# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Minimum member size and density-filter radius.

The policy follows the minimum-member control of commercial density codes:
the minimum member size spans at least three elements (Altair OptiStruct
DOPTPRM MINDIM; the Altair Inspire default minimum thickness is three average
element sizes), and the density filter radius is half that size. With the
three-element default this is the classic 1.5-element filter radius.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


MIN_FEATURE_ELEMENTS = 3.0


@dataclass(frozen=True)
class LengthScale:
    """Physical cone-filter radius and the minimum member size it encodes."""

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
        raise ValueError("Length-scale resolution needs three finite, positive domain extents.")
    dims = np.asarray(tuple(shape)[:3], dtype=float)
    if (
        dims.shape != (3,)
        or not np.all(np.isfinite(dims))
        or np.any(dims < 1.0)
        or np.any(dims != np.floor(dims))
    ):
        raise ValueError("Length-scale resolution needs three positive integer grid counts.")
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

    An unspecified size uses three elements. A request below three elements
    is raised to three elements, as OptiStruct does for MINDIM; the report
    keeps the requested value next to the resolved one.
    """
    edge = coarsest_active_edge(voxel_edge_lengths(bounds, shape))
    requested = minimum_member_size(minimum_solid_size)
    floor = MIN_FEATURE_ELEMENTS * edge
    resolved = requested if requested > 0.0 else floor
    raised = requested > 0.0 and resolved < floor * (1.0 - 1e-9)
    resolved = max(resolved, floor)
    return LengthScale(
        filter_radius=float(0.5 * resolved),
        minimum_solid_size=float(resolved),
        requested_minimum_solid_size=float(requested),
        raised_to_mesh=bool(raised),
    )
