# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Map the supports and loads of a study to the voxel grid."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.studies.settings import require_number

from ..models.study import BoundaryMesh, LoadCase, VoxelBC
from .geometry_mapping import Bounds
from .selected_boundary import (
    boundaries_with_bearing_load,
    boundaries_with_moment,
    boundary_with_force,
    region_measure,
    selection_regions,
)


def gravity_acceleration(load: dict) -> tuple[float, float, float]:
    """The body acceleration (mm/s^2) of a gravity load, e.g. 9810 along -Y."""
    label = str(load.get("direction") or "-Y").strip().upper()
    if len(label) != 2 or label[0] not in "+-" or label[1] not in "XYZ":
        raise ValueError(f"Unsupported gravity direction {label!r}.")
    accel = float(load.get("accel", 9810.0))
    if not math.isfinite(accel) or accel <= 0.0:
        raise ValueError("Gravity acceleration must be finite and positive.")
    vector = [0.0, 0.0, 0.0]
    vector["XYZ".index(label[1])] = accel if label[0] == "+" else -accel
    return tuple(vector)


def load_pressure(load: dict[str, Any]) -> float:
    """The pressure of a load definition; a missing or unreadable one is an error."""
    return require_number(load.get("pressure", load.get("magnitude")), "Pressure")


def _force_vector(load: dict[str, Any], label: str) -> np.ndarray:
    try:
        vector = np.asarray(load.get("vector"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} needs three finite force components.") from exc
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} needs three finite force components.")
    return vector


def _add_load(load: dict[str, Any], label: str, bounds: Bounds, boxes: list, surfaces: list) -> None:
    """Add one load of a selection to the forces on boxes and on surfaces."""
    kind = str(load.get("type") or "").lower()
    if kind == "force":
        vector = _force_vector(load, label)
        regions = selection_regions(load, bounds, label)
        measures = [region_measure(region, bounds) for region in regions]
        for region, measure in zip(regions, measures):
            share = vector * measure / sum(measures)
            if isinstance(region[0], BoundaryMesh):
                surfaces.append(boundary_with_force(region, share))
            else:
                boxes.append((*region, *share))
        return
    regions = selection_regions(load, bounds, label, exact_boxes=False)
    if kind == "bearing_load":
        surfaces.extend(boundaries_with_bearing_load(regions, _force_vector(load, label)))
    elif kind == "moment":
        surfaces.extend(boundaries_with_moment(regions, load.get("vector"), bounds))
    elif kind == "pressure":
        pressure = load_pressure(load)
        surfaces.extend(boundary_with_force(region, pressure=pressure) for region in regions)
    else:
        raise ValueError(f"{label} has the type {kind!r}, which a topology optimization cannot use.")


def map_load_case(name: str, weight: float, loads: list[Any], bounds: Bounds) -> LoadCase:
    """All *loads* of one case; they act at the same time."""
    boxes: list[tuple[float, ...]] = []
    surfaces: list[BoundaryMesh] = []
    accelerations = []
    for index, load in enumerate(loads, start=1):
        if not isinstance(load, dict):
            raise ValueError(f"Load {index} has no valid settings.")
        if str(load.get("type") or "").lower() == "gravity":
            accelerations.append(gravity_acceleration(load))
        else:
            _add_load(load, str(load.get("name") or f"Load {index}"), bounds, boxes, surfaces)
    return LoadCase(name=name, weight=weight, box_forces=boxes, boundary_forces=surfaces,
                    accelerations=accelerations)


def map_boundary_conditions(
    supports: list[Any], loads: list[Any], load_cases: list[dict[str, Any]], bounds: Bounds,
) -> VoxelBC:
    """Supports and load cases on the grid that spans *bounds*.

    Without *load_cases* all *loads* are one load case.
    """
    conditions = VoxelBC()
    for index, support in enumerate(supports, start=1):
        if not isinstance(support, dict):
            raise ValueError(f"Support {index} has no valid settings.")
        label = str(support.get("name") or f"Support {index}")
        directions = list(support.get("fixed_dofs") or [])
        if not directions or any(value not in (0, 1, 2) for value in directions):
            raise ValueError(f"{label} must fix at least one of the directions X, Y and Z.")
        directions = [int(value) for value in directions]
        for region in selection_regions(support, bounds, label):
            if isinstance(region[0], BoundaryMesh):
                region[0].fixed_dofs = list(directions)
                conditions.boundary_supports.append(region[0])
            else:
                conditions.fixed_boxes.append((*region, directions))
    if load_cases:
        conditions.load_cases = [
            map_load_case(case["name"], float(case.get("weight", 1.0)), case["loads"], bounds)
            for case in load_cases
        ]
    elif loads:
        conditions.load_cases = [map_load_case("LC1", 1.0, loads, bounds)]
    return conditions
