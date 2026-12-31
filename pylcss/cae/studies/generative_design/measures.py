# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Values measured on the surface of a finished design."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.design_studio.topology_optimization.optimization.manufacturing_filter import Printing

from .methods import ADDITIVE, AXES, CUTTING, MethodChoice

# Triangles this close in degrees to the limit do not count as overhanging. The surface is smooth and the layers of
# the optimization are steps.
_ANGLE_TOLERANCE = 5.0


def surface_measures(output: dict[str, Any], choice: MethodChoice) -> dict[str, float]:
    """Sizes in mm, areas in mm² and volumes in mm³ of the recovered surface."""
    surface = output["recovered_shape"]
    points, faces = np.asarray(surface["vertices"], dtype=float), np.asarray(surface["faces"])
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    doubled = np.linalg.norm(normals, axis=1)
    areas = 0.5 * doubled
    normals = normals / np.maximum(doubled, 1e-30)[:, None]
    size = np.ptp(points, axis=0)
    measures = {
        "volume": float(output["recovered_design_volume"] or output["volume"]),
        "surface_area": float(areas.sum()), "size": [float(value) for value in size],
        "stock_volume": float(np.prod(size))}
    if choice.method == ADDITIVE:
        measures.update(_overhang(choice.manufacturing, points, corners, normals, areas))
    if choice.method == CUTTING:
        along = np.abs(normals[:, AXES.index(choice.directions[0])])
        measures["cut_area"] = float(areas[along < 0.5].sum())
    return measures


def _overhang(printing: Printing, points: np.ndarray, corners: np.ndarray, normals: np.ndarray,
              areas: np.ndarray) -> dict[str, float]:
    """The area that needs supports, without the area on the build plate, and the height of the build."""
    axis, sign = AXES.index(printing.direction[-1]), 1.0 if printing.direction[0] == "+" else -1.0
    height = sign * points[:, axis]
    bottom, top = float(height.min()), float(height.max())
    # The angle between a face and the build plate is that between its normal and the build direction.
    steepest = math.cos(math.radians(max(0.0, printing.angle - _ANGLE_TOLERANCE)))
    hanging = -sign * normals[:, axis] > steepest
    on_plate = (sign * corners[:, :, axis]).max(axis=1) < bottom + 0.01 * (top - bottom)
    return {"overhang_area": float(areas[hanging & ~on_plate].sum()), "build_height": top - bottom}
