# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""A quick surface of the present design, to follow a run."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes


def share_near(marked: np.ndarray, vertices: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """1 at the *vertices* next to a voxel that is *marked*, and 0 away from them."""
    lower, upper = (np.asarray(value, dtype=float) for value in bounds)
    places = (vertices - lower) / (upper - lower) * np.asarray(marked.shape) - 0.5
    # A vertex lies halfway between a voxel with material and an empty one.
    return np.clip(2.0 * map_coordinates(marked.astype(np.float32), places.T, order=1, mode="nearest"), 0.0, 1.0)


def design_outline(field: np.ndarray, part: np.ndarray, share: float, bounds: tuple[np.ndarray, np.ndarray],
                   solid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Triangles around the densest voxels, which fill *share* of the *part*.

    The surface always has the volume of the design, also while all densities are still between 0
    and 1. The *solid* voxels of the non-design regions belong to it, but have no densities in the field.
    """
    lower, upper = (np.asarray(value, dtype=float) for value in bounds)
    if solid is not None:
        field = np.where(solid & part, max(1.0, float(field.max())), field)
    inside = np.sort(field[part])
    position = int(np.clip(round((1.0 - share) * len(inside)), 1, len(inside) - 1))
    level = 0.5 * float(inside[position - 1] + inside[position])
    if level >= inside[-1]:
        level = 0.5 * float(inside[-1])
    values = np.pad(np.where(part, field, 0.0), 1, mode="edge")
    vertices, faces, _, _ = marching_cubes(np.pad(values, 1).astype(np.float32), level)
    spacing = (upper - lower) / np.asarray(field.shape)
    # The first two samples lie outside. Moving their surface back makes the sides of the part flat.
    vertices = np.clip(lower + (vertices - 1.5) * spacing, lower, upper)
    return vertices.astype(np.float32), faces[:, ::-1].astype(np.int32)
