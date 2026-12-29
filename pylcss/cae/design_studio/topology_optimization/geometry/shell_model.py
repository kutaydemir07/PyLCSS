# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shells on the middle surface of a sheet TPMS infill, cut at the surface of the part."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.interpolate import RegularGridInterpolator
from skimage.measure import marching_cubes

from .beam_model import LOOSE_SHARE
from .delivered_infill import DeliveredInfill
from .surface_mesh import remesh_surface
from .tpms_cells import TpmsCells

#: Samples along the smallest cell; an element is about as long as the distance between two of them.
SAMPLES_PER_CELL = 12.0


@dataclass(frozen=True)
class ShellModel:
    """Triangles with one wall thickness per node, in mm."""

    vertices: np.ndarray
    faces: np.ndarray
    thickness: np.ndarray
    #: Nodes on the surface of the part
    surface_nodes: np.ndarray
    #: Loose pieces that were left out, and their share of the area
    loose_pieces: int
    loose_share: float


def _slope(values: np.ndarray, spacing) -> np.ndarray:
    """Length of the gradient from fourth-order differences.

    The wall thickness is the width of the level band over the slope. With 12 samples per cell
    differences of second order make every wall 4 to 5 % too thick, these 0.3 %.
    """
    total = np.zeros(values.shape)
    for axis, step in enumerate(spacing):
        inner = np.moveaxis(values, axis, 0)
        slope = np.gradient(inner, step, axis=0)
        slope[2:-2] = (8.0 * (inner[3:-1] - inner[1:-3]) - (inner[4:] - inner[:-4])) / (12.0 * step)
        total += np.moveaxis(slope, 0, axis) ** 2
    return np.sqrt(total)


def _cut(vertices: np.ndarray, faces: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut a surface where ``depth`` is zero and keep the side where it is positive."""
    inside = depth > 0.0
    count = inside[faces].sum(axis=1)
    partial = faces[(count == 1) | (count == 2)]
    # Turn each cut triangle so that the corner that is alone on its side comes first.
    flags = inside[partial]
    alone = np.where(flags.sum(axis=1) == 1, flags.argmax(axis=1), flags.argmin(axis=1))
    a, b, c = np.take_along_axis(partial, (alone[:, None] + np.arange(3)) % 3, axis=1).T
    edges, number = np.unique(np.sort(np.vstack((np.column_stack((a, b)), np.column_stack((a, c)))), axis=1),
                              axis=0, return_inverse=True)
    first, second = depth[edges[:, 0]], depth[edges[:, 1]]
    share = (first / (first - second))[:, None]
    points = (1.0 - share) * vertices[edges[:, 0]] + share * vertices[edges[:, 1]]
    on_ab, on_ac = (len(vertices) + number).reshape((2, -1))
    one = inside[a]
    two = ~one
    faces = np.vstack((faces[count == 3],
                       np.column_stack((a, on_ab, on_ac))[one],
                       np.column_stack((on_ab, b, c))[two],
                       np.column_stack((on_ab, c, on_ac))[two]))
    return np.vstack((vertices, points)), faces


def infill_shell_model(infill: DeliveredInfill) -> ShellModel:
    """Shells of a sheet TPMS infill."""
    grid = infill.grid(SAMPLES_PER_CELL)
    depth = infill.part.on_grid(grid.axes)
    cells = TpmsCells(infill.design, grid, depth)
    half = infill.built(cells.half_thickness(infill.density(grid, depth)), cells.half_thickness(None))
    wall = 2.0 * np.broadcast_to(half, grid.shape) / np.maximum(_slope(cells.values, grid.spacing), 1e-12)

    vertices, faces, _, _ = marching_cubes(cells.values, 0.0, spacing=tuple(grid.spacing.tolist()), allow_degenerate=False)
    vertices = vertices.astype(float) + grid.origin
    vertices, faces = _cut(vertices, faces.astype(np.int64), infill.part.at_points(vertices))
    if not len(faces):
        raise ValueError("No wall of the lattice lies inside the part.")
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.update_faces(mesh.nondegenerate_faces())
    pieces = mesh.split(only_watertight=False)
    areas = np.array([piece.area for piece in pieces])
    kept = areas >= LOOSE_SHARE * areas.max()
    mesh = trimesh.util.concatenate([piece for piece, keep in zip(pieces, kept) if keep])
    mesh.merge_vertices()

    size = float(grid.spacing.mean())
    vertices, faces = remesh_surface(mesh.vertices, mesh.faces, size, crease_angle=60.0, maximum_deviation=0.1 * size)
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2)), axis=1)
    border = np.unique(edges[trimesh.grouping.group_rows(edges, require_count=1)])
    # Remeshing can pull a node at the border off the surface of the part.
    vertices[border] = infill.part.closest_points(vertices[border])
    thickness = RegularGridInterpolator(grid.axes, wall, bounds_error=False, fill_value=None)(vertices)
    return ShellModel(vertices, faces, np.maximum(thickness, 1e-6), border, int(np.count_nonzero(~kept & (areas > 1e-9 * areas.max()))),
                      float(areas[~kept].sum() / areas.sum()))


__all__ = ["ShellModel", "infill_shell_model"]
