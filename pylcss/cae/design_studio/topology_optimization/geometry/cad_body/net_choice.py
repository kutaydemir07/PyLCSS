# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The nets of quads that can carry the CAD surface."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from manifold3d import Manifold
from scipy.ndimage import map_coordinates

from ..part_boundary import solid_from_mesh
from ..surface_recovery import SurfaceRecovery
from .bicubic import patch_matrix, sample_areas
from .grid_quads import isosurface_quads
from .quad_net import QuadNet

# Edges of the quads in voxels, coarsest first, and shifts of their grid in quads. The minimum member
# size is three voxels, so a member has at least two quads across.
QUAD_SIZES = (1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7)
SHIFTS = (0.0, 0.5, 0.25, 0.75)
# A net with a patch below this share of the usual area can fold there, so it comes later.
SMALLEST_PATCH = 0.05


def nets_of_surface(recovery: SurfaceRecovery, level: float) -> Iterator[tuple[QuadNet, np.ndarray, int]]:
    """Nets of quads around the surface at *level*, and the holes that each one lacks.

    Only what is left inside the part counts. A net with other bodies than the surface is left out. The
    first nets have all of its holes and cavities and no small patches, coarsest first. A net without all
    holes is only necessary if a hole is narrower than a voxel.
    """
    wanted = _form(recovery.shells(level))
    uneven, others = [], []
    for size in QUAD_SIZES:
        for shift in SHIFTS:
            net, points = _grid_net(recovery, level, size, shift)
            triangles = np.concatenate([net.quads[:, [0, 1, 2]], net.quads[:, [0, 2, 3]]])
            form = _form(recovery.shells_in_part(solid_from_mesh(points, triangles, "The net of quads")))
            if form == wanted:
                if _smallest_patch(net, points) < SMALLEST_PATCH:
                    uneven.append((net, points))
                else:
                    yield net, points, 0
            elif form[0] == wanted[0]:
                others.append((sum(abs(own - other) for own, other in zip(form, wanted)),
                               net, points, wanted[2] - form[2]))
    for net, points in uneven:
        yield net, points, 0
    for _, net, points, lost_holes in sorted(others, key=lambda item: item[0]):
        yield net, points, max(lost_holes, 0)


def _form(shells: list[Manifold]) -> tuple[int, int, int]:
    """Number of bodies, cavities and holes."""
    bodies = sum(shell.volume() > 0.0 for shell in shells)
    return bodies, len(shells) - bodies, sum(shell.genus() for shell in shells)


def _smallest_patch(net: QuadNet, points: np.ndarray) -> float:
    """Area of the smallest patch as a share of the usual one."""
    areas = sample_areas((patch_matrix(net) @ points).reshape(-1, 16, 3), 2)
    areas = np.linalg.norm(areas.reshape(len(net), -1, 3).sum(axis=1), axis=1)
    return float(areas.min() / np.median(areas))


def _grid_net(recovery: SurfaceRecovery, level: float, size: float,
              shift: float) -> tuple[QuadNet, np.ndarray]:
    """The quads of a grid with cells of *size* voxels; the grid is moved by *shift* cells."""
    samples = recovery.samples
    step = size * np.max(recovery.spacing) / recovery.step
    last = np.array(samples.shape) - 1.0
    count = np.ceil(last / step).astype(int) + 3
    first = 0.5 * (last - (count - 3) * step) + (shift - 1.5) * step
    axes = [start + width * np.arange(number) for start, width, number in zip(first, step, count)]
    values = map_coordinates(samples, np.meshgrid(*axes, indexing="ij"), order=1, mode="constant",
                             cval=float(samples.min()))
    vertices, quads = isosurface_quads(values, level)
    points, quads = recovery.without_small_shells(recovery.origin + (first + vertices * step) * recovery.step, quads)
    return QuadNet(quads, len(points)), points
