# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The nets of quads that can carry the CAD surface."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from manifold3d import Manifold
from scipy.ndimage import map_coordinates

from ..part_boundary import solid_from_mesh
from ..surface_recovery import SurfaceRecovery
from .aligned_quads import aligned_quads
from .bicubic import patch_matrix, sample_areas
from .grid_quads import isosurface_quads
from .quad_net import QuadNet

# Edges of the quads in voxels, coarsest first, and shifts of their grid in quads. The minimum member
# size is three voxels, so a member has at least two quads across.
QUAD_SIZES = (1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7)
SHIFTS = (0.0, 0.5, 0.25, 0.75)
# Edges of the quads that run along the members in voxels, each with the number that chooses their random
# start. Quads of 1.5 voxels often cut a narrow member, and smaller ones give nearly the same number of faces.
ALIGNED_NETS = (1.3, 0), (1.3, 1), (1.3, 2), (1.1, 0), (1.1, 1)
# The same for members that keep their own volume. The thin ones are not made thicker by the rest of the design, and
# the smooth faces cross each other there on some nets, whatever their stiffness. With members of two to three voxels
# about four in ten nets were good.
NETS_OF_THIN_MEMBERS = ((1.1, 0), (1.3, 0), (1.2, 0), (1.1, 2), (1.3, 2), (1.5, 1), (1.1, 3), (0.9, 1), (0.9, 2),
                        (1.0, 1))
# A hole of these members that closes when the surface moves out by this many voxels is not a hole of the design, and
# a strand that breaks when it moves in by as much is not a member. A net can lack them.
PINHOLE = 0.3
# Time for all of these nets with the faces on them, and for a single one: a start and a time per quad. A net needs
# about 2 ms per quad, but now and then QuadriFlow does not come to an end.
LONGEST_SEARCH_S = 120.0
LONGEST_START_S, LONGEST_QUAD_S = 10.0, 0.004
# If the first net is not good, this many of the next ones are made at the same time.
NETS_AT_ONCE = 3
# A net with a patch below this share of the usual area can fold there, so it comes later.
SMALLEST_PATCH = 0.05


def aligned_nets(recovery: SurfaceRecovery, level: float) -> Iterator[tuple[QuadNet, np.ndarray]]:
    """Nets of quads that run along the members of the surface at *level*, with all of its holes and cavities.

    They have far fewer irregular corners than the nets of a grid, so far fewer CAD faces cover them. There
    can be none.
    """
    started = perf_counter()
    forms = [_form(recovery.shells(level))]
    if recovery.keeps_members:
        forms.extend(_form(recovery.shells(level + move)) for move in (-PINHOLE, PINHOLE))
    vertices, triangles = recovery.contour(level)
    corners = vertices[triangles]
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()

    def quads_of(size: float, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
        count = max(1, round(area / (size * float(np.max(recovery.spacing))) ** 2))
        left = min(LONGEST_START_S + LONGEST_QUAD_S * count, LONGEST_SEARCH_S - (perf_counter() - started))
        return aligned_quads(vertices, triangles, count, seed, left) if left > 0.0 else None

    for points, quads in _in_groups(quads_of, NETS_OF_THIN_MEMBERS if recovery.keeps_members else ALIGNED_NETS):
        net = QuadNet(quads, len(points))
        try:
            closed = bool(net.valence.min(initial=3) >= 3 and len(net.twins))
            form = _form(recovery.shells_in_part(_solid_of_net(net, points)))
        except (RuntimeError, ValueError):  # the quads do not close, or they cross each other
            continue
        fits = all(min(values) <= own <= max(values) for own, *values in zip(form, *forms))
        if closed and fits and _smallest_patch(net, points) >= SMALLEST_PATCH:
            yield net, points


def _in_groups(quads_of: Callable, nets: Sequence[tuple[float, int]]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The quads of all *nets* that can be made, in this order."""
    workers = ThreadPoolExecutor(NETS_AT_ONCE)
    try:
        for start in (0, *range(1, len(nets), NETS_AT_ONCE)):
            group = nets[start:start + (NETS_AT_ONCE if start else 1)]
            for made in [workers.submit(quads_of, *net) for net in group]:
                if made.result() is not None:
                    yield made.result()
    finally:
        workers.shutdown(wait=False, cancel_futures=True)


def nets_of_surface(recovery: SurfaceRecovery, level: float) -> Iterator[tuple[QuadNet, np.ndarray, int]]:
    """Nets of the quads of a grid around the surface at *level*, and the holes that each one lacks.

    Only what is left inside the part counts. A net with other bodies than the surface is left out. The
    first nets have all of its holes and cavities and no small patches, coarsest first. A net without all
    holes is only necessary if a hole is narrower than a voxel.
    """
    wanted = _form(recovery.shells(level))
    uneven, others = [], []
    for size in QUAD_SIZES:
        for shift in SHIFTS:
            net, points = _grid_net(recovery, level, size, shift)
            form = _form(recovery.shells_in_part(_solid_of_net(net, points)))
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


def _solid_of_net(net: QuadNet, points: np.ndarray) -> Manifold:
    triangles = np.concatenate([net.quads[:, [0, 1, 2]], net.quads[:, [0, 2, 3]]])
    return solid_from_mesh(points, triangles, "The net of quads")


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
