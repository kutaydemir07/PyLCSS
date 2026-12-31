# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.

"""Smooth a design without changing how much material its members have.

Smoothing takes material from thin members, and the whole design gets it back on all of its surfaces. A strut of
2 x 3 voxels lost a third of its section this way: the FEA of the part gave ten times the stress of the voxels.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter

# Lengths are in voxels.
# Width of the low-pass filter on the surface. A strut at a small angle to the grid has steps that are 5 to 10
# voxels long. This leaves 20 % of a wave of 7 voxels and 60 % of one of 12.
WAVES = 2.0
# Along a member, the material is compared over this distance. Over a shorter one the steps would come back.
# On a milled lever, 5 instead of 1.2 lowered the highest stress from 208 to 148 MPa at the same mass.
ALONG_MEMBERS = 5.0
# A filter step moves a vertex by this share of the way to the mean of its neighbors. After these steps the
# surface gets its material back.
FILTER_STEP, FILTER_STEPS = 0.5, 8
# A step of the voxels moves by half its height. Much more could close a thin neck.
LARGEST_SHIFT = 0.75
STEPS = 6
# Largest move of the surface in one step and in all of them
LARGEST_STEP, LARGEST_MOVE = 0.4, 1.0
# Voxels with a lower density do not belong to a member. Those up to this far from one count for it.
FAINT, BESIDE = 0.4, 2.5
# Less surface than this around a voxel, in faces of a voxel, does not say where to put the material.
LEAST_SURFACE = 0.02
# Members get at least this depth in their middle, so twice this thickness. The middle is looked for this far around.
# On thinner members the smooth CAD faces often folded or had no mesh. Three robot gripper arms with very thin struts
# got 0.4 to 2.3 % heavier.
LEAST_DEPTH, TO_MIDDLE = 1.0, 1.6
# An extruded profile is fitted with curves, without a network of faces across the member.
# The extra width for those faces can overload a cut plate even after its load path breaks.
PROFILE_DEPTH = 0.8
# A member with less than the first depth is only a trace of material, and one with the second one counts fully.
TRACE, REAL_MEMBER = 0.1, 0.3
# The surface moves outward. A member that the part cuts in half needs a second time.
THICKENING_STEPS = 2


def without_waves(vertices: np.ndarray, faces: np.ndarray, voxel: float) -> np.ndarray:
    """The *vertices* of a closed surface after a low-pass filter that neither cuts nor thins a member.

    The filter pulls a thin strut together. This is the mean of its moves along the normals over a longer distance,
    which is taken back. No vertex moves farther than LARGEST_SHIFT.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    links = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices),) * 2)
    links = ((links + links.T) > 0).astype(float)
    mean = sparse.diags(1.0 / np.maximum(np.asarray(links.sum(axis=1)).ravel(), 1.0)) @ links
    # A step to the mean of the neighbors is a Gaussian with half of this variance in each direction.
    variance = float(np.mean(np.sum((vertices[edges[:, 0]] - vertices[edges[:, 1]]) ** 2, axis=1))) / voxel**2
    rounds = int(np.ceil(2.0 * WAVES**2 / (FILTER_STEP * variance * FILTER_STEPS)))
    wide = int(np.ceil(2.0 * ALONG_MEMBERS**2 / variance))
    result = vertices.copy()
    for _ in range(rounds):
        before = result
        for _ in range(FILTER_STEPS):
            result = result + FILTER_STEP * (mean @ result - result)
        normals = _normals(before, faces)
        inward = np.einsum("vd,vd->v", result - before, normals)
        for _ in range(wide):
            inward = mean @ inward
        shift = result - inward[:, None] * normals - vertices
        length = np.linalg.norm(shift, axis=1)[:, None]
        result = vertices + shift * np.minimum(1.0, LARGEST_SHIFT * voxel / np.maximum(length, 1e-300))
    return result


def _normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.stack([np.bincount(faces.ravel(), np.repeat(normal[:, axis], 3), minlength=len(vertices))
                      for axis in range(3)], axis=1)
    return total / np.maximum(np.linalg.norm(total, axis=1), 1e-300)[:, None]


def with_member_volume(design: np.ndarray, material: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Move the surface of *design* until every stretch of a member has the *material* of its voxels.

    *design* is a distance in voxels, positive inside, on samples with one more on each side than those of the
    voxels, and one or two samples per voxel. *material* is the density of the voxels, and *region* marks those that
    count.
    """
    samples = (design.shape[0] - 3) // (material.shape[0] - 1)  # per voxel
    centers = (slice(1, -1, samples),) * 3
    member = region & (material >= FAINT)
    if not member.any():
        return design
    wanted = np.where(member, material, 0.0)
    to_member, nearest = distance_transform_edt(~member, return_indices=True)
    beside = region & ~member & (to_member < BESIDE)
    place = tuple(index[beside] for index in nearest)
    along = _along_members(member)
    weight = np.maximum(gaussian_filter(member.astype(float), 1.0), 1e-9)
    # Where the samples are, counted in voxels
    places = np.meshgrid(*((np.arange(count) - 1.0) / samples for count in design.shape), indexing="ij", sparse=True)

    def of_members(values: np.ndarray) -> np.ndarray:
        """The *values* of the voxels of a member and of those beside it, summed over a stretch of the member."""
        result = np.where(member, values, 0.0)
        np.add.at(result, place, values[beside])
        result = result[member]
        for _ in range(int(np.ceil(3.0 * ALONG_MEMBERS**2))):
            result = along @ result
        return result

    def moved(move: np.ndarray) -> np.ndarray:
        smooth = gaussian_filter(np.where(member, move, 0.0), 1.0) / weight
        return design + _at_samples(np.where(to_member < 2.0 * BESIDE, smooth, 0.0), places)

    move = np.zeros(material.shape)
    for _ in range(STEPS):
        present = moved(move)
        share = _mean_of_voxels(np.clip(samples * present + 0.5, 0.0, 1.0), samples)[centers]
        surface = of_members(_mean_of_voxels((np.abs(present) < 0.5).astype(np.float32), samples)[centers])
        step = np.where(surface > LEAST_SURFACE, of_members(wanted - share) / np.maximum(surface, LEAST_SURFACE), 0.0)
        move[member] = np.clip(move[member] + np.clip(step, -LARGEST_STEP, LARGEST_STEP), -LARGEST_MOVE, LARGEST_MOVE)
    return moved(move)


def with_least_thickness(design: np.ndarray, part: np.ndarray, layers: np.ndarray | None, step: float,
                         *, extruded: bool = False) -> np.ndarray:
    """The *design* with thin members made thicker, where they lie in the *part* and outside of the *layers*.

    All fields are distances in voxels, positive inside, on samples with the distance *step*.
    """
    minimum = PROFILE_DEPTH if extruded else LEAST_DEPTH
    reach = int(TO_MIDDLE / step + 1e-6)
    around = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"))
    ball = np.sum(around**2, axis=0) <= (TO_MIDDLE / step) ** 2 + 1e-6
    for _ in range(THICKENING_STEPS):
        solid = np.minimum(design, part)
        if layers is not None:
            solid = np.maximum(solid, layers)
        depth = maximum_filter(solid, footprint=ball, mode="nearest")
        lift = np.maximum(minimum - depth, 0.0) * np.clip((depth - TRACE) / (REAL_MEMBER - TRACE), 0.0, 1.0)
        inside = solid > 0.0
        if not lift[inside].any():
            break
        # Outside, the depth is that of the closest member.
        away, closest = distance_transform_edt(~inside, return_indices=True)
        lift = np.where(step * away < TO_MIDDLE, lift[tuple(closest)], 0.0)
        design = design + gaussian_filter(lift, 0.5 / step).astype(np.float32)
    return design


def _along_members(member: np.ndarray) -> sparse.csr_matrix:
    """One step of a diffusion between the voxels of the members. It never crosses from one to another."""
    number = np.full(member.shape, -1)
    number[member] = np.arange(np.count_nonzero(member))
    pairs = []
    for axis in range(3):
        first, second = (np.moveaxis(number, axis, 0)[part].ravel() for part in (slice(None, -1), slice(1, None)))
        both = (first >= 0) & (second >= 0)
        pairs.append(np.stack([first[both], second[both]]))
    first, second = np.concatenate(pairs, axis=1)
    count = np.count_nonzero(member)
    links = sparse.csr_matrix((np.full(len(first), 1.0 / 6.0), (first, second)), shape=(count, count))
    links = links + links.T
    return (links + sparse.diags(1.0 - np.asarray(links.sum(axis=1)).ravel())).tocsr()


def _mean_of_voxels(values: np.ndarray, samples: int) -> np.ndarray:
    """The mean over a voxel around every sample, by the trapezoidal rule."""
    if samples == 2:
        for axis in range(3):
            values = convolve1d(values, [0.25, 0.5, 0.25], axis=axis, mode="nearest")
    return values


def _at_samples(values: np.ndarray, places: list[np.ndarray]) -> np.ndarray:
    shape = np.broadcast_shapes(*(place.shape for place in places))
    return map_coordinates(values, [np.broadcast_to(place, shape) for place in places], order=1, mode="nearest",
                           output=np.float32)


__all__ = ["with_least_thickness", "with_member_volume", "without_waves"]
