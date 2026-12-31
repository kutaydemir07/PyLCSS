# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Remove the steps of the voxels from a design, and join it smoothly with its non-design layers.

Lengths are in voxels here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from .rolled_edges import SMALL_RADIUS
from .triangle_distance import TriangleDistance

# Standard deviation of the filter
SMOOTHING_WIDTH = 1.0
FILTER_PASSES = 3
# Between the design and its non-design layers: the difference of the two distances at which the rounding
# starts, and the angle between the surfaces from which it is complete
UNION_SIZE, UNION_ANGLE = 5.0, np.radians(60.0)
# The same for a design whose transitions add to its mass. On a bracket with three preserved bodies, 2 instead of 3
# voxels saved 5 % of the mass with the same stress and stiffness.
SMALL_UNION_SIZE = 2.0
# At a sharp edge the design goes on this far outside the part, and gets farther away from it by this share of
# the distance from the edge. A surface that only touches a face could not be cut with it.
DEPTH = 1.0
SLOPE = 0.3
LARGEST_DEPTH = 5.0
# A surface of the design that runs along a face of the part up to this far below it moves onto the face. The
# density filter sees void outside the part, so the density is too small there. The surface is as before from
# the second distance on.
CLOSE, SEPARATE = 1.2, 2.2
# Up to the first distance from the faces with loads and supports the design has no round edges, and from the
# second on it has.
SHARP, ROUNDED = 1.0, 2.5
# The layers are measured this deep in the part, and are not deeper than this in their distance field. The
# field then ends inside a bore, and does not leave a thin channel in its middle.
MEASURED_DEPTH, LAYER_DEPTH = 0.25, 3.0
FACES_AT_A_CORNER = 3
# Width of the collar around the rims of the layers, which the rounded edges take off again, and the distances
# from a rim between which it ends. The collars of two rims must not leave a groove between them. A layer that is
# added to the surface needs none: on a bracket with four small bolt seats, collars were 7 % of the mass.
COLLAR, COLLAR_START, COLLAR_END = SMALL_RADIUS, 1.5, 3.0
# The edges of a design are rounded up to the first distance from it. From the second one on, where only a layer is,
# they are not.
BESIDE_DESIGN, AWAY_FROM_DESIGN = 2.0, 4.0
# A layer that is added to the surface as it is: up to the second distance from the design the surface lies this far
# outside of it, and farther away it goes into the layer with this slope and ends there. It crosses the faces of the layer and never
# runs along them. Between two faces that nearly coincide a CAD body gets slivers, which have no mesh.
OUTSIDE_LAYER, NEXT_TO_DESIGN, INTO_LAYER = 0.15, 1.0, 0.65
# A bore or a slot of the part is filled if a ball of this radius does not fit in it, and cut out again with the part.
# Between the surfaces that go on outside of its walls there would be a gap that is too thin for smooth faces.
NARROW = 2.5
# In the corner between two walls the ball leaves out places that are closer to a wall than this share of its radius.
IN_CORNER = 0.35
# The distances are exact up to here.
DISTANCE_BAND = UNION_SIZE + 1.0


def without_steps(distance: np.ndarray) -> np.ndarray:
    """A low-pass filter for a design with this signed *distance* in each voxel. Its surface is at 0.5 then.

    The filter works on the share of each voxel that is material. Densities would not do: a thin wall can
    be only a little denser than the level, and would get lost.
    One Gaussian would still make it thinner. The repeated filter gives back what the ones before took
    from longer waves (Van Cittert 1931). It leaves 2 % of a wave of 2 voxels, 30 % of one of 3 and 92 %
    of one of 6.
    """
    rest = np.clip(distance + 0.5, 0.0, 1.0)
    result = np.zeros_like(rest)
    for _ in range(FILTER_PASSES):
        passed = gaussian_filter(rest, SMOOTHING_WIDTH, mode="constant")
        result += passed
        rest -= passed
    return result


def distance_to_level(vertices: np.ndarray, faces: np.ndarray, axes: Sequence[np.ndarray],
                      voxel: float) -> np.ndarray:
    """Signed distance to a closed mesh on a grid, positive inside."""
    return TriangleDistance(vertices, faces).on_grid(axes, band=DISTANCE_BAND * voxel) / np.float32(voxel)


def depth_in_layers(layers: tuple[np.ndarray, np.ndarray], part: tuple[np.ndarray, np.ndarray],
                    part_distance: np.ndarray, axes: Sequence[np.ndarray], voxel: float, tolerance: float,
                    extrusion_axis: int | None, collar: bool = True) -> np.ndarray:
    """Signed distance to the border between the non-design *layers* and the rest of the part, positive in
    the layers. Both are meshes, and *part_distance* is the distance to the part on the grid.

    The faces of the part do not count as a border. In front of them the field goes on as it is just below
    them, so a surface made from it crosses the faces and can be cut with them. Near the rims, where the
    border meets these faces, the layers get a *collar*. The rounded edge is made of it, not of the layers.
    """
    vertices, faces = layers
    to_part = TriangleDistance(*part)
    border = np.abs(to_part.at_points(vertices[faces].mean(axis=1))) > tolerance
    near = part_distance > -DISTANCE_BAND
    result = np.full(part_distance.shape, -DISTANCE_BAND, dtype=np.float32)
    if not border.any():
        result[near] = LAYER_DEPTH
        return result
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)[near]
    measured = _below_faces(points, to_part, part_distance[near] * voxel, MEASURED_DEPTH * voxel, tolerance)
    distance = np.abs(TriangleDistance(vertices, faces[border]).at_points(measured)) / voxel
    distance = np.where(TriangleDistance(vertices, faces).at_points(measured) > 0.0, distance, -distance)
    rims = _rims(vertices, faces, border, 0.25 * voxel, extrusion_axis) if collar else ()
    if len(rims):
        to_rim = cKDTree(rims).query(points, distance_upper_bound=COLLAR_END * voxel, workers=-1)[0] / voxel
        distance += COLLAR * np.clip((COLLAR_END - to_rim) / (COLLAR_END - COLLAR_START), 0.0, 1.0)
    result[near] = np.minimum(distance, LAYER_DEPTH)
    return result


def _below_faces(points: np.ndarray, part: TriangleDistance, distance: np.ndarray, depth: float,
                 tolerance: float) -> np.ndarray:
    """The *points*, but at least about this *depth* below all faces of the part."""
    result = points.copy()
    moved = np.flatnonzero(distance < depth)
    distance = distance[moved]
    # Below one face the point can be on another one, next to the edge between them.
    for _ in range(FACES_AT_A_CORNER):
        place = result[moved]
        on_face = np.abs(distance) <= tolerance
        closest = part.closest_points(place[~on_face])
        place[~on_face] = closest + (place[~on_face] - closest) * (depth / distance[~on_face])[:, None]
        slope = np.stack([part.at_points(place[on_face] + side) - part.at_points(place[on_face] - side)
                          for side in tolerance * np.eye(3)], axis=-1)
        place[on_face] += depth * slope / np.maximum(np.linalg.norm(slope, axis=1), tolerance)[:, None]
        result[moved] = place
        distance = part.at_points(place)
        shallow = distance < 0.5 * depth
        moved, distance = moved[shallow], distance[shallow]
        if not len(moved):
            break
    return result


def _rims(vertices: np.ndarray, faces: np.ndarray, border: np.ndarray, spacing: float,
          extrusion_axis: int | None) -> np.ndarray:
    """Points on the edges between the triangles of the *border* and the others.

    The edges at the two ends of an extruded design do not count, because they are not rounded.
    """
    edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1), axis=-1).reshape(-1, 2)
    triangle = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort(edges.T)
    edges, triangle = edges[order], triangle[order]
    first = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    one, other = triangle[first], triangle[first + 1]
    rim = border[one] != border[other]
    if extrusion_axis is not None:
        face = np.where(border[one], other, one)
        corners = vertices[faces[face]]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        rim &= np.abs(normal[:, extrusion_axis]) < 0.5 * np.linalg.norm(normal, axis=1)
    start, end = np.moveaxis(vertices[edges[first[rim]]], 1, 0)
    count = np.ceil(np.linalg.norm(end - start, axis=1) / spacing).astype(int) + 1
    edge = np.repeat(np.arange(len(count)), count)
    place = np.arange(len(edge)) - np.repeat(np.cumsum(count) - count, count)
    return start[edge] + (place / np.maximum(count[edge] - 1, 1))[:, None] * (end - start)[edge]


class Transition:
    """Joins the distance field of a design with a given shape in a rounded transition.

    The transition is the quadratic smooth maximum of Quilez, https://iquilezles.org/articles/smin.
    Alone it also changes surfaces that only run along each other, so it is scaled with the angle
    between them, as in Gourmel et al., "A gradient-based implicit blend", ACM Trans. Graph. 32(2), 2013.
    """

    def __init__(self, design: np.ndarray, shape: np.ndarray, step: float, extrusion_axis: int | None,
                 union_size: float = UNION_SIZE) -> None:
        """*step* is the distance of the samples. The two ends of an extruded design do not count."""
        self.shape, self.union_size = shape, union_size
        # Distance fields have creases halfway between two surfaces, which must not show in the transition.
        slopes = [np.stack(np.gradient(gaussian_filter(field, 1.0 / step), step)) for field in (design, shape)]
        if extrusion_axis is not None:
            for slope in slopes:
                slope[extrusion_axis] = 0.0
        cosine = np.einsum("dijk,dijk->ijk", *slopes)
        self._facing = np.clip((1.0 - cosine) / (1.0 - np.cos(UNION_ANGLE)), 0.0, 1.0)
        self._parallel = np.clip(cosine, 0.0, 1.0) ** 8

    def on_faces(self, design: np.ndarray) -> np.ndarray:
        """The design with the surfaces that run closely below a face of the shape moved onto it."""
        below = self.shape - design
        lift = CLOSE * np.clip((SEPARATE - below) / (SEPARATE - CLOSE), 0.0, 1.0)
        return design + self._parallel * lift

    def union(self, design: np.ndarray) -> np.ndarray:
        """The design together with the shape, as one surface."""
        return np.maximum(design, self.shape) + self._facing * _rounding(design - self.shape, self.union_size)

    def sharp_near(self, rounded: np.ndarray, design: np.ndarray, to_sharp_faces: np.ndarray | None,
                   sharp: np.ndarray | float = 0.0) -> np.ndarray:
        """The *rounded* field, but near the sharp faces the *design* with sharp edges. *sharp* is the share of them
        in other places."""
        if to_sharp_faces is not None:
            # All of a bore counts as near its wall. The surface then fills the bore and leaves no thin channel in it.
            near = (ROUNDED - to_sharp_faces + np.maximum(-self.shape, 0.0)) / (ROUNDED - SHARP)
            sharp = np.maximum(np.clip(near, 0.0, 1.0), sharp)
        if not np.any(sharp):
            return rounded
        cut = np.minimum(design, self.shape + DEPTH + SLOPE * np.maximum(
            np.minimum(design, LARGEST_DEPTH) - self.shape, 0.0))
        return rounded + (cut - rounded) * sharp


def beside_design(design: np.ndarray) -> np.ndarray:
    """1 beside the *design*, a signed distance, and 0 away from it."""
    return np.clip((AWAY_FROM_DESIGN + design) / (AWAY_FROM_DESIGN - BESIDE_DESIGN), 0.0, 1.0)


def without_narrow_gaps(part: np.ndarray, step: float) -> np.ndarray:
    """The distance to the *part*, but with its narrow bores and slots filled. *step* is the distance of the samples."""
    open_space = part < -NARROW
    if not open_space.any():
        return part
    # Where the ball fits. Closer to the walls than its radius the samples are more accurate than this distance.
    filled = step * distance_transform_edt(~open_space) - NARROW
    gaps = (part < -IN_CORNER * NARROW) & (filled > 0.0)
    if not gaps.any():
        return part
    share = np.clip(2.0 - step * distance_transform_edt(~gaps) / NARROW, 0.0, 1.0)
    return part + (np.maximum(part, filled) - part) * share.astype(np.float32)


def ending_in_layers(kept: np.ndarray, design: np.ndarray) -> np.ndarray:
    """The depth *kept* in the layers for a surface that the layers are added to. It joins the *design* with them."""
    return kept + OUTSIDE_LAYER - INTO_LAYER * np.maximum(-design - NEXT_TO_DESIGN, 0.0)


def _rounding(difference: np.ndarray, size: float) -> np.ndarray:
    return 0.25 * size * np.maximum(1.0 - np.abs(difference) / size, 0.0) ** 2
