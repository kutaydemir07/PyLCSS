# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Remove the steps of the voxels from a design, and join it smoothly with its non-design layers.

Lengths are in voxels here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from .triangle_distance import TriangleDistance

# Standard deviation of the filter
SMOOTHING_WIDTH = 1.0
FILTER_PASSES = 3
# Difference of two distances at which the rounding starts, and the angle between the surfaces from which it
# is complete: between the design and its non-design layers, and at the edges with the faces of the part
UNION_SIZE, UNION_ANGLE = 5.0, np.radians(60.0)
EDGE_SIZE, EDGE_ANGLE = 4.0, np.radians(30.0)
# A transition ends this far behind the face, and gets deeper by this share of the distance from it. A
# surface that only touches a face could not be joined with it.
DEPTH = 1.0
SLOPE = 0.3
LARGEST_DEPTH = 5.0
# Two surfaces that run along each other closer than this cross in a ragged line. Their distance grows by
# this factor, so that they cross at a larger angle.
GRAZING_DISTANCE, GRAZING_FACTOR = 0.7, 3.0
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


class Transition:
    """Joins a distance field with a given shape in a rounded transition, which ends almost tangent to it.

    The transition is the quadratic smooth maximum of Quilez, https://iquilezles.org/articles/smin.
    Alone it also changes surfaces that only run along each other, so it is scaled with the angle
    between them, as in Gourmel et al., "A gradient-based implicit blend", ACM Trans. Graph. 32(2), 2013.
    """

    def __init__(self, design: np.ndarray, shape: np.ndarray, step: float, extrusion_axis: int | None) -> None:
        """*step* is the distance of the samples. An extruded design gets no rounded edges at its two ends."""
        self.shape = shape
        # Distance fields have creases halfway between two surfaces, which must not show in the transition.
        slopes = [np.stack(np.gradient(gaussian_filter(field, 1.0 / step), step)) for field in (design, shape)]
        if extrusion_axis is not None:
            for slope in slopes:
                slope[extrusion_axis] = 0.0
        cosine = np.einsum("dijk,dijk->ijk", *slopes)
        square = np.prod([np.einsum("dijk,dijk->ijk", slope, slope) for slope in slopes], axis=0) - cosine**2
        self._facing = np.clip((1.0 - cosine) / (1.0 - np.cos(UNION_ANGLE)), 0.0, 1.0)
        self._parallel = np.clip(cosine, 0.0, 1.0) ** 8
        # This is 0 inside a thin wall too: its two sides are not an edge, so nothing is taken off there.
        self._crossing = np.clip(square / np.sin(EDGE_ANGLE) ** 2, 0.0, 1.0)

    def apart(self, design: np.ndarray) -> np.ndarray:
        """The design without surfaces that graze the shape."""
        distance = design - self.shape
        near = np.exp(-((distance / GRAZING_DISTANCE) ** 2))
        return design + (GRAZING_FACTOR - 1.0) * self._parallel * distance * near

    def union(self, design: np.ndarray) -> np.ndarray:
        """The design together with the shape."""
        design = self.apart(design)
        # Behind the transition the surface goes deeper into the shape. It crosses the face of the shape
        # at a small angle and does not run along it.
        inner = self.shape - DEPTH - SLOPE * np.maximum(self.shape - np.maximum(design, -LARGEST_DEPTH), 0.0)
        return np.maximum(design, inner) + self._facing * _rounding(design - inner, UNION_SIZE)

    def intersection(self, design: np.ndarray) -> np.ndarray:
        """The design with rounded edges where the shape cuts it. Behind them the surface goes outside."""
        design = self.apart(design)
        outer = self.shape + DEPTH + SLOPE * np.maximum(np.minimum(design, LARGEST_DEPTH) - self.shape, 0.0)
        return np.minimum(design, outer) - self._crossing * _rounding(design - outer, EDGE_SIZE)


def _rounding(difference: np.ndarray, size: float) -> np.ndarray:
    return 0.25 * size * np.maximum(1.0 - np.abs(difference) / size, 0.0) ** 2
