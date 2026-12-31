# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Round the edges between a design and the faces of its part like a ball that rolls along both.

The edge is then tangent to the design and to the face. All fields are signed distances on a grid,
positive in the material, and lengths are in voxels here.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .triangle_distance import TriangleDistance

# Radii of the ball. The smaller one is for the rims of the non-design layers, and for members that the larger
# one does not fit in.
SMALL_RADIUS, LARGE_RADIUS = 0.6, 1.2
RADII = SMALL_RADIUS, LARGE_RADIUS
# The larger ball counts from the first distance from a layer on, and fully from the second.
WITHOUT_LARGE_BALL, WITH_LARGE_BALL = 0.5, 3.0
# A ball does not fit in a member if it leaves out places that are this share of its radius below the surface.
# In a member that is thinner still, it leaves out the places that are farther from its center than this many radii.
# At an edge of 60 degrees or more all such places are reached. The ball counts up to the first distance from
# these places not at all, and from the second on fully.
LEFT_OUT, FARTHEST = 0.5, 2.2
WITHOUT_BALL, WITH_BALL = 1.0, 2.5
# The rounded edge is tangent to the face of the part and would only touch it. So the surface lies this far
# outside, which leaves an angle of 10 to 15 degrees. Behind the edge it gets away from the face, with the
# slope LEAVING from the second distance on, and stays at its distance from the third on.
TANGENT_DEPTH, LEAVING, LEAVING_WIDTH, LEFT = 0.02, 0.3, 1.0, 4.0
# It does so where the face of the part is closer than the surface of the design by this distance or more. The other
# side of a thin wall on the face must stay where it is.
CLOSER_TO_FACE = 0.5
# The fields are needed up to this far in front of the surfaces.
OUTSIDE = 1.5
# Standard deviation of the filter against the noise of the triangles, in samples
NOISE_WIDTH = 0.7
# Smallest difference between a sample and the level of a surface
CLEARANCE = 1e-4
# The intersection line of two surfaces: steps to find it, and largest distance that is left
LINE_STEPS, LINE_ACCURACY = 4, 0.02


class RolledEdges:
    """Cuts designs with a *part*; *step* is the distance of the samples."""

    def __init__(self, part: np.ndarray, step: float) -> None:
        self.part, self.step = part, step
        self._part_centers = [self._centers(part, radius) for radius in RADII]

    def rounding(self, design: np.ndarray, depth_in_layers: np.ndarray | None) -> np.ndarray:
        """What to add to the smaller one of the *design* and the part to get rounded edges.

        In front of the faces of the part the surface then goes on outside, so that it can be cut with them.
        The edges of the part itself stay as they are.
        """
        large = 1.0 if depth_in_layers is None else np.clip(
            (-depth_in_layers - WITHOUT_LARGE_BALL) / (WITH_LARGE_BALL - WITHOUT_LARGE_BALL), 0.0, 1.0)
        both = np.minimum(design, self.part)
        result = np.zeros_like(both)
        for radius, part_centers in zip(RADII, self._part_centers):
            centers = self._centers(both, radius)
            if centers is None or part_centers is None:
                continue
            line = self._line(design, radius)
            rounded = self._leaving(design, centers, line)
            edge = np.maximum(design, self.part) < radius
            edge &= both > -OUTSIDE
            points = np.argwhere(edge) * self.step
            reached = centers.at_points(points)
            if line is not None:
                distance = line.query(points, distance_upper_bound=radius + 2.0 * OUTSIDE, workers=-1)[0]
                reached = np.maximum(reached, np.where(np.isfinite(distance), -distance, -np.inf))
            change = np.minimum(reached - part_centers.at_points(points) + self.part[edge] - both[edge], 0.0)
            rounded[edge] += change
            left_out = np.zeros(both.shape, dtype=bool)
            left_out[edge] = (both[edge] > LEFT_OUT * radius) & (both[edge] + change < 0.0) | (
                (both[edge] > 0.0) & (reached < -FARTHEST * radius))
            share = 1.0 if radius == SMALL_RADIUS else large
            if left_out.any():
                share = share * np.clip((self.step * distance_transform_edt(~left_out) - WITHOUT_BALL)
                               / (WITH_BALL - WITHOUT_BALL), 0.0, 1.0)
            result += (rounded - result) * share
        return gaussian_filter(result, NOISE_WIDTH).astype(np.float32) + np.float32(TANGENT_DEPTH)

    def _leaving(self, design: np.ndarray, centers: TriangleDistance, line: cKDTree | None) -> np.ndarray:
        """How far the surface lies outside, from the way of the ball along the face to the edge."""
        result = np.zeros_like(design)
        near = (np.abs(self.part) < 2.0 * OUTSIDE) & (design > 0.0)
        behind = LEFT
        if line is not None:
            behind = np.minimum(line.query(centers.closest_points(np.argwhere(near) * self.step),
                                           distance_upper_bound=LEFT, workers=-1)[0], LEFT)
        result[near] = LEAVING * np.where(
            behind < LEAVING_WIDTH, behind**2 / (2.0 * LEAVING_WIDTH), behind - 0.5 * LEAVING_WIDTH)
        return result * np.clip((design - self.part) / CLOSER_TO_FACE, 0.0, 1.0)

    def _centers(self, field: np.ndarray, radius: float) -> TriangleDistance | None:
        """Distance to the places where the center of the ball can be, positive inside. None if it fits nowhere."""
        samples = np.where(np.abs(field - radius) < CLEARANCE, np.float32(radius - CLEARANCE), field)
        if samples.max() <= radius:
            return None
        vertices, faces, _, _ = marching_cubes(np.pad(samples, 1, constant_values=-1.0), radius)
        # The faces of scikit-image turn inward.
        return TriangleDistance((vertices - 1.0) * self.step, faces[:, ::-1])

    def _line(self, design: np.ndarray, radius: float) -> cKDTree | None:
        """Points one radius below both surfaces. The triangles cut off the edge there."""
        fields = (design, self.part)
        points = np.argwhere(np.maximum(np.abs(design - radius), np.abs(self.part - radius)) < self.step) * self.step
        start = points
        for _ in range(LINE_STEPS):
            slopes = np.stack([self._slope(field, points) for field in fields], axis=1)
            # The shortest way to both levels
            products = np.einsum("nij,nkj->nik", slopes, slopes) + 1e-3 * np.eye(2)
            ways = np.linalg.solve(products, self._below(fields, points, radius)[..., None])[..., 0]
            points = points - np.einsum("nij,ni->nj", slopes, ways)
        found = (np.abs(self._below(fields, points, radius)).max(axis=1, initial=0.0) < LINE_ACCURACY) & (
            np.linalg.norm(points - start, axis=1) < 3.0 * self.step)
        return cKDTree(points[found]) if found.any() else None

    def _below(self, fields: tuple[np.ndarray, ...], points: np.ndarray, radius: float) -> np.ndarray:
        return np.stack([self._at(field, points) - radius for field in fields], axis=-1)

    def _slope(self, field: np.ndarray, points: np.ndarray) -> np.ndarray:
        return np.stack([self._at(field, points + side) - self._at(field, points - side)
                         for side in 0.5 * self.step * np.eye(3)], axis=-1) / self.step

    def _at(self, field: np.ndarray, points: np.ndarray) -> np.ndarray:
        return map_coordinates(field, points.T / self.step, order=1, mode="nearest")
