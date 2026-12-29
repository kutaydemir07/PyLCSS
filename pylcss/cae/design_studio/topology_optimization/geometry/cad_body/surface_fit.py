# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Fit a surface to the recovered surface of an optimized design."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .bicubic import bending_matrix, sample_areas, sample_matrix

# Points on each side of a patch that are compared with the recovered surface
SAMPLES_PER_SIDE = 4
# Weight of the distance from the recovered surface to the fitted one; the other direction has 1.
REVERSE_WEIGHT = 0.5
ITERATIONS = 3
SOLVER_TOLERANCE = 1e-7
# A fit takes up to 25 steps. It takes hundreds if the surface folds, and is of no use then.
LARGEST_STEP_COUNT = 50


class SurfaceTarget:
    """A mesh of evenly spaced triangles, as points with a normal and an area."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        corners = vertices[faces]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals = np.zeros_like(vertices)
        for corner in range(3):
            np.add.at(normals, faces[:, corner], cross)
        self.points = vertices
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        self.areas = np.bincount(
            faces.ravel(), np.repeat(np.linalg.norm(cross, axis=1) / 6.0, 3), minlength=len(vertices))
        self.volume = float(np.einsum("ij,ij->", corners[:, 0], cross)) / 6.0
        self._tree = cKDTree(vertices)

    def distances(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance of each point to the plane of its nearest target point, and its normal."""
        _, nearest = self._tree.query(points, workers=-1)
        normals = self.normals[nearest]
        return np.einsum("ij,ij->i", points - self.points[nearest], normals), normals


def fit_surface(
    patch_points: sparse.csr_matrix,
    start: np.ndarray,
    target: SurfaceTarget,
    shortest_wave: float,
    extra_term: Callable[[np.ndarray], sparse.csr_matrix] | None = None,
) -> np.ndarray:
    """The unknowns *x* for which the patches ``patch_points @ x`` follow *target* smoothly.

    The surface is a thin-plate smoothing spline: it minimizes the squared distance to the target plus
    its bending energy times ``(shortest_wave / 2 pi)^4``. A wave of the length *L* keeps the share
    ``1 / (1 + (shortest_wave / L)^4)`` of its height. The optimization cannot make a shape shorter than
    the minimum member size; shorter waves are steps of the voxels. *extra_term* gives another quadratic
    form at the current unknowns.

    The energy alone makes thin members thinner, because it flattens their round sides. The surface
    therefore has to enclose the volume of the target. Its Lagrange multiplier acts like a pressure.
    """
    points = np.asarray(start, dtype=float)
    patches = (patch_points @ points).reshape(-1, 16, 3)
    samples = sample_matrix(patch_points, SAMPLES_PER_SIDE)
    areas = np.linalg.norm(sample_areas(patches, SAMPLES_PER_SIDE), axis=1)
    reverse_areas = REVERSE_WEIGHT * target.areas * areas.sum() / target.areas.sum()
    stiffness = (1.0 + REVERSE_WEIGHT) * (shortest_wave / (2.0 * np.pi)) ** 4
    bending = stiffness * bending_matrix(patch_points, patches)
    factor = None
    for _ in range(ITERATIONS):
        surface = samples @ points
        distance, normals = target.distances(surface)
        _, owner = cKDTree(surface).query(target.points, workers=-1)
        weight = areas + np.bincount(owner, reverse_areas, minlength=len(surface))
        wanted = areas[:, None] * (surface - distance[:, None] * normals)
        np.add.at(wanted, owner, reverse_areas[:, None] * target.points)
        matrix = (samples.T @ samples.multiply(weight[:, None]).tocsr() + bending).tocsc()
        if extra_term is not None:
            matrix = (matrix + extra_term(points)).tocsc()
        if factor is None:
            factor = splu(matrix, diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        points = _solve(matrix, samples.T @ wanted, points, factor.solve)
        pressure = sample_areas((patch_points @ points).reshape(-1, 16, 3), SAMPLES_PER_SIDE)
        volume = float(np.einsum("ij,ij->", samples @ points, pressure)) / 3.0
        slope = samples.T @ pressure
        inflated = _solve(matrix, slope, np.zeros_like(points), factor.solve)
        points += (target.volume - volume) / float(np.einsum("ij,ij->", slope, inflated)) * inflated
    return points


def _solve(matrix: sparse.csc_matrix, right: np.ndarray, start: np.ndarray,
           precondition: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Conjugate gradients for the three coordinates at once.

    The matrix changes little between two iterations of the fit, so the first factorization is a good
    preconditioner for all of them.
    """
    def dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->j", first, second)

    solution = np.array(start)
    residual = right - matrix @ solution
    direction = search = precondition(residual)
    energy = dot(residual, search)
    limit = SOLVER_TOLERANCE**2 * dot(right, precondition(right))
    for _ in range(LARGEST_STEP_COUNT):
        if np.all(energy <= limit):
            return solution
        image = matrix @ direction
        step = energy / np.maximum(dot(direction, image), 1e-300)
        solution += step * direction
        residual -= step * image
        search = precondition(residual)
        previous, energy = energy, dot(residual, search)
        direction = search + energy / np.maximum(previous, 1e-300) * direction
    raise RuntimeError("The smooth faces fold.")
