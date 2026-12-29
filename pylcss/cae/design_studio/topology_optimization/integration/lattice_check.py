# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Stiffness of the generated lattice under the loads of the optimization.

The optimization sees the cells as a uniform material. That is exact for cells much smaller than the
part. The generated cells are larger, and those cut at the surface carry less, so the walls and struts
themselves are solved here on a fine voxel grid.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..models.study import LoadCase, VoxelBC
from ..optimization.grid_kernels import kernel_threads
from ..optimization.load_cases import combined_compliance, nodal_forces, supported_dofs
from ..optimization.matrix_free import MatrixFreeElasticity
from ..optimization.pymoto_runtime import import_pymoto

#: Voxels through a wall or strut, and the largest grid.
VOXELS_THROUGH_MEMBER = 2.5
FEWEST_VOXELS_THROUGH_MEMBER = 1.0
MOST_VOXELS = 700_000
#: Stiffness of an empty voxel over that of the material.
_EMPTY = 1e-6
#: Voxels with less material carry no load.
_LEAST_FILL = 0.05


def _overlap(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Share of each interval between ``coarse`` edges that lies in each interval between ``fine`` edges."""
    low = np.maximum(coarse[:-1, None], fine[None, :-1])
    high = np.minimum(coarse[1:, None], fine[None, 1:])
    return np.maximum(high - low, 0.0) / np.diff(coarse)[:, None]


def _filled(material: np.ndarray, box, bounds, shape) -> np.ndarray:
    """Filled share of every voxel of a grid over ``bounds``, from samples that divide ``box`` evenly."""
    share = np.asarray(material, dtype=np.float32)
    for axis in range(3):
        samples = np.linspace(box[0][axis], box[1][axis], share.shape[axis] + 1)
        voxels = np.linspace(bounds[0][axis], bounds[1][axis], shape[axis] + 1)
        weights = _overlap(samples, voxels).astype(np.float32)
        share = np.moveaxis(np.tensordot(weights, share, axes=(1, axis)), 0, axis)
    return share


def _grid(bounds, thickness: float) -> tuple[int, int, int] | None:
    """Voxels over ``bounds``, or None if there would be too few through ``thickness``."""
    span = np.asarray(bounds[1], dtype=float) - np.asarray(bounds[0], dtype=float)
    edge = max(thickness / VOXELS_THROUGH_MEMBER, float(np.cbrt(np.prod(span) / MOST_VOXELS)))
    if thickness < FEWEST_VOXELS_THROUGH_MEMBER * edge:
        return None
    return tuple(2 * max(2, round(0.5 * length / edge)) for length in span)


def _isotropic(poisson: float) -> np.ndarray:
    """Elasticity matrix for a Young's modulus of one."""
    shear = 0.5 / (1.0 + poisson)
    matrix = np.diag([2.0 * shear] * 3 + [shear] * 3)
    matrix[:3, :3] += 2.0 * shear * poisson / (1.0 - 2.0 * poisson)
    return matrix


def _nodal_material(domain, scales: np.ndarray) -> np.ndarray:
    """Mean filled share of the voxels around every node."""
    share = np.zeros(domain.nnodes)
    np.add.at(share, np.asarray(domain.conn), scales[:, None] / 8.0)
    return share


def _forces(domain, case: LoadCase, material: np.ndarray) -> np.ndarray:
    """Nodal forces of ``case`` on the walls and struts only; every load keeps its size."""
    total = np.zeros((domain.nnodes, 3))
    parts = [LoadCase(boundary_forces=[surface]) for surface in case.boundary_forces]
    parts += [LoadCase(box_forces=[box]) for box in case.box_forces]
    for part in parts:
        force = nodal_forces(domain, part).reshape(-1, 3)
        carried = force * material[:, None]
        size = np.linalg.norm(carried, axis=1).sum()
        if size <= 0.0:
            raise ValueError(f"{case.name}: no cell touches the loaded surface.")
        total += carried * (np.linalg.norm(force, axis=1).sum() / size)
    return total.ravel()


def _solve(filled: np.ndarray, bounds, boundary: VoxelBC, poisson: float) -> list[tuple[float, float]]:
    """Compliance and largest displacement of every load case for a Young's modulus of one."""
    edges = (np.asarray(bounds[1], dtype=float) - np.asarray(bounds[0], dtype=float)) / filled.shape
    domain = import_pymoto().VoxelDomain(*filled.shape, *edges)
    fixed = supported_dofs(domain, boundary)
    scales = np.empty(domain.nel)
    scales[domain.elements.ravel()] = filled.ravel()
    material = _nodal_material(domain, np.where(scales > _LEAST_FILL, scales, 0.0))
    solver = MatrixFreeElasticity(domain, [_isotropic(poisson)], fixed, tolerance=1e-3)
    solver.update(np.maximum(scales, _EMPTY)[None])
    solved = []
    for case in boundary.load_cases:
        force = _forces(domain, case, material)
        force[fixed] = 0.0
        displacement = solver.solve(force)
        moved = np.linalg.norm(displacement.reshape(-1, 3)[material > 0.0], axis=1)
        solved.append((float(force @ displacement), float(moved.max())))
    return solved


def generated_stiffness(loading: dict[str, Any], material: np.ndarray, box, bounds,
                        thickness: float) -> dict[str, Any] | None:
    """Compliance and largest displacement of the lattice under the load cases of the optimization.

    ``loading`` are the conditions and the elastic constants that the optimization stored, in fractions
    of ``bounds``. ``material`` marks the samples in the walls and struts, which divide ``box`` evenly.
    ``thickness`` is the median wall or strut in mm. The result is None if it is too thin for the grid.
    """
    counts = _grid(bounds, thickness)
    if counts is None:
        return None
    boundary = VoxelBC.from_dict(loading["boundary"])
    modulus, poisson = float(loading["youngs_modulus"]), float(loading["poissons_ratio"])
    fine = _filled(material, box, bounds, counts)
    halves = fine.reshape([size for count in counts for size in (count // 2, 2)])
    # The error falls with the square of the voxel edge, so two grids give the limit.
    with kernel_threads():
        results = [np.array(_solve(filled, bounds, boundary, poisson))
                   for filled in (fine, halves.mean(axis=(1, 3, 5)))]
    limit = (results[0] + (results[0] - results[1]) / 3.0) / modulus
    cases = [{"name": case.name, "compliance": float(compliance), "maximum_displacement": float(displacement)}
             for case, (compliance, displacement) in zip(boundary.load_cases, limit)]
    total = combined_compliance([case.weight for case in boundary.load_cases], limit[:, 0], loading["case_exponent"])
    return {"compliance": total, "structural_cases": cases}


__all__ = ["generated_stiffness"]
