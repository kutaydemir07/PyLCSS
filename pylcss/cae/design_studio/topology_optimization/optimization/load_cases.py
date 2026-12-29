# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Supports and forces on the nodes of the voxel grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from ..models.study import BoundaryMesh, LoadCase, VoxelBC
from .boundary_sampling import sample_boundary
from .problem import TopologyOptVoxelProblem
from .pymoto_runtime import PyMotoDomain


@dataclass
class StructuralCase:
    """One load case with its nodal forces."""

    name: str
    weight: float
    force: np.ndarray
    # Weight of the design under gravity: nodal forces = operator @ densities
    gravity: Any = None


def _box_nodes(domain: PyMotoDomain, box: tuple[float, ...]) -> np.ndarray:
    """The nodes nearest to a box in fractions of the grid."""
    slices = []
    for axis in range(3):
        count = domain.nodes.shape[axis] - 1
        low, high = (int(round(float(value) * count)) for value in box[2 * axis: 2 * axis + 2])
        slices.append(slice(low, high + 1))
    return domain.nodes[tuple(slices)]


def _boundary_nodes(domain: PyMotoDomain, boundary: BoundaryMesh) -> tuple[np.ndarray, Any]:
    """The nodes nearest to the samples of a surface or line, and the force of each sample."""
    resolution = np.asarray(domain.nodes.shape) - 1
    points, forces = sample_boundary(boundary, resolution)
    indices = np.clip(np.rint(points * resolution).astype(int), 0, resolution)
    return domain.nodes[tuple(indices.T)], forces


def _tributary_weights(shape: tuple[int, ...]) -> np.ndarray:
    """Share of each node of a block: an inner node touches twice as many elements per axis."""
    weights = np.ones(shape)
    for axis, count in enumerate(shape):
        line = np.ones(count)
        line[1:-1] = 2.0
        weights = weights * line.reshape([count if i == axis else 1 for i in range(len(shape))])
    return weights / weights.sum()


def supported_dofs(domain: PyMotoDomain, conditions: VoxelBC) -> np.ndarray:
    """Fixed degrees of freedom; node n has 3n, 3n+1 and 3n+2 for X, Y and Z."""
    fixed = [np.empty(0, dtype=np.int64)]
    for *box, directions in conditions.fixed_boxes:
        nodes = _box_nodes(domain, tuple(box)).ravel()
        fixed += [3 * nodes + direction for direction in directions]
    for boundary in conditions.boundary_supports:
        nodes, _ = _boundary_nodes(domain, boundary)
        fixed += [3 * nodes + direction for direction in boundary.fixed_dofs]
    return np.unique(np.concatenate(fixed)).astype(np.int64)


def nodal_forces(domain: PyMotoDomain, case: LoadCase) -> np.ndarray:
    """The forces of a case on the nodes, without its accelerations."""
    force = np.zeros((domain.nnodes, 3))
    for boundary in case.boundary_forces:
        nodes, forces = _boundary_nodes(domain, boundary)
        np.add.at(force, nodes, forces)
    for box in case.box_forces:
        nodes = _box_nodes(domain, box[:6])
        shares = _tributary_weights(nodes.shape).ravel()
        np.add.at(force, nodes.ravel(), shares[:, None] * np.asarray(box[6:9], dtype=float))
    return force.ravel()


def combined_compliance(weights: Sequence[float], compliances: Sequence[float], exponent: float) -> float:
    """P-norm of the weighted compliances of the load cases; an ``exponent`` of 1 is the weighted sum."""
    return float(np.linalg.norm(np.multiply(weights, compliances), ord=exponent))


def _gravity_operator(
    domain: PyMotoDomain, acceleration: np.ndarray, mass_density: float, fixed: np.ndarray,
) -> sparse.csr_matrix:
    """An element of density x weighs ``x * rho * V * a``; each of its nodes carries an eighth."""
    conn = np.asarray(domain.conn, dtype=np.int64)
    elements, nodes = conn.shape
    share = mass_density * float(np.prod(domain.element_size)) / nodes
    columns = np.repeat(np.arange(elements), nodes)
    free = np.ones(3 * domain.nnodes)
    free[fixed] = 0.0
    matrix = sparse.csr_matrix((3 * domain.nnodes, elements))
    for direction in np.flatnonzero(acceleration):
        rows = 3 * conn.ravel() + direction
        values = np.full(conn.size, share * acceleration[direction]) * free[rows]
        matrix += sparse.csr_matrix((values, (rows, columns)), shape=matrix.shape)
    return matrix


def structural_cases(
    domain: PyMotoDomain, problem: TopologyOptVoxelProblem, fixed: np.ndarray,
) -> list[StructuralCase]:
    """The load cases of a study; forces on supported directions go into the support."""
    if not problem.bc.load_cases:
        raise ValueError("Topology optimization needs a load that is not zero.")
    if not len(fixed):
        raise ValueError("Topology optimization needs at least one support.")
    cases = []
    for case in problem.bc.load_cases:
        force = nodal_forces(domain, case)
        loaded = bool(np.any(force))
        force[fixed] = 0.0
        acceleration = np.sum([(0.0, 0.0, 0.0), *case.accelerations], axis=0)
        gravity = None
        if np.any(acceleration):
            if problem.is_lattice:
                raise ValueError("Lattice optimization does not support gravity loads.")
            if not problem.mass_density > 0.0:
                raise ValueError("Gravity loads need a material density greater than zero.")
            gravity = _gravity_operator(domain, acceleration, problem.mass_density, fixed)
        elif loaded and not np.any(force):
            raise ValueError(
                f"{case.name}: the loads act only on supported nodes. Move them away from the "
                "supports or free that direction."
            )
        elif not loaded:
            raise ValueError(f"{case.name}: the loads give no force on the voxel mesh.")
        cases.append(StructuralCase(case.name, case.weight, force, gravity))
    if not any(np.any(case.force) for case in cases):
        raise ValueError(
            "Under its own weight alone, the empty design is optimal. "
            "Add a force, pressure or moment."
        )
    return cases
