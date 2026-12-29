# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Displacements of a grid of 8-node hexahedra without assembling its stiffness matrix.

Conjugate gradients with a multigrid cycle as the preconditioner, as in Amir, Aage and Lazarov
(2014), https://doi.org/10.1007/s00158-013-1015-5.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np

from .grid_kernels import (
    advance,
    inner_products,
    kernel_threads,
    stiffness_product,
    strain_energy_products,
    turn,
)
from .multigrid import COARSEST_ELEMENTS, Grid

MAXIMUM_ITERATIONS = 5000


class MatrixFreeElasticity:
    """Stiffness operator of a grid with its supports; the material can change per element.

    *tolerance* is the relative error of the displacements in the energy norm.
    Vectors have the degrees of freedom of pyMOTO: x, y, z of the first node, then of the second.
    """

    def __init__(self, domain: Any, constitutive: list[np.ndarray], fixed: np.ndarray, *,
                 tolerance: float = 1e-4, coarsest_elements: int = COARSEST_ELEMENTS,
                 cancel_callback: Callable[[], bool] | None = None) -> None:
        self.fixed = np.asarray(fixed, dtype=np.int64)
        self.tolerance = float(tolerance)
        self.cancel_callback = cancel_callback
        supports = np.zeros(3 * domain.nnodes, dtype=bool)
        supports[self.fixed] = True
        self.grid = Grid((domain.nelx, domain.nely, domain.nelz), domain.element_size,
                         constitutive, supports.reshape(-1, 3).T.ravel(), coarsest_elements)
        self.statistics = {
            "backend": "Matrix-free conjugate gradients with geometric multigrid",
            "solves": [], "setup_seconds": 0.0}

    def update(self, scales: np.ndarray) -> None:
        """Use the material [term, element]."""
        started = perf_counter()
        values = np.array(np.atleast_2d(scales), dtype=float, order="C")
        if np.array_equal(values, getattr(self.grid, "scales", None)):
            return
        if values.shape != (len(self.grid.blocks), self.grid.elements):
            raise ValueError("The material needs one value per element of the grid.")
        if not np.isfinite(values).all():
            raise ValueError("The element stiffness contains values that are not finite. "
                             "Check the material and the densities of this design.")
        self.grid.update(values)
        self.statistics["setup_seconds"] += perf_counter() - started

    def _free(self, vector: np.ndarray) -> np.ndarray:
        """The x values of all nodes, then y and z, with zeros at the supports."""
        values = np.asarray(vector, dtype=float).reshape(-1, 3).T.flatten()
        values[self.grid.fixed] = 0.0
        return values

    def _multiply(self, vector: np.ndarray, result: np.ndarray) -> np.ndarray:
        stiffness_product(self.grid.shape, self.grid.blocks, self.grid.scales, vector, result)
        result[self.grid.fixed] = 0.0
        return result

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        """Forces of a displacement at the free nodes; the supports stay at rest."""
        values = self._free(vector)
        return _by_node(self._multiply(values, np.empty_like(values)))

    def solve(self, load: np.ndarray, initial: np.ndarray | None = None) -> np.ndarray:
        """Displacements of a load, from the *initial* ones of a similar design."""
        started = perf_counter()
        force = self._free(load)
        if not np.isfinite(force).all():
            raise ValueError("The load contains values that are not finite.")
        solution = np.zeros_like(force) if initial is None else self._free(initial)
        iterations, error = 0, 0.0
        if not force.any():
            solution[:] = 0.0
        else:
            for _attempt in range(3):
                count, error, residual = self._iterate(force, solution, MAXIMUM_ITERATIONS - iterations)
                iterations += count
                # The iteration updates the residual. On a nearly disconnected design it can
                # drift from the true one: start again from the solution.
                size = float(np.linalg.norm(residual))
                residual += self._multiply(solution, np.empty_like(force)) - force
                if error <= self.tolerance and np.linalg.norm(residual) <= max(
                        0.1 * size, 1e-12 * float(np.linalg.norm(force))):
                    break
            else:
                raise RuntimeError(
                    f"The displacements did not converge: relative error {error:.3g} "
                    f"after {iterations} iterations.")
        self.statistics["solves"].append({
            "seconds": perf_counter() - started, "iterations": iterations, "relative_error": error})
        return _by_node(solution)

    def _iterate(self, force: np.ndarray, solution: np.ndarray, limit: int,
                 ) -> tuple[int, float, np.ndarray]:
        """Improve the solution by conjugate gradients; return the iterations, the relative error
        and the residual.

        The error is measured in the energy norm, with the preconditioner in place of the inverse
        stiffness matrix. Compliance and sensitivities depend on this error. The norm of the
        residual says little about it, because void elements are a billion times softer than solid
        ones (Arioli 2004, https://doi.org/10.1007/s00211-003-0500-y).
        """
        product = np.empty_like(force)
        residual = force - self._multiply(solution, product)
        single = residual.astype(np.float32)
        direction = np.zeros_like(force)
        length = decrease = 0.0
        error = np.inf
        for iteration in range(limit + 1):
            preconditioned = self.grid.cycle(single)
            following, change = inner_products(preconditioned, residual, product)
            work = inner_products(solution, force, force)[0]
            error = math.sqrt(max(following, 0.0) / work) if work > 0.0 else np.inf
            if error <= self.tolerance or following <= 0.0 or iteration == limit:
                break
            if self.cancel_callback is not None and self.cancel_callback():
                raise InterruptedError("Cancelled.")
            # Polak-Ribiere form: it allows for the rounding of the single-precision cycle.
            turn(-length * change / decrease if iteration else 0.0, preconditioned, direction)
            decrease = following
            length = decrease / inner_products(direction, self._multiply(direction, product), product)[0]
            advance(length, direction, product, solution, residual, single)
        return iteration, error, residual

    def gradient(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Derivative of left . f for K u = f = constant, with respect to the material."""
        return -strain_energy_products(
            self.grid.shape, self.grid.blocks, self._free(left), self._free(right))


def _by_node(vector: np.ndarray) -> np.ndarray:
    """x, y, z of the first node, then of the second."""
    return vector.reshape(3, -1).T.ravel()


def prepare_kernels() -> None:
    """Load the compiled loops. After an installation they are compiled first, about half a minute."""
    from .pymoto_runtime import import_pymoto

    domain = import_pymoto().VoxelDomain(8, 8, 8)
    load = np.zeros(3 * domain.nnodes)
    load[-1] = 1.0
    model = MatrixFreeElasticity(domain, cubic_constitutive_basis(), np.arange(3 * 81))
    model.update(np.outer([1.35, 0.58, 0.38], np.ones(domain.nel)))
    with kernel_threads():
        displacement = model.solve(load)
        model.gradient(displacement, displacement)


def cubic_constitutive_basis():
    """Voigt basis tensors whose weights are a cubic material's C11, C12, C44."""
    c11, c12, c44 = np.zeros((3, 6, 6))
    c11[:3, :3] = np.eye(3)
    c12[:3, :3] = np.ones((3, 3))-np.eye(3)
    c44[3:, 3:] = np.eye(3)
    return np.array([c11, c12, c44])


def make_elastic_solve_module(pym):
    class ElasticSolve(pym.Module):
        """Solve K(material) u = f for one load case.

        Without ``constitutive`` the material is one isotropic modulus per
        element. With it, the material holds one weight per basis tensor and
        element, and the sensitivity has the same shape.
        """
        def __init__(self, domain, force, fixed, poisson, cancel_callback=None,
                     elasticity=None, constitutive=None):
            from pymoto.modules.assembly import get_D
            super().__init__()
            self.force = np.asarray(force, dtype=float).copy()
            basis = [get_D(1., poisson, '3d')] if constitutive is None else list(constitutive)
            self.single_basis = len(basis) == 1
            self.elasticity = (elasticity if elasticity is not None else
                MatrixFreeElasticity(domain, basis, fixed, cancel_callback=cancel_callback))
            if len(self.elasticity.fixed):
                self.force[self.elasticity.fixed] = 0.0
            self.solution = self.adjoint = None

        def __call__(self, material, force=None):
            # A second input is a load that depends on the design (gravity).
            self.dynamic_force = force is not None
            if self.dynamic_force:
                self.force = np.asarray(force, dtype=float).copy()
                if len(self.elasticity.fixed):
                    self.force[self.elasticity.fixed] = 0.0
            self.elasticity.update(material)
            self.solution = self.elasticity.solve(self.force, self.solution)
            return self.solution

        def _sensitivity(self, derivative):
            derivative = np.asarray(derivative, dtype=float).copy()
            if len(self.elasticity.fixed):
                derivative[self.elasticity.fixed] = 0.0
            factor = float(derivative@self.force/max(self.force@self.force, 1e-30))
            if np.linalg.norm(derivative-factor*self.force) <= 1e-12*max(np.linalg.norm(derivative), 1e-30):
                adjoint = factor*self.solution
            else:
                adjoint = self.adjoint = self.elasticity.solve(derivative, self.adjoint)
            gradient = self.elasticity.gradient(adjoint, self.solution)
            material_gradient = gradient[0] if self.single_basis else gradient
            if getattr(self, "dynamic_force", False):
                force_gradient = np.asarray(adjoint, dtype=float).copy()
                if len(self.elasticity.fixed):
                    force_gradient[self.elasticity.fixed] = 0.0
                return [material_gradient, force_gradient]
            return [material_gradient]
    return ElasticSolve
