# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Small pyMOTO modules used to assemble the topology network."""

from __future__ import annotations

import numpy as np

from .pymoto_runtime import import_pymoto


def _make_passive_clamp_module() -> type[object]:
    pym = import_pymoto()

    class _PassiveClamp(pym.Module):
        def __init__(
            self,
            active_mask: object,
            passive_density: object,
        ) -> None:
            super().__init__()
            self.active_mask = np.asarray(active_mask, dtype=bool)
            self.passive_density = np.asarray(passive_density, dtype=float)

        def __call__(self, x: object) -> np.ndarray:
            y = np.asarray(x, dtype=float).copy()
            y[~self.active_mask] = self.passive_density[~self.active_mask]
            return y

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            dx = np.asarray(dy, dtype=float).copy()
            dx[~self.active_mask] = 0.0
            return [dx]

    return _PassiveClamp


def _make_manufacturing_module() -> type[object]:
    """Apply grid shape controls with the corresponding adjoint sensitivities."""
    pym = import_pymoto()

    class _Manufacturing(pym.Module):
        def __init__(self, elements, source, active, fixed, problem):
            super().__init__()
            self.elements = elements
            self.active = active[elements]
            occupied = source[elements]
            state = np.where(self.active, 1, np.where(fixed[elements] > .5, 2, 0))
            self.fixed = fixed[elements]
            self.mirrors = [i for i, axis in enumerate("XYZ") if axis in problem.symmetry_axes]
            for axis in self.mirrors:
                if not np.array_equal(state, np.flip(state, axis)):
                    raise ValueError(f"Design space and preserved regions must be symmetric about the {'XYZ'[axis]} mid-plane.")
            self.extrusion = None if problem.extrusion_axis == "NONE" else "XYZ".index(problem.extrusion_axis)
            if self.extrusion is not None:
                oriented = np.moveaxis(state, self.extrusion, 0)
                occupied_sections = np.moveaxis(occupied, self.extrusion, 0).any(axis=(1, 2))
                sections = oriented[occupied_sections]
                if len(sections) and not np.all(sections == sections[0]):
                    raise ValueError("Extrusion requires a constant design and preserved cross-section along its axis.")
            direction = problem.draw_direction
            self.draw_axis = None if direction == "NONE" else "XYZ".index(direction[-1])
            self.reverse = direction.startswith("-")
            if self.draw_axis is not None:
                draw_state = self._orient(np.where(occupied, state, -1))
                material = draw_state >= 0
                before = np.maximum.accumulate(material, axis=0)
                after = np.maximum.accumulate(material[::-1], axis=0)[::-1]
                if np.any(before & after & ~material):
                    raise ValueError("Single draw requires a continuous design space along each pull line.")
                if np.any(material & (np.maximum.accumulate(draw_state, axis=0) > draw_state)):
                    raise ValueError("A preserved region obstructs the selected draw direction.")

        def _orient(self, array):
            oriented = np.moveaxis(array, self.draw_axis, 0)
            return oriented[::-1] if self.reverse else oriented

        def _linear_controls(self, array):
            for axis in self.mirrors:
                array = .5 * (array + np.flip(array, axis))
            if self.extrusion is not None:
                count = self.active.sum(axis=self.extrusion, keepdims=True)
                total = np.sum(np.where(self.active, array, 0.), axis=self.extrusion, keepdims=True)
                array = np.where(self.active, total / np.maximum(count, 1), array)
            return array

        def __call__(self, density):
            array = self._linear_controls(np.asarray(density)[self.elements])
            if self.draw_axis is not None:
                axis_density = self._orient(np.where(self.active, array, self.fixed))
                envelope = np.maximum.accumulate(axis_density, axis=0)
                indices = np.arange(len(axis_density))[:, None, None]
                latest = np.maximum.accumulate(np.where(axis_density == envelope, indices, 0), axis=0)
                self.draw_sources = np.take_along_axis(self._orient(self.elements), latest, axis=0)
                array = np.moveaxis(envelope[::-1] if self.reverse else envelope, 0, self.draw_axis)
            projected = np.empty_like(density)
            projected[self.elements] = array
            return projected

        def _sensitivity(self, derivative):
            gradient = np.asarray(derivative)[self.elements]
            if self.draw_axis is not None:
                gradient = np.bincount(self.draw_sources.ravel(), weights=self._orient(gradient).ravel(),
                                       minlength=self.elements.size)[self.elements]
                gradient[~self.active] = 0.
            result = np.empty_like(derivative)
            result[self.elements] = self._linear_controls(gradient)
            return [result]

    return _Manufacturing


def _make_volume_constraint_module() -> type[object]:
    """Build a mutable mean-density constraint for robust volume adaptation."""
    pym = import_pymoto()

    class _VolumeConstraint(pym.Module):
        def __init__(self, target_fraction: float) -> None:
            super().__init__()
            self.target_fraction = float(target_fraction)

        def __call__(self, density: object) -> float:
            values = np.asarray(density, dtype=float)
            self._size = max(int(values.size), 1)
            return float(10.0 * (np.mean(values) - self.target_fraction))

        def _sensitivity(self, derivative: object) -> list[np.ndarray]:
            scalar = float(np.asarray(derivative, dtype=float).reshape(-1)[0])
            return [np.full(self._size, 10.0 * scalar / self._size, dtype=float)]

    return _VolumeConstraint


def _make_concat_module() -> type[object]:
    """Concatenate N vectors of length nel into one length-N·nel vector.

    Used to aggregate per-load-case vm² fields into a single PNorm.
    Concatenation + PNorm is mathematically equivalent to a single PNorm
    over the union of all elemental stresses.
    """
    pym = import_pymoto()

    class _Concat(pym.Module):
        def __call__(self, *inputs: object) -> np.ndarray:
            self._shapes = [np.asarray(x).shape for x in inputs]
            self._sizes = [int(np.asarray(x).size) for x in inputs]
            return np.concatenate([np.asarray(x, dtype=float).ravel() for x in inputs])

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            dy_flat = np.asarray(dy, dtype=float).ravel()
            out = []
            offset = 0
            for sz, shape in zip(
                self._sizes,
                self._shapes,
                strict=True,
            ):
                out.append(dy_flat[offset : offset + sz].copy().reshape(shape))
                offset += sz
            return out

    return _Concat


def _make_heaviside_module() -> type[object]:
    """Build the smooth-Heaviside projection pyMOTO Module class.

    Three-field SIMP (Sigmund/Wang/Lazarov 2011): physical density =
    H_β(filtered density). The loop increases the mutable β toward its
    configured maximum between responses without rebuilding the network.
    """
    pym = import_pymoto()

    class _HeavisideProjection(pym.Module):
        def __init__(self, beta: float = 1.0, eta: float = 0.5) -> None:
            super().__init__()
            self.beta = float(beta)
            self.eta = float(eta)

        def __call__(self, x: object) -> np.ndarray:
            x_arr = np.asarray(x, dtype=float)
            self._x = x_arr
            beta = float(self.beta)
            eta = float(self.eta)
            if beta < 1e-6:
                return x_arr.copy()
            tanh_be = np.tanh(beta * eta)
            tanh_b1e = np.tanh(beta * (1.0 - eta))
            denom = tanh_be + tanh_b1e
            return (tanh_be + np.tanh(beta * (x_arr - eta))) / denom

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            dy_arr = np.asarray(dy, dtype=float)
            beta = float(self.beta)
            eta = float(self.eta)
            if beta < 1e-6:
                return [dy_arr.copy()]
            x = self._x
            tanh_be = np.tanh(beta * eta)
            tanh_b1e = np.tanh(beta * (1.0 - eta))
            denom = tanh_be + tanh_b1e
            dproj = beta * (1.0 - np.tanh(beta * (x - eta)) ** 2) / denom
            return [dy_arr * dproj]

    return _HeavisideProjection


def _make_simp_module() -> type[object]:
    """Build the modified-SIMP interpolation with a mutable exponent.

    ``property = minimum + (full - minimum) * rho^p``. The mutable exponent
    lets the iteration loop gradually penalize intermediate densities.

    With ``linear_below`` = rho_c > 0 the law is linear below rho_c,
    ``rho * rho_c^(p-1)``, and continuous there (Bruyneel & Duysinx 2005).
    Under gravity a power law makes the weight-to-stiffness ratio of a
    low-density element unbounded; the linear part keeps it finite.
    """
    pym = import_pymoto()

    class _SimpInterpolation(pym.Module):
        def __init__(
            self,
            minimum: float,
            full: float,
            penal: float = 3.0,
            linear_below: float = 0.0,
        ) -> None:
            super().__init__()
            self.minimum = float(minimum)
            self.full = float(full)
            self.penal = float(penal)
            self.linear_below = float(linear_below)

        def __call__(self, x: object) -> np.ndarray:
            # Densities are bounded away from zero by the optimizer's lower
            # bound, but a passive void clamp can sit at exactly 1e-3 and a
            # non-integer exponent has no real derivative at a negative base.
            x_arr = np.clip(np.asarray(x, dtype=float), 0.0, None)
            self._x = x_arr
            span = self.full - self.minimum
            penal, corner = float(self.penal), self.linear_below
            values = x_arr ** penal
            if corner > 0.0:
                values = np.where(x_arr > corner, values, x_arr * corner ** (penal - 1.0))
            return self.minimum + span * values

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            penal, corner = float(self.penal), self.linear_below
            span = self.full - self.minimum
            derivative = penal * span * self._x ** (penal - 1.0)
            if corner > 0.0:
                derivative = np.where(self._x > corner, derivative, span * corner ** (penal - 1.0))
            return [np.asarray(dy, dtype=float) * derivative]

    return _SimpInterpolation


def _make_body_force_module() -> type[object]:
    """Load of a case with gravity: ``f = f_fixed + G x``.

    ``G`` maps each element's physical density to the weight it puts on its
    nodes, so the load follows the design and its sensitivity is ``G^T``.
    """
    pym = import_pymoto()

    class _BodyForce(pym.Module):
        def __init__(self, gravity: object, fixed_force: np.ndarray) -> None:
            super().__init__()
            self.gravity = gravity
            self.fixed_force = np.asarray(fixed_force, dtype=float)

        def __call__(self, x: object) -> np.ndarray:
            return self.fixed_force + self.gravity @ np.asarray(x, dtype=float)

        def _sensitivity(self, df: object) -> list[np.ndarray]:
            return [self.gravity.T @ np.asarray(df, dtype=float)]

    return _BodyForce


def _make_lattice_interpolation_module() -> type[object]:
    """Homogenized cell stiffness where a projected existence field puts material.

    Two fields describe a lattice design. The existence ``t`` is filtered and
    projected like a topology density, so it ends at void or material; the
    relative density ``rho`` of the cell family, bounded by the study's minimum
    and maximum, grades the cells inside the material. Each cubic constant
    (C11, C12, C44) is ``floor + t^p * law(rho)``: SIMP on the existence makes
    partial material inefficient, while the family's homogenized law makes
    every density in the bounds a real periodic cell without penalty.
    ``floor`` keeps empty elements from making K singular. The output has one
    row per constant and one column per element.
    """
    pym = import_pymoto()

    class _LatticeInterpolation(pym.Module):
        def __init__(self, law, penal: float, young: float, floor: float) -> None:
            super().__init__()
            self.law = law
            self.penal = float(penal)
            self.young = float(young)
            solid = law.evaluate(np.array([1.0]), young=self.young)
            self.floor = float(floor) * np.array([float(value[0]) for value in solid])

        def constants(self, existence: object, density: object):
            """Constants and their derivatives with respect to existence and cell density."""
            t = np.clip(np.asarray(existence, dtype=float), 0.0, 1.0)
            rho = np.clip(np.asarray(density, dtype=float), 0.0, 1.0)
            cell, cell_gradient = self.law.evaluate_with_gradient(rho, young=self.young)
            cell = np.asarray(cell, dtype=float)
            weight = t ** self.penal
            values = self.floor[:, None] + weight * cell
            d_existence = self.penal * t ** (self.penal - 1.0) * cell
            d_density = weight * np.asarray(cell_gradient, dtype=float)
            return values, d_existence, d_density

        def __call__(self, existence: object, density: object) -> np.ndarray:
            values, self._d_existence, self._d_density = self.constants(existence, density)
            return values

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            dy = np.asarray(dy, dtype=float)
            return [np.sum(dy * self._d_existence, axis=0), np.sum(dy * self._d_density, axis=0)]

    return _LatticeInterpolation


def _make_element_product_module() -> type[object]:
    """Element-wise product of two fields, e.g. existence times cell density."""
    pym = import_pymoto()

    class _ElementProduct(pym.Module):
        def __call__(self, first: object, second: object) -> np.ndarray:
            self._first = np.asarray(first, dtype=float)
            self._second = np.asarray(second, dtype=float)
            return self._first * self._second

        def _sensitivity(self, dy: object) -> list[np.ndarray]:
            dy = np.asarray(dy, dtype=float)
            return [dy * self._second, dy * self._first]

    return _ElementProduct


def _make_sparse_to_csc_module() -> type[object]:
    pym = import_pymoto()
    from scipy.sparse import csc_matrix, isspmatrix_csc

    class _SparseToCSC(pym.Module):
        """Convert sparse matrices to CSC before SciPy splu.

        This is mathematically an identity operation; it only changes sparse
        storage format so pyMOTO/SciPy does not warn during factorization.
        """

        def __call__(self, matrix: object) -> object:
            self._input_format = getattr(matrix, "format", None)

            if isspmatrix_csc(matrix):
                return matrix

            if hasattr(matrix, "tocsc"):
                return matrix.tocsc(copy=False)

            return csc_matrix(matrix)

        def _sensitivity(self, derivative: object) -> list[object]:
            # Format conversion is identity with respect to matrix entries.
            try:
                fmt = getattr(self, "_input_format", None)
                if fmt and hasattr(derivative, "asformat"):
                    return [derivative.asformat(fmt)]
            except Exception:
                pass
            return [derivative]

    return _SparseToCSC


# Quadratic-form matrix for von Mises stress in 3-D Voigt notation.
_VM_A = np.array(
    [
        [1.0, -0.5, -0.5, 0.0, 0.0, 0.0],
        [-0.5, 1.0, -0.5, 0.0, 0.0, 0.0],
        [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
    ],
    dtype=float,
)


def _make_vm_module() -> type[object]:
    """Build the relaxed-von-Mises pyMOTO Module class on first use.

    Defined as a factory so this file imports fine when pyMOTO is absent
    (the rest of the module stays usable for headless data manipulation).
    """
    pym = import_pymoto()

    class _VonMisesSquaredRelaxed(pym.Module):
        """SIMP-relaxed von Mises² per element.

        Inputs:
            s   — Voigt stress, shape (6, nel)
            rho — element density, shape (nel,)
        Output:
            vm_sq — σ_vm² per element, shape (nel,)
                    with σ_relaxed = ρ^q · σ_linear and vm_sq = σ_relaxedᵀ A σ_relaxed

        Sensitivities:
            ∂vm_sq/∂s_e = 2 · ρ_e^(2q) · A · s_e
            ∂vm_sq/∂ρ_e = 2q · ρ_e^(2q-1) · s_eᵀ A s_e
        """

        def __init__(self, stress_penalty: float = 1.0) -> None:
            super().__init__()
            self.q = float(stress_penalty)

        def __call__(
            self,
            stress: object,
            density: object,
        ) -> np.ndarray:
            s_arr = np.asarray(stress, dtype=float)
            rho_arr = np.asarray(density, dtype=float)
            self._s = s_arr
            self._rho = rho_arr
            rho_q = rho_arr**self.q  # (nel,)
            s_relaxed = s_arr * rho_q[np.newaxis, :]  # (6, nel)
            vm_sq = np.einsum("ij,ie,je->e", _VM_A, s_relaxed, s_relaxed)
            return vm_sq

        def _sensitivity(self, derivative: object) -> list[np.ndarray]:
            dvm = np.asarray(derivative, dtype=float)  # (nel,)
            s, rho = self._s, self._rho

            # ∂vm²/∂s = 2 · ρ^(2q) · A · s_lin
            A_s = _VM_A @ s  # (6, nel)
            rho_2q = rho ** (2.0 * self.q)
            ds = 2.0 * (rho_2q[np.newaxis, :] * A_s) * dvm[np.newaxis, :]

            # ∂vm²/∂ρ = 2q · ρ^(2q-1) · s_linᵀ A s_lin
            vm_sq_lin = np.einsum("ij,ie,je->e", _VM_A, s, s)
            with np.errstate(divide="ignore", invalid="ignore"):
                drho_raw = np.where(
                    rho > 1e-12,
                    2.0 * self.q * (rho ** (2.0 * self.q - 1.0)) * vm_sq_lin,
                    0.0,
                )
            drho = drho_raw * dvm
            return [ds, drho]

    return _VonMisesSquaredRelaxed
