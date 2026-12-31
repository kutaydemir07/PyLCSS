# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Modules of the pyMOTO network that turn design variables into element stiffness."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import convolve

from .projection import project, projection_slope
from .pymoto_runtime import import_pymoto

pym = import_pymoto()


class ConeFilter(pym.Module):
    """Mean density around each voxel of a region, weighted with a cone; the density filter.

    *empty* marks the voxels outside the region that count as empty, on a grid with a margin on each side;
    see ``empty_surroundings``. The mean is multiplied with the share of the other voxels in the cone. Without
    this a layer of one element on a face would become solid, and the minimum member size would not hold
    there; Clausen and Andreassen, "On filter boundary conditions in topology optimization", Struct. Multidisc.
    Optim. 56, 2017.
    """

    def __init__(self, domain: object, radius: float, inside: np.ndarray, empty: np.ndarray | None = None) -> None:
        super().__init__()
        self.elements = domain.elements
        self.inside = inside[self.elements].astype(float)
        reach = [int((radius - 1e-9 * edge) / edge) for edge in domain.element_size]
        steps = np.meshgrid(
            *(np.arange(-n, n + 1) * edge for n, edge in zip(reach, domain.element_size)),
            indexing="ij")
        self.cone = np.maximum(0.0, radius - np.sqrt(sum(step * step for step in steps)))
        total = convolve(self.inside, self.cone, mode="same", method="direct")
        self.scale = self.inside / np.where(self.inside > 0.0, total, 1.0)
        if empty is not None:
            margin = (empty.shape[0] - self.inside.shape[0]) // 2
            around = convolve(empty.astype(float), self.cone, mode="same", method="direct")
            share = 1.0 - around[(slice(margin, -margin),) * 3] / np.sum(self.cone)
            # A plate thinner than the filter always has empty voxels in the cone. Its middle still becomes solid.
            self.scale *= share / maximum_filter(
                np.where(self.inside > 0.0, share, 1e-9), footprint=self.cone > 0.0)

    def _smooth(self, before: np.ndarray, after: np.ndarray, values: object) -> np.ndarray:
        result = np.empty(self.elements.size)
        grid = convolve(before * np.asarray(values, dtype=float)[self.elements], self.cone, mode="same")
        result[self.elements] = after * grid
        return result

    def __call__(self, density: object) -> np.ndarray:
        return self._smooth(self.inside, self.scale, density)

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        return [self._smooth(self.scale, self.inside, derivative)]


class Clamp(pym.Module):
    """Set the values outside the design region to prescribed ones."""

    def __init__(self, active: np.ndarray, prescribed: object) -> None:
        super().__init__()
        self.active, self.prescribed = active, prescribed

    def __call__(self, values: object) -> np.ndarray:
        return np.where(self.active, values, self.prescribed)

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        return [np.where(self.active, np.asarray(derivative, dtype=float), 0.0)]


class Projection(pym.Module):
    """Smooth step at ``eta`` whose sharpness ``beta`` changes during the run."""

    def __init__(self, beta: float, eta: float) -> None:
        super().__init__()
        self.beta, self.eta = float(beta), float(eta)

    def __call__(self, density: object) -> np.ndarray:
        self._density = np.asarray(density, dtype=float)
        return project(self._density, self.beta, self.eta)

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        slope = projection_slope(self._density, self.beta, self.eta)
        return [np.asarray(derivative, dtype=float) * slope]


class SimpInterpolation(pym.Module):
    """Stiffness ``minimum + (full - minimum) * x^penal``.

    Below the density ``linear_below`` the law is linear, ``x * linear_below^(penal - 1)``. Under
    gravity a power law makes the weight of a nearly empty element infinitely large compared with
    its stiffness (Bruyneel and Duysinx, "Note on topology optimization of continuum structures
    including self-weight", Struct. Multidisc. Optim. 29, 2005).
    """

    def __init__(self, minimum: float, full: float, penal: float, linear_below: float = 0.0) -> None:
        super().__init__()
        self.minimum, self.span = float(minimum), float(full) - float(minimum)
        self.penal, self.corner = float(penal), float(linear_below)

    def __call__(self, density: object) -> np.ndarray:
        self._density = np.asarray(density, dtype=float)
        power = self._density ** self.penal
        line = self._density * self.corner ** (self.penal - 1.0)
        return self.minimum + self.span * np.where(self._density > self.corner, power, line)

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        slope = self.penal * np.maximum(self._density, self.corner) ** (self.penal - 1.0)
        slope = np.where(self._density > self.corner, slope, self.corner ** (self.penal - 1.0))
        return [np.asarray(derivative, dtype=float) * self.span * slope]


class BodyForce(pym.Module):
    """Nodal forces of a case with gravity: ``f = f_fixed + G x``; ``G x`` is the weight."""

    def __init__(self, gravity: object, fixed_force: np.ndarray) -> None:
        super().__init__()
        self.gravity = gravity
        self.fixed_force = np.asarray(fixed_force, dtype=float)

    def __call__(self, x: object) -> np.ndarray:
        return self.fixed_force + self.gravity @ np.asarray(x, dtype=float)

    def _sensitivity(self, df: object) -> list[np.ndarray]:
        return [self.gravity.T @ np.asarray(df, dtype=float)]


class ElementProduct(pym.Module):
    """Element-wise product of two fields, e.g. existence times cell density."""

    def __call__(self, first: object, second: object) -> np.ndarray:
        self._first = np.asarray(first, dtype=float)
        self._second = np.asarray(second, dtype=float)
        return self._first * self._second

    def _sensitivity(self, dy: object) -> list[np.ndarray]:
        dy = np.asarray(dy, dtype=float)
        return [dy * self._second, dy * self._first]


class MaterialFraction(pym.Module):
    """Mean density of the voxels of the part."""

    def __init__(self, part: np.ndarray) -> None:
        super().__init__()
        self.weights = part / np.count_nonzero(part)

    def __call__(self, density: object) -> float:
        return float(self.weights @ np.asarray(density, dtype=float))

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        return [float(np.asarray(derivative, dtype=float).reshape(-1)[0]) * self.weights]


class VolumeLimit(pym.Module):
    """``10 (fraction / limit - 1)``, which is at most zero. The limit can change during the run.

    The factor gives the constraint about the size of the goal.
    """

    def __init__(self, limit: float) -> None:
        super().__init__()
        self.limit = float(limit)

    def __call__(self, fraction: object) -> float:
        return 10.0 * (float(np.asarray(fraction, dtype=float).reshape(-1)[0]) / self.limit - 1.0)

    def _sensitivity(self, derivative: object) -> list[float]:
        return [float(np.asarray(derivative, dtype=float).reshape(-1)[0]) * 10.0 / self.limit]
