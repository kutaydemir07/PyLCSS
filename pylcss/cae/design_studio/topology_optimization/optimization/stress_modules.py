# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Modules of the pyMOTO network for the stress limit."""

from __future__ import annotations

import numpy as np

from .pymoto_runtime import import_pymoto

pym = import_pymoto()


class Concatenate(pym.Module):
    """Join the element values of all load cases, so that one P-norm covers them."""

    def __call__(self, *inputs: object) -> np.ndarray:
        self._ends = np.cumsum([np.size(values) for values in inputs])[:-1]
        return np.concatenate([np.ravel(values) for values in inputs])

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        return np.split(np.asarray(derivative, dtype=float), self._ends)


class StressScaling(pym.AggScaling):
    """Ratio of the largest value to the P-norm; it does not change while ``held``.

    Le, Norato, Bruns, Ha and Tortorelli, "Stress-based topology optimization for continua",
    Struct. Multidisc. Optim. 41, 2010.
    """

    held = False

    def __call__(self, values: object, aggregate: object) -> object:
        if self.held and self.sf is not None:
            return self.sf
        return super().__call__(values, aggregate)


# Von Mises stress squared = s.T @ VON_MISES @ s for the six stress components
VON_MISES = np.diag([1.5, 1.5, 1.5, 3.0, 3.0, 3.0])
VON_MISES[:3, :3] -= 0.5


class RelaxedVonMisesSquared(pym.Module):
    """Von Mises stress squared of every element, multiplied by ``density^(2 q)``.

    The factor removes the stress of empty elements (qp relaxation: Bruggi, "On an alternative
    approach to stress constraints relaxation in topology optimization", Struct. Multidisc. Optim.
    36, 2008).
    """

    def __init__(self, relaxation: float) -> None:
        super().__init__()
        self.exponent = 2.0 * float(relaxation)

    def __call__(self, stress: object, density: object) -> np.ndarray:
        self._density = np.asarray(density, dtype=float)
        self._gradient = VON_MISES @ np.asarray(stress, dtype=float)
        self._solid = np.einsum("ie,ie->e", stress, self._gradient)
        self._factor = self._density ** self.exponent
        return self._factor * self._solid

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        outer = np.asarray(derivative, dtype=float)
        slope = self.exponent * self._density ** (self.exponent - 1.0)
        return [2.0 * outer * self._factor * self._gradient, outer * slope * self._solid]
