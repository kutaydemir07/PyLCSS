# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""MMA design update with an exact subproblem and finite-value checks."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq

# Barrier parameter of pyMOTO's primal-dual solver, used beyond two constraints.
# The objective is scaled to about 100 and spread over n voxels, so its
# gradients are O(100/n). A barrier of 1e-7 is close to that size: it holds the
# densities off their bounds and leaves the design gray.
SUBPROBLEM_TOLERANCE = 1e-10


def _decreasing_root(function: Callable[[float], float], guess: float) -> float:
    """Root of a decreasing function on [0, inf), or 0 when it starts negative."""
    if function(0.0) <= 0.0:
        return 0.0
    lower, upper, factor = 0.0, guess, 1.5
    if function(upper) > 0.0:
        while function(upper) > 0.0:
            lower, upper, factor = upper, factor * upper, 2.0 * factor
    else:
        trial = upper / factor
        while function(trial) <= 0.0:
            upper, factor = trial, 2.0 * factor
            trial = upper / factor
        lower = trial
    return float(brentq(function, lower, upper, xtol=1e-13 * upper, rtol=1e-13))


def solve_subproblem_dual(
    low: np.ndarray,
    upp: np.ndarray,
    alfa: np.ndarray,
    beta: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the MMA subproblem with one or two constraints through its dual.

    Minimize ``sum(P0/(upp-x) + Q0/(x-low)) + sum(c*y + d*y**2/2)`` subject to
    ``sum(Pi/(upp-x) + Qi/(x-low)) - yi <= bi``, ``alfa <= x <= beta``, ``y >= 0``.
    For given multipliers every variable has a closed-form minimizer. The dual
    is concave, so a constraint value falls monotonically with its own
    multiplier, also when the other multiplier is kept optimal; nested root
    searches therefore give the exact solution. Returns ``x`` and the multipliers.
    """
    count = len(b)
    multipliers = np.zeros(count)
    guesses = np.ones(count)

    def variables() -> np.ndarray:
        root_p = np.sqrt(P[0] + multipliers @ P[1:])
        root_q = np.sqrt(Q[0] + multipliers @ Q[1:])
        return np.clip((root_p * low + root_q * upp) / (root_p + root_q), alfa, beta)

    def optimize(index: int) -> np.ndarray:
        """Best variables over the multipliers up to *index*, the others fixed."""
        if index < 0:
            return variables()

        def excess(multiplier: float) -> float:
            multipliers[index] = multiplier
            x = optimize(index - 1)
            slack = max(0.0, (multiplier - c[index]) / d[index])
            value = np.sum(P[index + 1] / (upp - x) + Q[index + 1] / (x - low))
            return float(value - b[index] - slack)

        multipliers[index] = _decreasing_root(excess, guesses[index])
        if multipliers[index] > 0.0:
            guesses[index] = multipliers[index]
        return optimize(index - 1)

    return optimize(count - 1), multipliers


def make_mma(pym: Any) -> type[Any]:
    """pyMOTO's MMA and GCMMA with the exact subproblem solution."""

    class _MMA(pym.MMA):
        def calculate_g(self) -> np.ndarray:
            values = super().calculate_g()
            self._require_finite(values[:, None], "value")
            return values

        def calculate_dg(self) -> np.ndarray:
            gradients = super().calculate_dg()
            self._require_finite(gradients, "sensitivity")
            return gradients

        def _require_finite(self, rows: np.ndarray, what: str) -> None:
            for signal, row in zip(self.responses, rows):
                if not np.all(np.isfinite(row)):
                    raise RuntimeError(
                        f"The {what} of the {signal.tag or 'response'} is not finite, so the "
                        "design cannot be updated. Check the loads, the material and the limits."
                    )

        def mmasub(self, xval: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
            updated = super().mmasub(xval, *args, **kwargs)
            if not np.all(np.isfinite(updated)):
                raise RuntimeError(
                    f"The {self.mmaversion} design update did not produce finite densities. "
                    "Set the optimizer to Auto, or relax the stress and volume limits."
                )
            return updated

        @staticmethod
        def subsolv(epsimin, low, upp, alfa, beta, P, Q, a0, a, b, c, d, x0=None):
            if len(b) > 2 or np.any(np.asarray(a) != 0.0):
                return pym.MMA.subsolv(epsimin, low, upp, alfa, beta, P, Q, a0, a, b, c, d, x0=x0)
            x, multipliers = solve_subproblem_dual(low, upp, alfa, beta, P, Q, b, c, d)
            y = np.maximum(0.0, (multipliers - c) / d)
            # mmasub reads the variables only; the bound multipliers and the
            # slack variables at the end of the tuple are not computed.
            return x, y, 0.0, multipliers, None, None, None, None, None

    return _MMA
