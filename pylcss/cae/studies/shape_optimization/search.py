# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Search for the best design with few analyses.

A trust-region method without derivatives. Around the best design, the objective and every limit
are interpolated by cubic radial basis functions with a linear part, the interpolated problem is
solved, and the solution is analyzed. The region grows after a success and shrinks after a
failure. Several designs are proposed at a time, so that they can be analyzed in parallel.

Method: R. G. Regis and S. M. Wild, "CONORBIT: constrained optimization by radial basis function
interpolation in trust regions", Optimization Methods and Software 32 (2017) 552-580.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

# Sizes of the region, as shares of the range of every variable
_FIRST_REGION = 0.25
_LARGEST_REGION = 0.5
SMALLEST_REGION = 0.01
# Designs are placed this far (0.5 %) inside the limits, because the interpolation is not exact.
_LIMIT_MARGIN = 0.005
# Smoothing of the interpolation, against the scatter that remeshing brings into the stress
_SMOOTHING = 1e-3
# Margins beyond this say only that a design is far from a limit (the stress is 7 times the limit).
_LARGEST_MARGIN = 2.0
# Weight of a violated limit against the objective, which is 1 for the first design
_VIOLATION_PENALTY = 10.0
# Share of the expected improvement that counts as a success
_SUCCESS = 0.2
_MAX_COMBINATIONS = 64
# Designs of one round: share of the region and extra distance to the limits
_VARIANTS = ((1.0, 0.0), (1.0, -0.01), (2.0, 0.0), (1.0, 0.03), (0.5, 0.0))
# The same while no design is inside the limits yet
_VARIANTS_OUTSIDE = ((1.0, 0.02), (1.0, 0.0), (2.0, 0.02), (1.0, 0.05), (0.5, 0.02))


class RadialBasisModel:
    """Cubic radial basis functions with a linear part, one column of *values* per response.

    Distances are measured from *center* in units of *region*. The model stays sharp in a small region this way.
    """

    def __init__(self, points: np.ndarray, values: np.ndarray, center: np.ndarray, region: float):
        self._center, self._region = center, region
        points = (points - center) / region
        count, size = points.shape
        kernel = cdist(points, points) ** 3 + _SMOOTHING * np.eye(count)
        linear = np.hstack([np.ones((count, 1)), points])
        matrix = np.block([[kernel, linear], [linear.T, np.zeros((size + 1, size + 1))]])
        right = np.vstack([values, np.zeros((size + 1, values.shape[1]))])
        solution = np.linalg.lstsq(matrix, right, rcond=1e-12)[0]
        self._points, self._weights = points, solution[:count]
        self._constant, self._slope = solution[count], solution[count + 1:]

    def value(self, x: np.ndarray) -> np.ndarray:
        x = (x - self._center) / self._region
        distance = np.linalg.norm(self._points - x, axis=1)
        return distance ** 3 @ self._weights + self._constant + x @ self._slope

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Derivatives ``(variables, responses)``."""
        offset = (x - self._center) / self._region - self._points
        distance = np.linalg.norm(offset, axis=1)
        return ((3.0 * distance[:, None] * offset).T @ self._weights + self._slope) / self._region


@dataclass
class _Trials:
    points: list[np.ndarray] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)  # parts of the objective, then the margins


class TrustRegionSearch:
    """Proposes designs with ``ask`` and learns from their analyses with ``tell``.

    All variables run from 0 to 1. *choices* lists the allowed values of the discrete ones.
    The objective is to be minimized; a margin is positive inside its limit. An objective of
    several parts counts with its largest one. *fits* tells at no cost whether a design can be meshed.
    """

    def __init__(
        self, start: Sequence[float], *, choices: dict[int, np.ndarray] | None = None,
        batch: int = 1, fits: Callable[[np.ndarray], bool] | None = None,
    ):
        self.choices = {index: np.unique(np.asarray(values, dtype=float)) for index, values in (choices or {}).items()}
        self.start = self._nearest_choice(np.clip(np.asarray(start, dtype=float), 0.0, 1.0))
        self.size = len(self.start)
        self.batch = min(max(1, batch), max(4, self.size + 1))
        self.region = _FIRST_REGION
        self.stopped = False
        self._fits = fits or (lambda _x: True)
        self._known = _Trials()
        self._failed: list[np.ndarray] = []
        self._best: int | None = None
        self._scale: float | None = None  # objective of the first design
        self._parts = 1  # of the objective
        self._before: tuple[tuple[int, float, float], np.ndarray, float | None] | None = None
        self._improving_geometry = False
        self._started = False
        self._random = np.random.default_rng(0)

    # -- interface ---------------------------------------------------------------------------

    def tell(self, points: Sequence[np.ndarray], results: Sequence[tuple[float | Sequence[float], Sequence[float]] | None]) -> None:
        """Results of analyzed designs: objective and margins, or None for a design without a result."""
        for point, result in zip(points, results):
            if result is None:
                self._failed.append(np.asarray(point, dtype=float))
                continue
            objective, margins = np.atleast_1d(result[0]), result[1]
            self._parts = len(objective)
            self._scale = self._scale or float(np.abs(objective).max()) or 1.0
            self._known.points.append(np.asarray(point, dtype=float))
            self._known.values.append(np.array([*(objective / self._scale), *margins], dtype=float))
        if self._known.points:
            self._best = min(range(len(self._known.points)), key=self._rank)
        if self._before is not None:
            self._resize_region()

    def ask(self) -> list[np.ndarray]:
        """The next designs, or an empty list when the search has ended."""
        if self.stopped:
            return []
        if not self._started or self._best is None:
            proposals = self._first_designs()
            self._started = True
        else:
            proposals = self._directions() if self._improving_geometry else []
            if self._improving_geometry and not proposals:
                self._shrink_region()
            self._improving_geometry = False
            proposals = proposals or self._improvements()
        if not proposals:
            self.stopped = True
        return proposals

    # -- first designs -----------------------------------------------------------------------

    def _first_designs(self) -> list[np.ndarray]:
        """The start design and one step along every variable, plus spread designs for free places."""
        proposals: list[np.ndarray] = []
        center = self.start
        if self._is_new(center, [], 1e-6):
            proposals.append(center)
        for index in range(self.size):
            for sign in (1.0, -1.0) if center[index] + self.region <= 1.0 else (-1.0, 1.0):
                point = center.copy()
                point[index] = np.clip(center[index] + sign * self.region, 0.0, 1.0)
                if self._add(proposals, self._step_choice(point, center, index, sign), 0.02):
                    break
        while len(proposals) < self.batch and self._add_spread(proposals, center):
            pass
        return proposals

    # -- rounds ------------------------------------------------------------------------------

    def _improvements(self) -> list[np.ndarray]:
        """Solutions of the interpolated problem for a few region sizes and margins."""
        points, values = np.array(self._known.points), np.array(self._known.values)
        center = points[self._best]
        distance = np.abs(points - center).max(axis=1)
        nearest = np.argsort(distance, kind="stable")[:max(4 * (self.size + 1), 20)]
        clipped = values[nearest].copy()
        clipped[:, self._parts:] = np.clip(clipped[:, self._parts:], -_LARGEST_MARGIN, _LARGEST_MARGIN)
        model = RadialBasisModel(points[nearest], clipped, center, self.region)
        starts = [center, *points[nearest[1:3]],
                  *(center + self.region * (2.0 * self._random.random(self.size) - 1.0) for _ in range(2))]
        proposals: list[np.ndarray] = []
        expected = None
        for share, margin in _VARIANTS if self._rank(self._best)[0] == 0 else _VARIANTS_OUTSIDE:
            if len(proposals) == self.batch:
                break
            region = min(share * self.region, 1.0)
            solution = self._solve(model, center, region, _LIMIT_MARGIN + margin, starts)
            if solution is None:
                continue
            # The solution itself may lie close to a known design; the others must add something.
            separation = 0.1
            if expected is None:
                expected, separation = float(model.value(solution)[:self._parts].max()), 0.01
            self._add(proposals, solution, separation * min(region, self.region), center)
        if not proposals or self._missing_directions().size:
            while len(proposals) < self.batch and self._add_spread(proposals, center):
                pass
        self._before = (self._rank(self._best), center, expected)
        return proposals

    def _solve(self, model, center, region, margin, starts) -> np.ndarray | None:
        """Best new design of the interpolated problem inside the region."""
        low, high = np.maximum(0.0, center - region), np.minimum(1.0, center + region)
        solution = self._solve_continuous(model, low, high, margin, starts)
        if solution is None or not self.choices:
            return solution
        # Discrete variables: the allowed values next to the solution, the rest solved again.
        options = []
        for index, allowed in self.choices.items():
            inside = allowed[(allowed >= low[index] - 1e-9) & (allowed <= high[index] + 1e-9)]
            around = np.searchsorted(allowed, center[index])
            inside = np.union1d(inside, allowed[max(0, around - 1):around + 2])
            count = 3 if len(self.choices) > 2 else len(inside)
            options.append(inside[np.argsort(np.abs(inside - solution[index]))[:count]])
        candidates = []
        for values in list(product(*options))[:_MAX_COMBINATIONS]:
            point = solution.copy()
            point[list(self.choices)] = values
            candidates.append((self._merit(model.value(point), margin), tuple(point)))
        for _merit, values in sorted(candidates):
            point = np.array(values)
            if len(self.choices) < self.size:
                fixed_low, fixed_high = low.copy(), high.copy()
                fixed_low[list(self.choices)] = fixed_high[list(self.choices)] = point[list(self.choices)]
                refined = self._solve_continuous(model, fixed_low, fixed_high, margin, [point])
                point = point if refined is None else refined
            if self._is_new(point, [], 1e-6):
                return point
        return None

    def _solve_continuous(self, model, low, high, margin, starts) -> np.ndarray | None:
        # Unknowns: the design, the largest violation and the largest part of the objective
        size, parts = self.size, self._parts
        cost = np.append(np.zeros(size), [_VIOLATION_PENALTY, 1.0])

        def distances(z):
            values = model.value(z[:size])
            return np.append(z[-1] - values[:parts], values[parts:] + z[size] - margin)

        def slopes(z):
            gradient = model.gradient(z[:size]).T
            objective = np.arange(len(gradient)) < parts
            return np.column_stack([np.where(objective[:, None], -gradient, gradient), ~objective, objective])

        best = None
        for start in starts:
            point = np.clip(start, low, high)
            values = model.value(point)
            excess = float(np.max(margin - values[parts:], initial=0.0))
            result = minimize(
                lambda z: cost @ z, np.append(point, [excess, values[:parts].max()]), jac=lambda z: cost,
                method="SLSQP", bounds=[*zip(low, high), (0.0, None), (None, None)],
                constraints={"type": "ineq", "fun": distances, "jac": slopes}, options={"maxiter": 60, "ftol": 1e-8},
            )
            point = np.clip(result.x[:size], low, high)
            merit = self._merit(model.value(point), margin)
            if np.isfinite(merit) and (best is None or merit < best[0]):
                best = (merit, point)
        return None if best is None else best[1]

    def _merit(self, values: np.ndarray, margin: float) -> float:
        violation = np.max(margin - values[self._parts:], initial=0.0)
        return float(values[:self._parts].max() + _VIOLATION_PENALTY * violation)

    def _resize_region(self) -> None:
        """Compare the best design with the expectation and set the next region."""
        before, center, expected = self._before
        self._before = None
        now = self._rank(self._best)
        if before[0]:
            gain = 1.0 if not now[0] else (before[1] - now[1]) / max(before[1], 1e-9)
        else:
            gain = (before[1] - now[1]) / max(before[1] - (before[1] if expected is None else expected), 1e-9)
        step = float(np.abs(self._known.points[self._best] - center).max())
        if now < before and gain >= _SUCCESS:
            if step >= 0.9 * self.region:
                self.region = min(_LARGEST_REGION, 2.0 * self.region)
        elif self._missing_directions().size:
            self._improving_geometry = True
        else:
            self._shrink_region()

    def _shrink_region(self) -> None:
        self.region *= 0.5
        self.stopped = self.region < SMALLEST_REGION

    def _missing_directions(self) -> np.ndarray:
        """Directions in which the region holds too few designs for a linear model."""
        center = self._known.points[self._best]
        offsets = np.array([*self._known.points, *self._failed]) - center
        near = offsets[np.abs(offsets).max(axis=1) <= 1.5 * self._reach()] / self._reach()
        _left, spread, directions = np.linalg.svd(near, full_matrices=True)
        spread = np.concatenate([spread, np.zeros(self.size - len(spread))]) if len(spread) < self.size else spread
        return directions[spread <= 0.3]

    def _directions(self) -> list[np.ndarray]:
        """One design along every missing direction."""
        center = self._known.points[self._best]
        proposals: list[np.ndarray] = []
        for direction in self._missing_directions():
            step = 0.7 * self._reach() * direction / np.abs(direction).max()
            for sign in (1.0, -1.0):
                point = self._nearest_choice(np.clip(center + sign * step, 0.0, 1.0))
                if np.abs(point - center).max() > 0.3 * self.region and self._add(proposals, point, 1e-3, center):
                    break
            if len(proposals) == self.batch:
                break
        return proposals

    # -- helpers -----------------------------------------------------------------------------

    def _reach(self) -> float:
        """Size of the region, wide enough to hold the next allowed value of a discrete variable."""
        gaps = [float(np.diff(values).max()) for values in self.choices.values() if len(values) > 1]
        return max([self.region, *gaps])

    def _rank(self, index: int) -> tuple[int, float, float]:
        """Sorts designs: those inside all limits by objective, before the others by violation."""
        values = self._known.values[index]
        objective, margins = float(values[:self._parts].max()), values[self._parts:]
        violation = float(np.maximum(0.0, -margins).sum())
        return (1, violation, objective) if violation > 1e-6 else (0, objective, 0.0)

    def _nearest_choice(self, point: np.ndarray) -> np.ndarray:
        point = point.copy()
        for index, allowed in self.choices.items():
            point[index] = allowed[np.argmin(np.abs(allowed - point[index]))]
        return point

    def _step_choice(self, point: np.ndarray, center: np.ndarray, index: int, sign: float) -> np.ndarray:
        """At least one allowed value away from the center for a discrete variable."""
        point = self._nearest_choice(point)
        if index in self.choices and point[index] == center[index]:
            further = self.choices[index][sign * (self.choices[index] - center[index]) > 1e-12]
            if further.size:
                point[index] = further[np.argmin(np.abs(further - center[index]))]
        return point

    def _is_new(self, point: np.ndarray, proposals: list[np.ndarray], separation: float) -> bool:
        others = [*self._known.points, *self._failed, *proposals]
        return not others or float(np.abs(np.array(others) - point).max(axis=1).min()) >= separation

    def _add(self, proposals: list[np.ndarray], point: np.ndarray, separation: float,
             center: np.ndarray | None = None) -> bool:
        """Append a design that differs from the known ones, pulled back toward the center until it meshes."""
        center = self.start if center is None else center
        if self._failed and float(np.abs(np.array(self._failed) - point).max(axis=1).min()) < 0.25 * self.region:
            point = self._nearest_choice(0.5 * (center + point))
        for _ in range(6):
            if self._fits(point):
                break
            point = self._nearest_choice(0.5 * (center + point))
        if not self._is_new(point, proposals, max(separation, 1e-6)):
            return False
        proposals.append(point)
        return True

    def _add_spread(self, proposals: list[np.ndarray], center: np.ndarray) -> bool:
        """Append the design of the region that is farthest from all others."""
        low, high = np.maximum(0.0, center - self._reach()), np.minimum(1.0, center + self._reach())
        pool = low + self._random.random((400, self.size)) * (high - low)
        pool = np.unique([self._nearest_choice(point) for point in pool], axis=0)
        others = np.array([*self._known.points, *self._failed, *proposals, center])
        distance = cdist(pool, others).min(axis=1)
        farthest = pool[np.argmax(distance)]
        return bool(distance.max() > 1e-6) and self._add(proposals, farthest, 1e-6, center)
