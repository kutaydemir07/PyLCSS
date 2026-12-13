# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Radial-basis-function surrogate search for expensive constrained design problems.

Each trial of a shape optimization is a full FE analysis, so the search fits cheap
surrogates to every analysed design and picks the next design by optimizing them.
The method follows COBRA (Regis, "Constrained optimization by radial basis function
interpolation for high-dimensional expensive black-box problems with infeasible initial
points", Engineering Optimization 46(2), 2014):

* a Latin hypercube start,
* one cubic RBF with a linear tail per response: the objective and every signed
  constraint margin,
* the next design minimizes the objective surrogate subject to the margin surrogates,
  a small safety margin, and a minimum distance to the designs already analysed. The
  distance requirement cycles from large to small, which alternates exploring and refining.

All coordinates are normalized to the unit box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

# Minimum distance to analysed designs, cycled so the search alternates between exploring
# and refining (normalized units).
_DISTANCE_CYCLE = (0.2, 0.1, 0.05, 0.02)
# Constraint surrogates must predict at least this margin, so modelling error does not
# put the next design just outside a limit.
_SAFETY_MARGIN = 0.01


@dataclass
class SurrogateSample:
    """One analysed (or rejected) design in unit coordinates.

    ``objective`` is None when the design could not be analysed; its ``margins`` then
    hold NaN for every response except the last entry, the mesh-validity margin.
    """

    u: np.ndarray
    objective: float | None
    margins: np.ndarray = field(default_factory=lambda: np.zeros(0))


def _unique_rows(points: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, index = np.unique(np.round(points, 9), axis=0, return_index=True)
    index = np.sort(index)
    return points[index], values[index]


def _fit(points: np.ndarray, values: np.ndarray, dim: int) -> Callable[[np.ndarray], np.ndarray] | None:
    from scipy.interpolate import RBFInterpolator

    finite = np.isfinite(values)
    points, values = _unique_rows(points[finite], values[finite])
    if len(points) == 0:
        return None
    if len(points) == 1 or np.ptp(values) <= 1e-14:
        constant = float(values[0])
        return lambda u: np.full(np.atleast_2d(u).shape[0], constant)
    if len(points) >= dim + 1:
        model = RBFInterpolator(points, values, kernel="cubic", degree=1, smoothing=1e-10)
    else:
        model = RBFInterpolator(points, values, kernel="linear", degree=0, smoothing=1e-10)
    return lambda u: model(np.atleast_2d(u))


def _propose(
    samples: Sequence[SurrogateSample],
    dim: int,
    min_distance: float,
    rng: np.random.Generator,
) -> np.ndarray:
    from scipy.optimize import minimize

    analysed = [s for s in samples if s.objective is not None]
    all_u = np.array([s.u for s in samples], dtype=float)
    n_margins = len(samples[0].margins)
    objective = _fit(
        np.array([s.u for s in analysed]), np.array([s.objective for s in analysed], dtype=float), dim,
    ) if analysed else None
    margin_models = []
    for k in range(n_margins):
        model = _fit(all_u, np.array([s.margins[k] for s in samples], dtype=float), dim)
        if model is not None:
            margin_models.append((model, 0.0 if k == n_margins - 1 else _SAFETY_MARGIN))

    def margins(u: np.ndarray) -> np.ndarray:
        return np.array([model(u)[0] - target for model, target in margin_models])

    def spacing(u: np.ndarray) -> np.ndarray:
        return np.sum((all_u - u) ** 2, axis=1) - min_distance**2

    def shortfall(u: np.ndarray) -> float:
        return float(np.sum(np.minimum(margins(u), 0.0) ** 2)) if margin_models else 0.0

    starts = [rng.uniform(0.0, 1.0, dim) for _ in range(10)]
    if analysed:
        ranked = sorted(
            analysed,
            key=lambda s: (float(np.nansum(np.minimum(s.margins, 0.0) ** 2)) > 1e-12, s.objective),
        )
        starts = [ranked[0].u + rng.normal(0.0, min_distance, dim) for _ in range(3)] + starts
    bounds = [(0.0, 1.0)] * dim
    constraints = [{"type": "ineq", "fun": spacing}]
    if margin_models:
        constraints.append({"type": "ineq", "fun": margins})

    def solve(goal) -> list[np.ndarray]:
        found = []
        for start in starts:
            outcome = minimize(
                goal, np.clip(start, 0.0, 1.0), method="SLSQP", bounds=bounds,
                constraints=constraints, options={"maxiter": 200, "ftol": 1e-9},
            )
            u = np.clip(outcome.x, 0.0, 1.0)
            if np.min(spacing(u)) >= -1e-9:
                found.append(u)
        return found

    if objective is not None:
        feasible = [u for u in solve(lambda u: float(objective(u)[0])) if shortfall(u) <= 1e-10]
        if feasible:
            return min(feasible, key=lambda u: float(objective(u)[0]))
    # No design is predicted to meet every limit: get as close to the limits as possible.
    restoring = solve(shortfall) if margin_models else []
    if restoring:
        return min(restoring, key=shortfall)
    # Fall back to the candidate farthest from every analysed design.
    candidates = rng.uniform(0.0, 1.0, (512, dim))
    gaps = np.min(np.linalg.norm(candidates[:, None, :] - all_u[None, :, :], axis=2), axis=1)
    return candidates[int(np.argmax(gaps))]


def rbf_constrained_search(
    evaluate: Callable[[np.ndarray], list[SurrogateSample]],
    samples: list[SurrogateSample],
    dim: int,
    n_trials: int,
    *,
    n_initial: int,
    seed: int,
    stop_reason: Callable[[], str | None],
) -> str:
    """Run up to *n_trials* analyses; return why the search stopped.

    *samples* holds the designs already analysed (e.g. the baseline) and is extended in
    place. *evaluate* analyses one design and returns the samples it produced: the design
    itself, or a rejected design plus the pulled-back design that was analysed instead.
    """
    from scipy.stats import qmc

    rng = np.random.default_rng(seed)
    used = 0
    analysed = sum(1 for s in samples if s.objective is not None)
    n_start = max(0, min(n_trials, n_initial - analysed))
    if n_start:
        for point in 0.05 + 0.9 * qmc.LatinHypercube(d=dim, rng=seed).random(n_start):
            reason = stop_reason()
            if reason:
                return reason
            samples.extend(evaluate(point))
            used += 1
    cycle = 0
    while used < n_trials:
        reason = stop_reason()
        if reason:
            return reason
        u_next = _propose(samples, dim, _DISTANCE_CYCLE[cycle % len(_DISTANCE_CYCLE)], rng)
        cycle += 1
        samples.extend(evaluate(u_next))
        used += 1
    return "Evaluation budget used"
