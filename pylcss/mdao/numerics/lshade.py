# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Global search with L-SHADE, a differential evolution that tunes itself.

Tanabe and Fukunaga, "Improving the search performance of SHADE using linear population
size reduction", IEEE CEC 2014. Constraints follow the feasibility rules of Deb (2000):
a feasible design beats an infeasible one, two infeasible designs are compared by their
violation, and two feasible ones by their objective.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats.qmc import LatinHypercube

FloatArray = NDArray[np.float64]
# One design per row -> objectives, or objectives and violations (0: feasible).
Evaluate = Callable[[FloatArray], FloatArray | tuple[FloatArray, FloatArray]]

# Values of the paper, tuned there on the CEC 2014 problems.
_DESIGNS_PER_VARIABLE = 18
_SMALLEST_POPULATION = 4
_ARCHIVE_RATE = 2.6
_BEST_SHARE = 0.11
_MEMORY_SIZE = 6
_SPREAD = 0.1
# The paper has 10,000 evaluations per variable. With fewer, a population of its size
# would hardly evolve.
_FEWEST_GENERATIONS = 25
_FEWEST_DESIGNS = 12


@dataclass
class SearchResult:
    """Best design in the unit box. ``converged``: the designs had become one."""

    x: FloatArray
    objective: float
    violation: float
    evaluations: int
    converged: bool


def minimize_lshade(
    evaluate: Evaluate,
    dimension: int,
    max_evaluations: int,
    rng: np.random.Generator,
    *,
    start: FloatArray | None = None,
    tolerance: float = 1e-8,
) -> SearchResult:
    """Minimize over the unit box ``[0, 1]^dimension``.

    ``evaluate`` gets a matrix with one design per row. An exception that it raises ends
    the search and reaches the caller unchanged. Designs without a result have the
    objective ``inf``. ``start`` joins the first population. The search ends early when
    all designs are closer together than ``tolerance``.
    """
    if dimension < 1 or max_evaluations < 1:
        raise ValueError("The search needs a variable and an evaluation.")
    first = _first_size(dimension, max_evaluations)
    x = LatinHypercube(dimension, seed=rng).random(first)
    if start is not None:
        x[0] = np.clip(start, 0.0, 1.0)
    objective, violation = _evaluated(evaluate, x)
    used = first
    archive = np.empty((0, dimension))
    memory = _Memory()

    while used < max_evaluations and not _collapsed(x, tolerance):
        order = np.lexsort((objective, violation))
        x, objective, violation = x[order], objective[order], violation[order]
        size = _reduced_size(first, used, max_evaluations)
        x, objective, violation = x[:size], objective[:size], violation[:size]
        largest_archive = round(_ARCHIVE_RATE * size)
        archive = _thinned(archive, largest_archive, rng)

        weight, rate = memory.sample(len(x), rng)
        trial = _trials(x, archive, weight, rate, rng)[: max_evaluations - used]
        new_objective, new_violation = _evaluated(evaluate, trial)
        used += len(trial)

        old_objective, old_violation = objective[: len(trial)], violation[: len(trial)]
        better = _better(new_objective, new_violation, old_objective, old_violation)
        equal = (new_objective == old_objective) & (new_violation == old_violation)
        with np.errstate(invalid="ignore"):  # failed designs
            gain = np.where(
                old_violation > 0.0,
                old_violation - new_violation,
                old_objective - new_objective,
            )
        memory.learn(weight[: len(trial)][better], rate[: len(trial)][better], gain[better])
        archive = np.vstack([archive, x[: len(trial)][better]])
        archive = _thinned(archive, largest_archive, rng)
        taken = np.flatnonzero(better | equal)
        x[taken] = trial[taken]
        objective[taken], violation[taken] = new_objective[taken], new_violation[taken]

    best = np.lexsort((objective, violation))[0]
    return SearchResult(
        x[best].copy(),
        float(objective[best]),
        float(violation[best]),
        used,
        bool(np.isfinite(objective[best])) and _collapsed(x, tolerance),
    )


class _Memory:
    """Differential weights and crossover rates that were successful lately."""

    def __init__(self) -> None:
        self._weight = np.full(_MEMORY_SIZE, 0.5)
        self._rate = np.full(_MEMORY_SIZE, 0.5)  # NaN: always 0, the terminal value
        self._next = 0

    def sample(
        self, count: int, rng: np.random.Generator
    ) -> tuple[FloatArray, FloatArray]:
        slots = rng.integers(_MEMORY_SIZE, size=count)
        rate = np.clip(rng.normal(self._rate[slots], _SPREAD), 0.0, 1.0)
        weight = np.zeros(count)
        while (missing := weight <= 0.0).any():
            drawn = self._weight[slots] + _SPREAD * rng.standard_cauchy(count)
            weight = np.where(missing, np.minimum(drawn, 1.0), weight)
        return weight, np.nan_to_num(rate, nan=0.0)

    def learn(self, weight: FloatArray, rate: FloatArray, gain: FloatArray) -> None:
        if not len(weight):
            return
        gain = np.where(np.isfinite(gain), gain, 0.0)
        shares = gain / gain.sum() if gain.sum() > 0.0 else np.full(len(gain), 1 / len(gain))
        self._weight[self._next] = _lehmer_mean(weight, shares)
        ended = np.isnan(self._rate[self._next]) or not rate.any()
        self._rate[self._next] = np.nan if ended else _lehmer_mean(rate, shares)
        self._next = (self._next + 1) % _MEMORY_SIZE


def _lehmer_mean(values: FloatArray, shares: FloatArray) -> float:
    total = float(shares @ values)
    return float(shares @ values**2) / total if total else 0.0


def _trials(
    x: FloatArray,
    archive: FloatArray,
    weight: FloatArray,
    rate: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Mutation current-to-pbest/1 and binomial crossover; ``x`` is sorted, best first."""
    size, dimension = x.shape
    rows = np.arange(size)
    leaders = x[rng.integers(max(2, round(_BEST_SHARE * size)), size=size)]
    first = _other_rows(rng, size, rows)
    second = _other_rows(rng, size + len(archive), rows, first)
    pool = np.vstack([x, archive])
    step = weight[:, None]
    mutant = x + step * (leaders - x) + step * (x[first] - pool[second])
    mutant = np.where(mutant < 0.0, 0.5 * x, mutant)
    mutant = np.where(mutant > 1.0, 0.5 * (1.0 + x), mutant)
    crossed = rng.random(x.shape) < rate[:, None]
    crossed[rows, rng.integers(dimension, size=size)] = True
    return np.where(crossed, mutant, x)


def _other_rows(
    rng: np.random.Generator, choices: int, *excluded: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Draw one of ``choices`` rows per design, but none of its excluded ones."""
    drawn = rng.integers(choices - len(excluded), size=len(excluded[0]))
    for taken in np.sort(excluded, axis=0):
        drawn += drawn >= taken
    return drawn


def _evaluated(evaluate: Evaluate, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    result = evaluate(x)
    objective, violation = (
        result if isinstance(result, tuple) else (result, np.zeros(len(x)))
    )
    objective = np.array(objective, dtype=float)
    violation = np.maximum(np.array(violation, dtype=float), 0.0)
    failed = ~np.isfinite(objective) | np.isnan(violation)
    objective[failed] = violation[failed] = np.inf
    return objective, violation


def _better(
    objective: FloatArray,
    violation: FloatArray,
    other_objective: FloatArray,
    other_violation: FloatArray,
) -> NDArray[np.bool_]:
    return (violation < other_violation) | (
        (violation == other_violation) & (objective < other_objective)
    )


def _collapsed(x: FloatArray, tolerance: float) -> bool:
    return bool(np.ptp(x, axis=0).max() <= tolerance)


def _first_size(dimension: int, max_evaluations: int) -> int:
    affordable = max(_FEWEST_DESIGNS, max_evaluations // _FEWEST_GENERATIONS)
    return min(_DESIGNS_PER_VARIABLE * dimension, affordable, max_evaluations)


def _reduced_size(first: int, used: int, max_evaluations: int) -> int:
    """Linear from ``first`` to the smallest population at the last evaluation."""
    smallest = min(_SMALLEST_POPULATION, first)
    return round(first + (smallest - first) * used / max_evaluations)


def _thinned(archive: FloatArray, size: int, rng: np.random.Generator) -> FloatArray:
    if len(archive) <= size:
        return archive
    return archive[rng.permutation(len(archive))[:size]]


__all__ = ["SearchResult", "minimize_lshade"]
