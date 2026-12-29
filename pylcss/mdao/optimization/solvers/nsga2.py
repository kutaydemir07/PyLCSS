# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Pareto front with NSGA-II.

Deb, Pratap, Agarwal and Meyarivan, "A fast and elitist multiobjective genetic algorithm:
NSGA-II", IEEE Transactions on Evolutionary Computation 6(2), 2002. The variation operators
are simulated binary crossover (SBX) and polynomial mutation, as in that paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ..evaluator import Designs, Evaluator, SearchEnded
from ..models import FloatArray
from ..settings import Settings
from .outcome import NOTHING_FEASIBLE, ParetoOutcome, all_failed

# Designs that agree to this many decimals of the unit box count as one.
_SAME_DESIGN_DECIMALS: Final = 9


def run_nsga2(evaluator: Evaluator, start: FloatArray, settings: Settings) -> ParetoOutcome:
    """Evolve a population, and return its feasible front."""
    search = _Search(evaluator, settings)
    samples = evaluator.space.sample(settings.nsga_popsize - 1, settings.seed)
    designs, finished = search.evaluated(np.vstack([start, samples]))
    if not designs.valid.any():
        return ParetoOutcome(None, all_failed(evaluator.error).message)
    population = search.survivors(designs)
    for _generation in range(settings.nsga_generations):
        evaluator.report(*search.front(population)[:2])
        if not finished:
            break
        children, finished = search.evaluated(search.offspring(population))
        population = search.survivors(Designs.join([population.designs, children]))

    chosen, front, distances = search.front(population)
    if not len(front):
        return ParetoOutcome(chosen, NOTHING_FEASIBLE)
    return ParetoOutcome(
        chosen, "", completed=finished, front=front, distances=distances
    )


@dataclass(frozen=True)
class _Population:
    """Designs with their fronts, 0 is the best, and the distance to their neighbors."""

    designs: Designs
    objectives: FloatArray  # to minimize
    ranks: NDArray[np.int64]
    crowding: FloatArray


class _Search:
    def __init__(self, evaluator: Evaluator, settings: Settings) -> None:
        self._evaluator = evaluator
        self._settings = settings
        self._rng = np.random.default_rng(settings.seed)
        self._mutation = (
            1.0 / evaluator.space.dimension
            if settings.nsga_mutation_prob is None
            else settings.nsga_mutation_prob
        )

    def evaluated(self, x: FloatArray) -> tuple[Designs, bool]:
        """Run a generation; after a stop only the designs that were finished."""
        try:
            return self._evaluator.evaluate(self._evaluator.space.snapped(x)), True
        except SearchEnded:
            return self._evaluator.known(self._evaluator.space.snapped(x)), False

    # -- one generation ------------------------------------------------------------
    def offspring(self, population: _Population) -> FloatArray:
        size = self._settings.nsga_popsize
        pairs = -(-size // 2)
        first, second = (
            population.designs.x[self._tournament(population, pairs)] for _ in range(2)
        )
        children = np.vstack(self._crossover(first, second))[:size]
        return np.clip(self._mutated(children), 0.0, 1.0)

    def _tournament(self, population: _Population, count: int) -> NDArray[np.int64]:
        """Rows with the lower rank, then the larger crowding distance, of random pairs."""
        ranks, crowding = population.ranks, population.crowding
        size = len(ranks)
        first = self._rng.integers(size, size=count)
        second = (first + self._rng.integers(1, max(size, 2), size=count)) % size
        wins = (ranks[first] < ranks[second]) | (
            (ranks[first] == ranks[second]) & (crowding[first] >= crowding[second])
        )
        return np.where(wins, first, second)

    def _crossover(
        self, first: FloatArray, second: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Simulated binary crossover; half of the genes of a crossed pair take part."""
        shape = first.shape
        sample = self._rng.random(shape)
        power = 1.0 / (self._settings.nsga_eta_c + 1.0)
        spread = np.where(
            sample <= 0.5, (2.0 * sample) ** power, (0.5 / (1.0 - sample)) ** power
        )
        pairs = self._rng.random((len(first), 1)) < self._settings.nsga_crossover_prob
        taking_part = pairs & (self._rng.random(shape) < 0.5)
        # Without the exchange every child would stay close to one parent in all genes.
        sign = np.where(self._rng.random(shape) < 0.5, 1.0, -1.0)
        middle, offset = 0.5 * (first + second), 0.5 * sign * spread * (first - second)
        return (
            np.where(taking_part, middle + offset, first),
            np.where(taking_part, middle - offset, second),
        )

    def _mutated(self, x: FloatArray) -> FloatArray:
        """Polynomial mutation."""
        sample = self._rng.random(x.shape)
        power = 1.0 / (self._settings.nsga_eta_m + 1.0)
        change = np.where(
            sample < 0.5,
            (2.0 * sample) ** power - 1.0,
            1.0 - (2.0 * (1.0 - sample)) ** power,
        )
        return x + np.where(self._rng.random(x.shape) < self._mutation, change, 0.0)

    def survivors(self, designs: Designs) -> _Population:
        """The best designs by rank, and from the last front the least crowded ones."""
        designs = _without_repeats(designs)
        objectives = self._objectives(designs)
        ranks = non_dominated_ranks(objectives, self._evaluator.excess(designs.violation))
        crowding = crowding_distances(objectives, ranks)
        best = np.lexsort((-crowding, ranks))[: self._settings.nsga_popsize]
        return _Population(designs[best], objectives[best], ranks[best], crowding[best])

    def _objectives(self, designs: Designs) -> FloatArray:
        """Objectives to minimize. Weights cannot change which design dominates another."""
        places = [
            self._evaluator.output_names.index(item.name)
            for item in self._evaluator.problem.objectives
        ]
        values = designs.outputs[:, places] * self._evaluator.directions
        return np.where(np.isfinite(values), values, np.inf)

    def front(self, population: _Population) -> tuple[Designs, Designs, FloatArray]:
        """The design to show, the feasible front sorted by the first objective, and the
        distances of the front to its ideal point.

        The design shown is the closest to the ideal point. Without a feasible design it is
        the one with the lowest violation.
        """
        designs = population.designs
        excess = self._evaluator.excess(designs.violation)
        rows = np.flatnonzero((population.ranks == 0) & (excess == 0.0) & designs.valid)
        if not len(rows):
            return designs[[int(np.argmin(excess))]], designs[rows], np.empty(0)
        rows = rows[np.argsort(population.objectives[rows, 0], kind="stable")]
        front, distances = designs[rows], _ideal_point_distances(population.objectives[rows])
        return front[[int(np.argmin(distances))]], front, distances


def non_dominated_ranks(objectives: FloatArray, violation: FloatArray) -> NDArray[np.int64]:
    """Front of each design, 0 is the best, by constrained dominance (Deb, 2002).

    A feasible design dominates an infeasible one. Of two infeasible designs the one with
    the lower violation dominates.
    """
    no_worse = np.ones((len(objectives), len(objectives)), dtype=bool)
    better = np.zeros_like(no_worse)
    for values in objectives.T:
        no_worse &= values[:, None] <= values[None, :]
        better |= values[:, None] < values[None, :]
    less_violation = violation[:, None] < violation[None, :]
    both_feasible = (violation[:, None] == 0.0) & (violation[None, :] == 0.0)
    dominates = np.where(both_feasible, no_worse & better, less_violation)
    dominators = dominates.sum(axis=0)
    ranks = np.full(len(objectives), -1)
    rank = 0
    while (left := ranks < 0).any():
        front = np.flatnonzero(left & (dominators == 0))
        ranks[front] = rank
        dominators = dominators - dominates[front].sum(axis=0)
        rank += 1
    return ranks


def crowding_distances(objectives: FloatArray, ranks: NDArray[np.int64]) -> FloatArray:
    """Distance of each design to its neighbors on the same front; infinite at the ends."""
    distances = np.zeros(len(objectives))
    for values in objectives.T:
        order = np.lexsort((values, ranks))
        front, sorted_values = ranks[order], values[order]
        starts = np.r_[True, front[1:] != front[:-1]]
        ends = np.r_[starts[1:], True]
        distances[order[starts | ends]] = np.inf
        number = np.cumsum(starts) - 1  # of the front, for every sorted design
        inside = np.flatnonzero(~(starts | ends))
        with np.errstate(invalid="ignore"):
            spans = (sorted_values[ends] - sorted_values[starts])[number[inside]]
            gaps = sorted_values[inside + 1] - sorted_values[inside - 1]
        usable = np.isfinite(spans) & (spans > 0.0)
        distances[order[inside[usable]]] += gaps[usable] / spans[usable]
    return distances


def _without_repeats(designs: Designs) -> Designs:
    rounded = np.round(designs.x, _SAME_DESIGN_DECIMALS)
    _, rows = np.unique(rounded, axis=0, return_index=True)
    return designs[np.sort(rows)]


def _ideal_point_distances(objectives: FloatArray) -> FloatArray:
    """Distance to the best value of every objective, each divided by its range."""
    spans = np.ptp(objectives, axis=0)
    spans[spans == 0.0] = 1.0
    return np.linalg.norm((objectives - objectives.min(axis=0)) / spans, axis=1)


__all__ = ["crowding_distances", "non_dominated_ranks", "run_nsga2"]
