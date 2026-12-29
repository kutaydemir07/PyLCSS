# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# WCCM-ECCOMAS 2026 - Computing Multi-Modal Solution Spaces for Non-Convex Feasible Regions in Robust Design
# Authors: Kutay Demir, Detlef Gerhard, Ruhr-Universität Bochum

"""Stages 1 and 2: good designs of different regions, and one design per mode."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from ..box_problem import BoxProblem
from ..contracts import FloatArray, IntArray, Report, ShouldStop
from ..design_search import MET_LIMIT
from ..design_space import latin_hypercube
from ..feasibility import Feasibility
from ..parallel_searches import lead_to_good_designs

_PENALTY = 0.5  # gamma
_PENALTY_WIDTH = 0.15  # sigma_0, relative to the design range
_SAMPLE = 2000
_NEIGHBORS = 10
_FEWEST_SEARCHES = 25
_SEARCHES_PER_VARIABLE = 10
_SMALLEST_CLUSTER = 2
_ROUNDS = 10
_LARGEST_BATCH = 20_000  # designs that the model gets at once, at the most


def find_good_designs(
    problem: BoxProblem,
    rng: np.random.Generator,
    should_stop: ShouldStop,
    report: Report,
) -> tuple[Feasibility, FloatArray]:
    """Return good designs of different regions as columns, and what judged them.

    The first ones are the locally best designs of a space-filling sample. The searches
    start at those that are not good yet, then at further Latin-hypercube designs.
    """
    report("Testing designs from the whole design space")
    sample = latin_hypercube(np.tile([0.0, 1.0], (problem.dimension, 1)), _SAMPLE, rng)
    outputs = problem.evaluate(sample, rng)["qoi_values"]
    feasibility = Feasibility(problem, rng, outputs)
    margins = feasibility.worst_margin_of_samples(outputs)
    leading = _locally_best(sample, margins)
    good = feasibility.worst_margin(sample[:, leading]) >= -MET_LIMIT
    count = max(_FEWEST_SEARCHES, _SEARCHES_PER_VARIABLE * problem.dimension)
    others = qmc.LatinHypercube(problem.dimension, rng=rng, optimization="random-cd")
    starts = np.hstack((sample[:, leading[~good]], others.random(count).T))[:, :count]
    finds = _deflated_searches(
        feasibility, starts, list(sample[:, leading[good]].T), should_stop, report
    )
    if not finds:
        return feasibility, np.zeros((problem.dimension, 0))
    return feasibility, np.column_stack(finds)


def _locally_best(designs: FloatArray, margins: FloatArray) -> IntArray:
    """Return the designs that are better than all their neighbors, the best first.

    A. Törn, S. Viitanen, "Topographical Global Optimization" (1992): every region of
    good designs that the sample has noticed keeps at least one of them.
    """
    _, neighbors = cKDTree(designs.T).query(designs.T, k=_NEIGHBORS + 1)
    best = np.flatnonzero(margins >= np.max(margins[neighbors[:, 1:]], axis=1))
    return best[np.argsort(-margins[best], kind="stable")]


def _deflated_searches(
    feasibility: Feasibility,
    starts: FloatArray,
    found: list[FloatArray],
    should_stop: ShouldStop,
    report: Report,
) -> list[FloatArray]:
    """Return ``found`` and the good designs that more searches lead to.

    Every search minimizes the deflated objective of the paper,
    ``V_r = V_0 + gamma * sum_q exp(-||x - x_q||^2 / (2 * sigma_eff^2))`` in
    normalized coordinates with ``sigma_eff = sigma_0 * sqrt(n)``. The good designs
    ``x_q`` found so far repel the searches of the next round.
    """
    dimension, count = starts.shape
    variance = _PENALTY_WIDTH**2 * dimension
    found = list(found)

    def penalty(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        gaps = designs[:, None, :] - np.array(found).reshape(-1, dimension)
        hills = _PENALTY * np.exp(-np.sum(gaps**2, axis=2) / (2.0 * variance))
        return np.sum(hills, axis=1), -np.einsum("dq,dqv->dv", hills, gaps) / variance

    at_once = max(1, min(count // _ROUNDS, _LARGEST_BATCH // (dimension * feasibility.scenario_count)))
    for first in range(0, count, at_once):
        if should_stop():
            break
        chosen = starts[:, first : first + at_once]
        report(f"Search {first + chosen.shape[1]} of {count} for separate regions")
        designs, are_good = lead_to_good_designs(feasibility, chosen, should_stop, penalty)
        if not are_good.all():  # the hills can hold a search just outside of a good region
            designs[:, ~are_good], are_good[~are_good] = lead_to_good_designs(
                feasibility, designs[:, ~are_good], should_stop
            )
        found.extend(designs[:, are_good].T)
    return found


def modes(finds: FloatArray) -> list[FloatArray]:
    """Return one design per cluster of finds, the largest cluster first.

    HDBSCAN groups the finds; each one that belongs to no cluster is a mode of its own.
    """
    count = finds.shape[1]
    if count < _SMALLEST_CLUSTER:
        return [finds[:, column] for column in range(count)]
    from sklearn.cluster import HDBSCAN  # takes a second, so not at program start

    labels = HDBSCAN(min_cluster_size=_SMALLEST_CLUSTER, copy=True).fit_predict(finds.T)
    clusters = [finds[:, labels == label] for label in range(labels.max() + 1)]
    clusters.sort(key=lambda cluster: -cluster.shape[1])
    alone = finds[:, labels < 0]
    return [
        *(_closest_to_center(cluster) for cluster in clusters),
        *(alone[:, column] for column in range(alone.shape[1])),
    ]


def neighborhood(design: FloatArray, distance: float) -> FloatArray:
    return np.column_stack(
        (np.maximum(0.0, design - distance), np.minimum(1.0, design + distance))
    )


def _closest_to_center(cluster: FloatArray) -> FloatArray:
    center = np.mean(cluster, axis=1, keepdims=True)
    return cluster[:, int(np.argmin(np.sum((cluster - center) ** 2, axis=0)))]


__all__ = ["find_good_designs", "modes", "neighborhood"]
