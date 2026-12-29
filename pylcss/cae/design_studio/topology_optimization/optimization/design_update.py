# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One step of the optimizer: optimality criteria, MMA or GCMMA."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .design_region import MINIMUM_DENSITY, DesignRegion
from .mma_optimizer import SUBPROBLEM_TOLERANCE, make_mma
from .problem import TopologyOptVoxelProblem
from .pymoto_runtime import import_pymoto

# Largest change of a density in one iteration
MOVE_LIMIT = 0.2


def make_design_update(optimizer: str, problem: TopologyOptVoxelProblem, region: DesignRegion,
                       net: Any) -> Callable[[], None]:
    """A function that moves the design variables of *net*, whose response is up to date."""
    if optimizer == "OC":
        return lambda: _optimality_criteria_step(net, region)
    return _MmaStep(optimizer, problem, region, net)


class _MmaStep:
    def __init__(self, optimizer: str, problem: TopologyOptVoxelProblem, region: DesignRegion,
                 net: Any) -> None:
        self.region, self.net = region, net
        count = region.active.size
        # The densities outside the design region have normal bounds and no sensitivity. Bounds
        # that nearly touch would make the subproblem badly conditioned.
        lower = [np.full(count, MINIMUM_DENSITY)]
        if problem.is_lattice:
            lower.append(np.full(count, problem.lattice_min_density))
        limits = [net.volume_limit] + ([] if net.stress_limit is None else [net.stress_limit])
        self.mma = make_mma(import_pymoto())(
            net.variables,
            [net.scaled_goal, *limits],
            net.network,
            xmin=np.concatenate(lower),
            xmax=1.0,
            move=MOVE_LIMIT,
            verbosity=0,
            mmaversion="GCMMA" if optimizer == "GCMMA" else "MMA2007",
            epsimin=SUBPROBLEM_TOLERANCE,
            # From uniform densities, wide first asymptotes let MMA empty most of the part before
            # there is a load path. GCMMA rejects such a step itself.
            asyinit=0.5 if optimizer == "GCMMA" else 0.2,
            gcmma_maxit=10,
        )

    def __call__(self) -> None:
        scaling = self.net.stress_scaling
        if scaling is not None:
            scaling.held = True
        updated, _, _ = self.mma.step(x=np.concatenate([signal.state for signal in self.net.variables]))
        if scaling is not None:
            scaling.held = False
        density, *cells = np.split(np.asarray(updated, dtype=float), len(self.net.variables))
        self.net.design.state = self.region.clamp(density)
        if cells:
            self.net.cell_design.state = np.where(self.region.active, cells[0], 1.0)
        self.mma.iter += 1


def _optimality_criteria_step(net: Any, region: DesignRegion) -> None:
    network, active = net.network, region.active
    network.reset()
    net.scaled_goal.sensitivity = 1.0
    network.sensitivity()
    goal_gradient = net.design.sensitivity.copy()
    network.reset()
    net.volume_limit.sensitivity = 1.0
    network.sensitivity()
    volume_gradient = net.design.sensitivity.copy()

    start = net.design.state
    densities_only = net.stage_until(net.material)

    def volume(values: np.ndarray) -> float:
        net.design.state = region.clamp(_scatter(values, active))
        densities_only.response()
        return float(np.sum(net.material.state[region.part]))

    values = optimality_criteria_update(
        start[active], goal_gradient[active], volume_gradient[active], volume, region.part_target)
    net.design.state = region.clamp(_scatter(values, active))


def _scatter(values: np.ndarray, active: np.ndarray) -> np.ndarray:
    full = np.zeros(active.size)
    full[active] = values
    return full


def optimality_criteria_update(
    densities: np.ndarray,
    goal_gradient: np.ndarray,
    volume_gradient: np.ndarray,
    volume: Callable[[np.ndarray], float],
    volume_limit: float,
) -> np.ndarray:
    """Multiply every density by ``sqrt(-dC / (lambda dV))`` within the move limit.

    A bisection finds the multiplier at which the filtered and projected volume meets its limit
    (Bendsoe and Sigmund, "Topology Optimization", 2003, section 1.2).
    """
    lower = np.maximum(MINIMUM_DENSITY, densities - MOVE_LIMIT)
    upper = np.minimum(1.0, densities + MOVE_LIMIT)
    ratio = np.maximum(-goal_gradient, 0.0) / np.maximum(volume_gradient, 1e-30)

    def candidate(multiplier: float) -> np.ndarray:
        return np.clip(densities * np.sqrt(ratio / multiplier), lower, upper)

    positive = ratio[ratio > 0.0]
    if not positive.size:
        return lower
    # The volume falls when the multiplier grows. At these ends all densities sit on a bound.
    low, high = float(positive.min()) * 1e-9, float(positive.max()) * 1e6
    if volume(candidate(low)) <= volume_limit:
        return candidate(low)
    while high - low > 1e-6 * high:
        middle = float(np.sqrt(low * high))
        if volume(candidate(middle)) > volume_limit:
            low = middle
        else:
            high = middle
    return candidate(high)
