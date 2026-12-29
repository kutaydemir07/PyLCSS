# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""When the projection gets sharper and when the optimization has converged."""

from __future__ import annotations

import math

from .problem import (
    PROJECTION_BETA_FIRST,
    PROJECTION_LEVEL_ITERATIONS,
    TopologyOptVoxelProblem,
)

# A design is not converged while more than this share of the design region is grey.
MAXIMUM_GREY_FRACTION = 0.5


class ProjectionSchedule:
    """Doubles beta from its first to its last value, each time the goal has settled."""

    def __init__(self, problem: TopologyOptVoxelProblem) -> None:
        self.beta = PROJECTION_BETA_FIRST
        self.last_beta = problem.projection_beta
        self.tolerance = problem.tol
        levels = max(1, math.ceil(math.log2(self.last_beta / self.beta)))
        # All levels fit into the first 80 % of the iterations.
        self.level_iterations = max(
            1, min(PROJECTION_LEVEL_ITERATIONS, int(0.8 * problem.max_iter / levels)))
        self.minimum_dwell = max(3, min(self.level_iterations, self.level_iterations // 3))
        self.last_step = 0

    @property
    def complete(self) -> bool:
        return self.beta >= self.last_beta

    def advance(self, iteration: int, objective_change: float | None) -> bool:
        """Double beta if this level is over; return whether it changed."""
        if self.complete or iteration < 2:
            return False
        age = iteration - self.last_step
        settled = objective_change is not None and objective_change < self.tolerance
        if age < self.level_iterations and not (settled and age >= self.minimum_dwell):
            return False
        self.beta = min(2.0 * self.beta, self.last_beta)
        self.last_step = iteration
        return True


class ConvergenceTest:
    """The goal changes less than the tolerance in several iterations and the limits are met.

    The largest density change is not used: a single voxel that oscillates at the boundary would
    keep the run going until the maximum number of iterations.
    """

    def __init__(self, problem: TopologyOptVoxelProblem) -> None:
        self.tolerance = problem.tol
        self.patience = problem.patience
        self.density_tolerance = max(2.0 * problem.tol, 0.015)
        self.minimum_iterations = min(problem.max_iter, max(10, 2 * problem.patience))
        self.restart()

    def restart(self) -> None:
        """Count from the start again, because the problem has changed."""
        self.objective_change: float | None = None
        self._previous: float | None = None
        self._settled_iterations = 0

    def update(self, iteration: int, objective: float, density_change: float, *,
               iterations_at_level: int, acceptable: bool) -> bool:
        """Add one iteration; *acceptable* says whether its design meets all limits."""
        if self._previous is None:
            self._previous = objective
            return False
        self.objective_change = abs(objective - self._previous) / max(abs(objective), 1e-12)
        self._previous = objective
        settled = (
            acceptable
            and self.objective_change < self.tolerance
            and density_change < self.density_tolerance
            and iterations_at_level >= max(3, self.patience)
        )
        self._settled_iterations = self._settled_iterations + 1 if settled else 0
        return iteration >= self.minimum_iterations and self._settled_iterations >= self.patience
