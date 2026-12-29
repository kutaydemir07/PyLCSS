# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Evaluate and judge designs for the solvers, and remember them."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pylcss.mdao.batch import EvaluationCancelled, batch_evaluator_for

from .design_space import DesignSpace
from .models import Constraint, FloatArray, Problem
from .settings import Settings

ModelFunction: TypeAlias = Callable[..., Mapping[str, Any]]

# How many designs show the typical size of the outputs.
REFERENCE_DESIGN_COUNT: Final = 5
_MIN_SCALE_RATIO: Final = 1e-3
# In scaled units. It ends a search when the optimum itself is zero.
_MIN_OBJECTIVE_SIZE: Final = 1e-4
# With this many designs a model shows whether it accepts arrays.
_ARRAY_TRIAL_SIZE: Final = 8


class SearchEnded(Exception):
    """The user stopped the search."""


class LimitReached(SearchEnded):
    """The search has used its evaluations."""


@dataclass(frozen=True)
class Scales:
    """What makes objectives and limits comparable; the same for a whole run."""

    objectives: FloatArray
    limits: FloatArray  # one row per constraint: lower, upper; infinite without a limit


@dataclass(frozen=True)
class Designs:
    """Evaluated designs, one per row, in unit coordinates.

    ``objective`` is the scaled weighted sum, ``violation`` the largest violation of a
    limit relative to its size. Both are infinite for designs that failed.
    """

    x: FloatArray
    outputs: FloatArray
    objective: FloatArray
    violation: FloatArray

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, rows: Any) -> Designs:
        return Designs(
            self.x[rows], self.outputs[rows], self.objective[rows], self.violation[rows]
        )

    @property
    def valid(self) -> NDArray[np.bool_]:
        return np.isfinite(self.objective)

    @classmethod
    def join(cls, parts: Sequence[Designs]) -> Designs:
        return cls(
            np.vstack([part.x for part in parts]),
            np.vstack([part.outputs for part in parts]),
            np.concatenate([part.objective for part in parts]),
            np.concatenate([part.violation for part in parts]),
        )


class Evaluator:
    """Runs a model for points of the unit box. Known designs are not run again."""

    def __init__(
        self,
        model: ModelFunction,
        problem: Problem,
        settings: Settings,
        *,
        limit: int | None = None,
        scales: Scales | None = None,
        should_stop: Callable[[], bool] = lambda: False,
        on_design: Callable[[Designs, Designs | None], None] | None = None,
    ) -> None:
        self.problem = problem
        self.space = DesignSpace(problem.variables, settings.scaling_mode)
        self.tolerance = settings.feasibility_tol
        self.output_names = tuple(
            dict.fromkeys(item.name for item in (*problem.objectives, *problem.constraints))
        )
        self.evaluations = 0
        self.failures = 0
        self.error = ""  # of the first design that failed
        self.scales = scales
        self._model = model
        self._limit = limit
        self._should_stop = should_stop
        self._on_design = on_design
        self._known: dict[bytes, FloatArray] = {}
        self._best: Designs | None = None

        places = {name: index for index, name in enumerate(self.output_names)}
        self._objective_places = [places[item.name] for item in problem.objectives]
        self._constraint_places = [places[item.name] for item in problem.constraints]
        self._bounds = _limits_with_margin(problem.constraints, settings.constraint_margin)
        # Constraint and side (0 lower, 1 upper) of every limit that is not open.
        self._limited, self._side = np.nonzero(np.isfinite(self._bounds))
        prescribed = self._bounds[self._limited, 0] == self._bounds[self._limited, 1]
        self._inequalities = np.flatnonzero(~prescribed)
        self._equalities = np.flatnonzero(prescribed & (self._side == 0))
        self.directions = np.array(
            [1.0 if item.minimize else -1.0 for item in problem.objectives]
        )
        self._weights = self.directions * [item.weight for item in problem.objectives]

    # -- running the model ---------------------------------------------------------
    @property
    def remaining(self) -> float:
        """Evaluations left before the limit."""
        return np.inf if self._limit is None else self._limit - self.evaluations

    @property
    def stopped(self) -> bool:
        return self._should_stop()

    def outputs(self, x: ArrayLike) -> FloatArray:
        """Outputs of one design per row; NaN where the model failed.

        Raises :class:`SearchEnded` when the user stops the search, and
        :class:`LimitReached` when a design is left after the last evaluation.
        """
        physical = self.space.to_physical(np.atleast_2d(np.asarray(x, dtype=float)))
        keys = [row.tobytes() for row in physical]
        missing = {
            key: index for index, key in enumerate(keys) if key not in self._known
        }
        waiting, size = list(missing.values()), _ARRAY_TRIAL_SIZE
        while waiting:
            if self._should_stop():
                raise SearchEnded
            if self.remaining <= 0:
                raise LimitReached
            size = int(min(size, self.remaining))
            rows, waiting = waiting[:size], waiting[size:]
            arrays_work = self._run([keys[row] for row in rows], physical[rows])
            # Single designs keep every finished evaluation when a run is stopped.
            size = max(1, len(waiting)) if arrays_work else 1
        return np.array([self._known[key] for key in keys])

    def _run(self, keys: Sequence[bytes], physical: FloatArray) -> bool:
        """Evaluate new designs; returns whether the model accepted arrays."""
        inputs = {**dict(zip(self.space.names, physical.T)), **self.problem.parameters}
        try:
            result = batch_evaluator_for(self._model).evaluate(
                inputs, self.output_names, len(keys), should_stop=self._should_stop
            )
        except EvaluationCancelled:
            raise SearchEnded from None
        for index, (key, values) in enumerate(zip(keys, result.values.T)):
            self.evaluations += 1
            self._known[key] = np.array(values)
            if not np.isfinite(values).all():
                self._known[key][:] = np.nan
                self.failures += 1
                self.error = self.error or self._reason(result.errors.get(index), values)
        return result.vectorized

    def _reason(self, error: str | None, values: FloatArray) -> str:
        if error:
            return f"The model stopped with {error}"
        names = [
            name for name, value in zip(self.output_names, values) if not np.isfinite(value)
        ]
        return f"These quantities of interest are not finite numbers: {', '.join(names)}"

    # -- judging designs -----------------------------------------------------------
    def evaluate(self, x: ArrayLike) -> Designs:
        """Run and judge one design per row, and remember the best one."""
        points = np.atleast_2d(np.asarray(x, dtype=float))
        designs = self.judge(points, self.outputs(points))
        found = designs if self._best is None else Designs.join([self._best, designs])
        self._best = found[[self.best_row(found)]]
        return designs

    def judge(self, x: FloatArray, outputs: FloatArray) -> Designs:
        """Score outputs that are known already."""
        failed = ~np.isfinite(outputs).all(axis=1)
        scales = self.scales or self._scales_from(outputs)
        if not failed.all():
            self.scales = scales
        objective = outputs[:, self._objective_places] @ (self._weights / scales.objectives)
        distances = self._distances(outputs) / scales.limits[self._limited, self._side]
        violation = np.max(-distances, axis=1, initial=0.0)
        return Designs(
            x,
            outputs,
            np.where(failed, np.inf, objective),
            np.where(failed, np.inf, violation),
        )

    def best_row(self, designs: Designs) -> int:
        """Prefer a feasible design, then the lower violation, then the objective."""
        return int(np.lexsort((designs.objective, self.excess(designs.violation)))[0])

    def excess(self, violation: FloatArray) -> FloatArray:
        """Violations, but zero within the constraint tolerance."""
        return np.where(violation > self.tolerance, violation, 0.0)

    @property
    def best(self) -> Designs | None:
        """The best design so far as a single row; ``None`` if every design failed."""
        return self._best if self._best is not None and self._best.valid[0] else None

    @property
    def feasible(self) -> bool:
        """Whether a design that meets all limits was found."""
        return self.best is not None and self.best.violation[0] <= self.tolerance

    def known(self, x: FloatArray) -> Designs:
        """Those of the designs that were run already, for a search that was stopped."""
        keys = [row.tobytes() for row in self.space.to_physical(x)]
        rows = [index for index, key in enumerate(keys) if key in self._known]
        outputs = np.array([self._known[keys[row]] for row in rows])
        return self.judge(x[rows], outputs.reshape(-1, len(self.output_names)))

    def report(self, design: Designs, front: Designs | None = None) -> None:
        """Show a design, and the Pareto front so far, while the search goes on."""
        if self._on_design is not None and design.valid[0]:
            self._on_design(design, front)

    def _distances(self, outputs: FloatArray) -> FloatArray:
        """Distance to every limit in output units; negative beyond it."""
        values = outputs[:, self._constraint_places][:, self._limited]
        bounds = self._bounds[self._limited, self._side]
        return np.where(self._side == 0, values - bounds, bounds - values)

    # -- residuals for gradient-based solvers --------------------------------------
    def limit_residuals(self, outputs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Scaled distances to the limits, one column per limit.

        The first matrix belongs to inequalities, which must not be negative. The second
        belongs to outputs with a prescribed value and must be zero.
        """
        distances = self._distances(outputs)
        distances = distances / self.scales.limits[self._limited, self._side]
        return distances[:, self._inequalities], distances[:, self._equalities]

    def objective_size(self, design: Designs) -> float:
        """What a change of the weighted sum is measured by: its terms, which can cancel out."""
        terms = design.outputs[0, self._objective_places] * self._weights
        return max(float(np.abs(terms / self.scales.objectives).sum()), _MIN_OBJECTIVE_SIZE)

    # -- scales --------------------------------------------------------------------
    def find_scales(self, start: FloatArray) -> None:
        """Fix the scales before the search.

        A limit is judged by its own size. Several objectives, and limits that are zero
        or negligible, also need the size of the outputs, which a few designs spread over
        the ranges show. They do not depend on ``start``, so that a weighted sum means the
        same in every run.
        """
        if self.scales is not None:
            return
        known = self.outputs(start)
        if self._needs_samples(known[0]):
            known = self.outputs(self.space.sample(REFERENCE_DESIGN_COUNT, seed=0))
        if np.isfinite(known).all(axis=1).any():
            self.scales = self._scales_from(known)

    def _needs_samples(self, outputs: FloatArray) -> bool:
        objectives = self.problem.objectives
        if len(objectives) > 1 and any(item.scale is None for item in objectives):
            return True
        if not np.isfinite(outputs).all():
            return True
        negligible = _MIN_SCALE_RATIO * np.abs(outputs[self._constraint_places])
        return bool((np.abs(self._bounds) <= negligible[:, None]).any())

    def _scales_from(self, outputs: FloatArray) -> Scales:
        valid = outputs[np.isfinite(outputs).all(axis=1)]
        single = len(self.problem.objectives) == 1
        objectives = []
        for item, place in zip(self.problem.objectives, self._objective_places):
            values = valid[:, place]
            automatic = _typical_size(values) if single else _typical_range(values)
            objectives.append(automatic if single or item.scale is None else item.scale)
        limits = [
            limit_sizes(*bounds, _typical_size(valid[:, place]))
            for bounds, place in zip(self._bounds.tolist(), self._constraint_places)
        ]
        return Scales(np.array(objectives, dtype=float), np.reshape(limits, (-1, 2)))

    def objective_scales(self) -> dict[str, float]:
        names = (item.name for item in self.problem.objectives)
        return dict(zip(names, self.scales.objectives.tolist()))

    # -- values for people ---------------------------------------------------------
    def describe(self, designs: Designs) -> list[dict[str, Any]]:
        """Designs with the names and units of the problem, as in ``OptimizationResult``.

        ``cost`` is the weighted sum that is minimized, or the value of a single objective.
        """
        objectives = [item.name for item in self.problem.objectives]
        constraints = [item.name for item in self.problem.constraints]
        single = self._objective_places[0] if len(objectives) == 1 else None
        costs = designs.objective if single is None else designs.outputs[:, single]
        broken = designs.violation > self.tolerance
        described = []
        for row, (x, cost, values, violation) in enumerate(
            zip(
                self.space.to_physical(designs.x).tolist(),
                costs.tolist(),
                designs.outputs.tolist(),
                designs.violation.tolist(),
            )
        ):
            outputs = dict(zip(self.output_names, values))
            described.append(
                {
                    "x": x,
                    "cost": cost,
                    "objectives": {name: outputs[name] for name in objectives},
                    "constraints": {name: outputs[name] for name in constraints},
                    "max_violation": violation,
                    "violations": self._violation_amounts(designs[[row]]) if broken[row] else {},
                }
            )
        return described

    def _violation_amounts(self, design: Designs) -> dict[str, float]:
        """How far outputs are beyond their limits, if more than the tolerance."""
        beyond = -self._distances(design.outputs)[0]
        relative = beyond / self.scales.limits[self._limited, self._side]
        return {
            self.problem.constraints[index].name: float(amount)
            for index, amount, share in zip(self._limited, beyond, relative)
            if share > self.tolerance
        }

    def limit_sizes(self) -> dict[str, tuple[float, float]]:
        names = (item.name for item in self.problem.constraints)
        return dict(zip(names, map(tuple, self.scales.limits.tolist())))


def limit_sizes(lower: float, upper: float, reference: float) -> tuple[float, float]:
    """What violations of the lower and the upper limit are divided by.

    A limit counts by its own size, so an open or far-away opposite limit does not loosen
    it. ``reference``, the typical size of the output, stands in for limits that are zero
    or negligible. A narrow band counts by its width.
    """
    smallest = _MIN_SCALE_RATIO * reference
    sizes = [max(abs(limit), smallest) if limit else reference for limit in (lower, upper)]
    width = upper - lower
    if 0.0 < width < np.inf:
        sizes = [min(size, width) for size in sizes]
    return sizes[0], sizes[1]


def _typical_size(values: FloatArray) -> float:
    sizes = np.abs(values[values != 0.0])
    return float(np.median(sizes)) if len(sizes) else 1.0


def _typical_range(values: FloatArray) -> float:
    """How much an output changes over the ranges, without the extreme designs."""
    if len(values) > 1:
        low, high = np.percentile(values, [25, 75])
        if high - low > 1e-9 * np.abs(values).max():
            return float(high - low)
    return _typical_size(values)


def _limits_with_margin(constraints: Sequence[Constraint], margin: float) -> FloatArray:
    """Lower and upper limits, moved inward by a fraction of their size.

    A prescribed value and a limit of zero stay where they are.
    """
    bounds = np.array([(item.min_val, item.max_val) for item in constraints], dtype=float)
    bounds = bounds.reshape(-1, 2)
    width = bounds[:, 1:] - bounds[:, :1]
    if margin:
        size = np.where(np.isfinite(bounds), np.minimum(np.abs(bounds), width), 0.0)
        bounds = bounds + margin * size * [1.0, -1.0]
    crossed = bounds[:, 0] > bounds[:, 1]
    if crossed.any():
        names = ", ".join(item.name for item, wrong in zip(constraints, crossed) if wrong)
        raise ValueError(f"The safety margin is larger than the allowed range of: {names}.")
    return bounds


__all__ = [
    "Designs",
    "Evaluator",
    "LimitReached",
    "ModelFunction",
    "Scales",
    "SearchEnded",
    "limit_sizes",
]
