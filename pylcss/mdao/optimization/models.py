# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Problem and result of an optimization, in the units of the model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class Variable:
    """A design variable and its bounds.

    With a ``step`` only ``min_val``, ``min_val + step`` and so on are allowed.
    """

    name: str
    min_val: float
    max_val: float
    step: float | None = None

    def __post_init__(self) -> None:
        if not self.min_val <= self.max_val:
            raise ValueError(f"Variable {self.name!r} needs a lower bound below its upper bound.")
        if self.step is not None and not (np.isfinite(self.step) and self.step > 0.0):
            raise ValueError(f"The step of {self.name!r} must be greater than zero.")

    @classmethod
    def read(cls, item: Mapping[str, Any]) -> Variable:
        """Take a design variable from an item of a ``DesignProblem``."""
        step = item.get("step")
        return cls(
            item["name"], float(item["min"]), float(item["max"]), None if step is None else float(step)
        )


@dataclass(frozen=True)
class Objective:
    """An output to minimize or maximize.

    A weighted sum divides the output by ``scale``; ``None`` is automatic.
    """

    name: str
    weight: float = 1.0
    minimize: bool = True
    scale: float | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weight) and self.weight >= 0.0):
            raise ValueError(f"The weight of {self.name!r} must not be negative.")
        if self.scale is not None and not (np.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"The scale of {self.name!r} must be greater than zero.")


@dataclass(frozen=True)
class Constraint:
    """The limits of an output."""

    name: str
    min_val: float = -np.inf
    max_val: float = np.inf

    def __post_init__(self) -> None:
        if not self.min_val <= self.max_val:
            raise ValueError(f"Constraint {self.name!r} needs a lower limit below its upper limit.")


@dataclass(frozen=True)
class Problem:
    """What to optimize; ``parameters`` are inputs that keep their value."""

    variables: tuple[Variable, ...]
    objectives: tuple[Objective, ...]
    constraints: tuple[Constraint, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.variables:
            raise ValueError("Optimization needs at least one design variable.")
        if not self.objectives:
            raise ValueError("Optimization needs at least one objective.")
        for items in (self.variables, self.objectives, self.constraints):
            names = [item.name for item in items]
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(f"These names are used twice: {', '.join(repeated)}.")
        if not any(item.weight for item in self.objectives):
            raise ValueError("At least one objective must have a positive weight.")

    @classmethod
    def read(
        cls,
        variables: Sequence[Mapping[str, Any]],
        objectives: Sequence[Mapping[str, Any]],
        constraints: Sequence[Mapping[str, Any]] = (),
        parameters: Mapping[str, Any] | None = None,
    ) -> Problem:
        """Take the problem from the items of a ``DesignProblem``."""
        return cls(
            tuple(Variable.read(item) for item in variables),
            tuple(
                Objective(
                    item["name"],
                    float(item.get("weight", 1.0)),
                    bool(item.get("minimize", True)),
                    None if item.get("scale") is None else float(item["scale"]),
                )
                for item in objectives
            ),
            tuple(
                Constraint(
                    item["name"],
                    float(item.get("min", -np.inf)),
                    float(item.get("max", np.inf)),
                )
                for item in constraints
            ),
            dict(parameters or {}),
        )


@dataclass
class OptimizationResult:
    """The best design of a run, and how the run ended.

    ``converged``: a solver found no better design nearby. ``budget_completed``: a search
    used all evaluations it was given. ``cost`` is the weighted sum of several objectives,
    the value of a single one, or the distance of a Pareto design to the ideal point.

    ``max_violation`` is relative to the limit. ``violations`` holds the amounts beyond
    the limits in output units, for the outputs outside the constraint tolerance.
    ``limit_sizes`` holds what the lower and the upper limit are measured by.

    ``start`` and the items of ``pareto_front`` hold the fields ``x`` to ``violations`` of
    one design. ``start`` is ``None`` if the model failed there.

    ``real_check`` exists for models with surrogates. It counts the ``runs`` of the
    original functions, says whether they ``confirmed`` the design, and holds the largest
    relative error of the surrogates at the first and the last checked design.
    """

    x: FloatArray
    cost: float
    objectives: dict[str, float]
    constraints: dict[str, float]
    max_violation: float
    message: str
    success: bool
    pareto_front: list[dict[str, Any]] | None = None
    feasibility_tolerance: float = 1e-6
    converged: bool = False
    budget_completed: bool = False
    violations: dict[str, float] = field(default_factory=dict)
    limit_sizes: dict[str, tuple[float, float]] = field(default_factory=dict)
    evaluations: int = 0
    failed_evaluations: int = 0
    real_check: dict[str, Any] | None = None
    objective_scales: dict[str, float] = field(default_factory=dict)
    start: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)

    def with_design(self, design: Mapping[str, Any]) -> OptimizationResult:
        """The same run with another design, for example of the Pareto front."""
        return replace(self, **{"violations": {}, **design})


__all__ = [
    "Constraint",
    "FloatArray",
    "Objective",
    "OptimizationResult",
    "Problem",
    "Variable",
]
