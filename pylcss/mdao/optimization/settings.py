# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The settings of an optimization, their defaults and their admissible values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Final

from .design_space import SCALING_MODES
from .methods import L_SHADE, METHODS, MULTI_START, SLSQP

_LARGEST_STEP: Final = 0.1

# Smallest and largest value; an open end is written as infinity.
_COUNTS: Final = {
    "max_evaluations": ("Maximum evaluations", 1),
    "ms_n_starts": ("Number of starts", 1),
    "nsga_popsize": ("Population size", 4),
    "nsga_generations": ("Generations", 1),
    "real_runs": ("The number of runs of the original functions", 1),
    "seed": ("Seed", 0),
}
_POSITIVE: Final = {
    "tol": "Termination tolerance",
    "feasibility_tol": "Constraint tolerance",
    "nsga_eta_c": "Crossover distribution index",
    "nsga_eta_m": "Mutation distribution index",
}
_PROBABILITIES: Final = {
    "nsga_crossover_prob": "Crossover probability",
    "nsga_mutation_prob": "Mutation probability",
}


@dataclass(frozen=True)
class Settings:
    """The names of the fields are the keys in project files.

    ``None`` stands for an automatic finite difference step ``eps`` (a fraction of the
    range of a variable) and for a mutation probability of one over the variables.
    """

    method: str = SLSQP
    max_evaluations: int = 5_000  # not for NSGA-II, which counts generations
    tol: float = 1e-6
    feasibility_tol: float = 1e-6
    constraint_margin: float = 0.0
    eps: float | None = None
    scaling_mode: str = "auto"
    seed: int = 42
    ms_n_starts: int = 10
    nsga_popsize: int = 100
    nsga_generations: int = 200
    nsga_crossover_prob: float = 0.9
    nsga_mutation_prob: float | None = None
    nsga_eta_c: float = 20.0
    nsga_eta_m: float = 20.0
    check_real_functions: bool = False
    real_runs: int = 20

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown optimization method {self.method!r}.")
        if self.scaling_mode not in SCALING_MODES:
            raise ValueError(f"Unknown variable scale {self.scaling_mode!r}.")
        for name, (label, smallest) in _COUNTS.items():
            value = _number(getattr(self, name), label)
            if value != int(value) or value < smallest:
                raise ValueError(f"{label} must be a whole number of at least {smallest}.")
            object.__setattr__(self, name, int(value))
        for name, label in _POSITIVE.items():
            value = _number(getattr(self, name), label)
            if value <= 0.0:
                raise ValueError(f"{label} must be greater than zero.")
            object.__setattr__(self, name, value)
        for name, label in _PROBABILITIES.items():
            if getattr(self, name) is None:
                continue
            value = _number(getattr(self, name), label)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be between 0 and 1.")
            object.__setattr__(self, name, value)
        margin = _number(self.constraint_margin, "Safety margin")
        if not 0.0 <= margin < 1.0:
            raise ValueError("Safety margin must be at least 0 and less than 1.")
        object.__setattr__(self, "constraint_margin", margin)
        if self.eps is not None:
            step = _number(self.eps, "Finite difference step")
            if not 0.0 < step <= _LARGEST_STEP:
                raise ValueError(
                    f"Finite difference step must be greater than 0 and at most {_LARGEST_STEP}."
                )
            object.__setattr__(self, "eps", step)
        object.__setattr__(self, "check_real_functions", bool(self.check_real_functions))

    @classmethod
    def read(cls, stored: Mapping[str, Any]) -> Settings:
        """Read the settings of a project file, also of older versions.

        Unknown keys are ignored. That holds for a limit of the iterations as well,
        because ``max_evaluations`` counts something else.
        """
        known = {item.name for item in fields(cls)}
        values = {key: value for key, value in stored.items() if key in known}
        method = values.setdefault("method", SLSQP) or SLSQP
        if method == "Nevergrad":
            # L-SHADE took over the global search. Its budget has the same meaning.
            method = L_SHADE
            budget = stored.get("nevergrad_budget", stored.get("maxiter"))
            if budget is not None:
                values.setdefault("max_evaluations", budget)
        values["method"] = method
        if method in (SLSQP, MULTI_START) and "tol" in values:
            # Files without a constraint tolerance used the other one for both.
            values.setdefault("feasibility_tol", values["tol"])
        if stored.get("scaling") is False:
            # That step was in the unit of each variable, not a fraction of its range.
            values.pop("eps", None)
        return cls(**values)

    def stored(self) -> dict[str, Any]:
        """The settings as plain values for a project file."""
        return asdict(self)


def _number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


__all__ = ["Settings"]
