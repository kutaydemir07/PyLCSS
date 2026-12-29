# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What belongs to one run: its problem, the way of the search, and its result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

from pylcss.mdao.optimization import OptimizationResult

__all__ = [
    "RunHistory",
    "RunSnapshot",
    "label_of",
    "limits_of",
    "name_of",
    "read_result",
    "size_of_limits",
    "stored_result",
]


def name_of(item: Mapping[str, Any]) -> str:
    """Name of a variable or output on screen."""
    return str(item.get("display_name") or item["name"])


def label_of(item: Mapping[str, Any]) -> str:
    """What its block is called; empty if that says no more than the name."""
    return str(item.get("label") or "")


def limits_of(item: Mapping[str, Any]) -> tuple[float, float]:
    """The lower and the upper limit of a variable or output."""
    return float(item.get("min", -np.inf)), float(item.get("max", np.inf))


def size_of_limits(
    item: Mapping[str, Any], sizes: Mapping[str, tuple[float, float]]
) -> tuple[float, float]:
    """What the distance to the lower and the upper limit is measured by. Results of older
    versions do not have it."""
    lower, upper = limits_of(item)
    return sizes.get(item["name"]) or (abs(lower) or 1.0, abs(upper) or 1.0)


@dataclass(frozen=True)
class RunSnapshot:
    """The problem as it was when a run started.

    Tables elsewhere edit the live problem in place; a result must keep the names,
    units, and limits it was computed with.
    """

    variables: list[dict[str, Any]]
    objectives: list[dict[str, Any]]
    constraints: list[dict[str, Any]]
    settings: dict[str, Any]
    key: tuple[Any, ...]

    @property
    def method(self) -> str:
        return str(self.settings["method"])

    @property
    def pareto(self) -> bool:
        return self.method == "NSGA-II"

    @property
    def weighted(self) -> bool:
        """Whether the solver minimizes a weighted sum."""
        return len(self.objectives) > 1 and not self.pareto

    @property
    def limited(self) -> list[dict[str, Any]]:
        """The outputs with a limit."""
        return [item for item in self.constraints if np.isfinite(limits_of(item)).any()]


@dataclass
class RunHistory:
    """The designs that a solver compared, one entry per design in every list."""

    evaluations: list[int] = field(default_factory=list)
    inputs: list[Sequence[float]] = field(default_factory=list)
    objectives: dict[str, list[float]] = field(default_factory=dict)
    limited_outputs: dict[str, list[float]] = field(default_factory=dict)
    sum: list[float] = field(default_factory=list)
    violations: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.evaluations)

    def add(self, evaluations: int, design: Mapping[str, Any]) -> None:
        self.evaluations.append(evaluations)
        self.inputs.append(design["x"])
        for columns, values in (
            (self.objectives, design["objectives"]),
            (self.limited_outputs, design["constraints"]),
        ):
            for name, value in values.items():
                columns.setdefault(name, []).append(value)
        self.sum.append(design["cost"])
        self.violations.append(design["max_violation"])

    def stored(self) -> dict[str, Any]:
        return {**asdict(self), "inputs": np.array(self.inputs, dtype=float)}

    @classmethod
    def read(cls, stored: Mapping[str, Any]) -> RunHistory:
        """Older versions did not store the violations."""
        history = cls(**{key: value for key, value in stored.items()})
        history.inputs = list(history.inputs)
        history.violations = history.violations or [0.0] * len(history)
        return history


def stored_result(
    run: RunSnapshot, history: RunHistory, result: OptimizationResult, status: tuple[str, str]
) -> dict[str, Any]:
    """The record of a project file."""
    return {
        "run": asdict(run),
        "progress": history.stored(),
        "result": asdict(result),
        "status": status,
    }


def read_result(
    stored: Mapping[str, Any],
) -> tuple[RunSnapshot, RunHistory, OptimizationResult, tuple[str, str]]:
    run = RunSnapshot(**stored["run"])
    settings = run.settings
    if "max_evaluations" not in settings and run.method == "Nevergrad":
        settings["max_evaluations"] = settings["maxiter"]
    known = {item.name for item in fields(OptimizationResult)}
    result = {key: value for key, value in stored["result"].items() if key in known}
    return (
        run,
        RunHistory.read(stored["progress"]),
        OptimizationResult(**result),
        tuple(stored["status"]),
    )
