# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Evaluate one design and keep every value of the model, not only its outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from pylcss.mdao.steps import nearest_step

from .compilation import compile_systems
from .connections import connect_systems
from .model import SystemModel
from .types import InputSpec, SystemRecord

__all__ = ["DesignResult", "DesignValue", "SingleDesign", "start_value"]


@dataclass(frozen=True)
class DesignValue:
    """One result, and the limits that it has to keep."""

    name: str
    unit: str
    value: float
    lower: float = -math.inf
    upper: float = math.inf
    label: str = ""  # title of its block, if it says more than the name
    inner: bool = False  # no output of a system, only calculated on the way

    @property
    def is_kept(self) -> bool:
        """Whether the value is a number inside its limits."""
        return self.lower <= self.value <= self.upper


@dataclass(frozen=True)
class DesignResult:
    values: tuple[DesignValue, ...]
    seconds: float


class SingleDesign:
    """The systems as one model that returns every value."""

    def __init__(self, systems: Sequence[SystemRecord]) -> None:
        self._models = compile_systems(systems, inner_values=True)
        self._model: SystemModel | None = None
        self.inputs: list[InputSpec] = list(connect_systems(self._models).inputs)

    def __eq__(self, other: object) -> bool:
        """Whether both calculate the same."""
        return isinstance(other, SingleDesign) and self._models == other._models

    __hash__ = None  # type: ignore[assignment]

    def evaluate(self, inputs: Mapping[str, float]) -> DesignResult:
        """Run the model once; its first run also imports the code of the functions."""

        if self._model is None:
            self._model = SystemModel.from_models(self._models, every_output=True)
        start = perf_counter()
        results = self._model(**{item["name"]: float(inputs[item["name"]]) for item in self.inputs})
        seconds = perf_counter() - start
        return DesignResult(
            tuple(
                DesignValue(
                    item["name"],
                    str(item.get("unit", "-")),
                    _number(results[item["name"]]),
                    float(item.get("req_min", -math.inf)),
                    float(item.get("req_max", math.inf)),
                    item.get("label", ""),
                    bool(item.get("inner")),
                )
                for item in self._model.outputs
            ),
            seconds,
        )


def start_value(spec: InputSpec) -> float:
    """The allowed value in the middle of the range of an input."""

    lower, upper = float(spec["min"]), float(spec["max"])
    middle = (lower + upper) / 2
    return float(nearest_step(middle, lower, upper, spec["step"])) if spec.get("step") else middle


def _number(value: object) -> float:
    """A result as a number; one that is none, such as a list of frequencies, becomes NaN."""

    try:
        return float(np.asarray(value).item())
    except (TypeError, ValueError):
        return math.nan
