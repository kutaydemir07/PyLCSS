# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The result of one output, and how a project stores it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .design import FloatArray
from .effects import MainEffects

__all__ = ["SobolResult"]

_NEGLIGIBLE = 0.01
_STORED_NAMES = {  # field -> name in the file
    "inputs": "variable_names",
    "first": "first_order",
    "total": "total_order",
    "second": "second_order",
    "first_spread": "confidence_first",
    "total_spread": "confidence_total",
    "second_spread": "confidence_second",
}


@dataclass(frozen=True)
class SobolResult:
    """First-order, total-order and second-order indices of one output.

    The spreads are half the widths of the 95 % confidence intervals. A result of an older
    project can lack ``second``, and has no statistics of the output and no ``effects``.
    """

    unit: str
    inputs: list[str]
    distributions: list[str]
    first: FloatArray
    total: FloatArray
    first_spread: FloatArray
    total_spread: FloatArray
    base_samples: int
    model_runs: int
    failed_runs: int
    accuracy: float = 0.05  # that was wanted for S1 and ST
    second: FloatArray | None = None
    second_spread: FloatArray | None = None
    mean: float = float("nan")
    deviation: float = float("nan")
    lowest: float = float("nan")
    highest: float = float("nan")
    extreme_share: float = 0.0  # of the variance, held by the most extreme 0.1 % of the values
    effects: MainEffects | None = None

    @property
    def order(self) -> np.ndarray:
        """The numbers of the inputs, the one with the largest total order first."""
        return np.argsort(-np.nan_to_num(self.total, nan=-np.inf), kind="stable")

    @property
    def influential(self) -> np.ndarray:
        """The inputs of :attr:`order` with more than 1 % of the variance; at least one."""
        return self.order[:max(np.count_nonzero(self.total > _NEGLIGIBLE), 1)]

    @property
    def uncertainty(self) -> float:
        """The largest half width of any interval of S1 or ST."""
        return float(np.max([self.first_spread, self.total_spread]))

    @property
    def converged(self) -> bool:
        """Whether every S1 and ST is as accurate as wanted."""
        return self.uncertainty <= self.accuracy

    @property
    def ruled_by_extremes(self) -> bool:
        """Whether a few values make up the variance, so that neither indices nor intervals hold.

        This happens where the model nearly divides by zero. The variance then grows with every
        further sample. The share is 1 % for a normal and 5 % for an exponential distribution.
        """
        return self.extreme_share > 0.5

    @property
    def sufficient_base_samples(self) -> int:
        """About how many base samples make this result converge.

        The error falls with the number of samples to a power between 1/2 (random samples) and
        1 (a Sobol sequence and a smooth output).
        """
        return int(np.ceil(self.base_samples * (self.uncertainty / self.accuracy) ** 1.5))

    def stored(self) -> dict[str, Any]:
        """This result for :func:`pylcss.project.records.write_record`."""
        values = {_STORED_NAMES.get(field.name, field.name): getattr(self, field.name) for field in fields(self)}
        if self.effects is not None:
            values["effects"] = {field.name: getattr(self.effects, field.name) for field in fields(self.effects)}
        return values

    @classmethod
    def from_stored(cls, stored: Mapping[str, Any]) -> SobolResult:
        """Read :meth:`stored`, also from projects of the versions that counted dropped blocks."""
        values = {field.name: stored[_STORED_NAMES.get(field.name, field.name)] for field in fields(cls)
                  if _STORED_NAMES.get(field.name, field.name) in stored}
        if "dropped_blocks" in stored:
            count = len(stored["variable_names"])
            columns = 2 * count + 2 if stored["calc_second_order"] else count + 2
            values["failed_runs"] = stored["dropped_blocks"]
            values["model_runs"] = (stored["base_samples"] + stored["dropped_blocks"]) * columns
            for name in ("second", "second_spread"):
                values[name] = _symmetric(values[name])
        if values.get("effects") is not None:
            values["effects"] = MainEffects(**values["effects"])
        return cls(**values)


def _symmetric(upper: FloatArray | None) -> FloatArray | None:
    """Older projects hold only the upper half of the matrix."""
    return None if upper is None else np.where(np.isfinite(upper), upper, upper.T)
