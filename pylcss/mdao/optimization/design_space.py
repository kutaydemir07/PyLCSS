# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The design variables as a unit box, in which every solver works."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats.qmc import LatinHypercube

from ..steps import nearest_step
from .models import FloatArray, Variable

SCALING_MODES: Final = ("auto", "linear", "log")
_LOG_SCALING_RATIO: Final = 1e3


def uses_log_scaling(lower: float, upper: float, mode: str = "auto") -> bool:
    """Whether a variable has a logarithmic scale: automatic from three decades on."""
    if mode not in SCALING_MODES:
        raise ValueError(f"Unknown variable scale {mode!r}.")
    if not 0.0 < lower < upper < np.inf:
        return False
    return mode == "log" or (mode == "auto" and upper / lower >= _LOG_SCALING_RATIO)


class DesignSpace:
    """Convert between physical designs and points of the unit box ``[0, 1]^dimension``.

    Fixed variables, whose bounds are equal, are not part of the box. A variable with a
    step always gets the closest value that is allowed.
    """

    def __init__(self, variables: Sequence[Variable], scaling_mode: str = "auto") -> None:
        self.names = tuple(item.name for item in variables)
        self.lower = np.array([item.min_val for item in variables], dtype=float)
        self.upper = np.array([item.max_val for item in variables], dtype=float)
        if not np.isfinite([self.lower, self.upper]).all():
            raise ValueError("Every design variable needs finite bounds.")
        self._stepped = [
            (place, (item.min_val, item.max_val, item.step))
            for place, item in enumerate(variables)
            if item.step is not None
        ]
        self.upper = self.allowed(self.upper)
        self._free = self.lower < self.upper
        stepped = np.isin(np.arange(len(self.names)), [place for place, _ in self._stepped])
        self.continuous = ~stepped[self._free]  # coordinates of the box without a step
        self._log = np.array(
            [uses_log_scaling(item.min_val, item.max_val, scaling_mode) for item in variables],
            dtype=bool,
        )
        if scaling_mode == "log" and (self._free & ~self._log).any():
            names = ", ".join(np.array(self.names)[self._free & ~self._log])
            raise ValueError(f"A logarithmic scale needs a lower bound above zero for: {names}.")
        self._origin = self._scaled(self.lower)
        self._width = self._scaled(self.upper) - self._origin

    @property
    def dimension(self) -> int:
        """Number of variables that can change."""
        return int(self._free.sum())

    def to_physical(self, x: ArrayLike) -> FloatArray:
        """One design or one per row, always inside the bounds."""
        x = np.asarray(x, dtype=float)
        designs = np.broadcast_to(self._origin, (*x.shape[:-1], len(self.names))).copy()
        designs[..., self._free] += x * self._width[self._free]
        designs[..., self._log] = np.exp(designs[..., self._log])
        return self.allowed(designs)

    def to_unit(self, designs: ArrayLike) -> FloatArray:
        designs = np.clip(np.asarray(designs, dtype=float), self.lower, self.upper)
        offset = self._scaled(designs) - self._origin
        return offset[..., self._free] / self._width[self._free]

    def allowed(self, designs: ArrayLike) -> FloatArray:
        """The closest physical designs inside the bounds and on the steps."""
        designs = np.clip(np.array(designs, dtype=float), self.lower, self.upper)
        for place, steps in self._stepped:
            designs[..., place] = nearest_step(designs[..., place], *steps)
        return designs

    def snapped(self, x: FloatArray) -> FloatArray:
        """The points of the box that belong to allowed values."""
        return self.to_unit(self.to_physical(x)) if self._stepped else x

    def neighbors(self, x: FloatArray) -> FloatArray:
        """The points one step away from ``x`` in one of the variables with a step."""
        design = self.to_physical(x)
        moved = []
        for place, (_lower, _upper, step) in self._stepped:
            for value in (design[place] - step, design[place] + step):
                if self.lower[place] - step / 2 < value < self.upper[place] + step / 2:
                    moved.append(design.copy())
                    moved[-1][place] = value
        return self.to_unit(np.reshape(moved, (-1, len(self.names))))

    def center(self) -> FloatArray:
        """The physical design in the middle of all ranges."""
        return self.to_physical(np.full(self.dimension, 0.5))

    def sample(self, count: int, seed: int | None) -> FloatArray:
        """Points of the unit box, spread by Latin hypercube sampling."""
        if not self.dimension:
            return np.empty((count, 0))
        return LatinHypercube(self.dimension, seed=seed).random(count)

    def _scaled(self, designs: FloatArray) -> FloatArray:
        scaled = np.array(designs, dtype=float)
        scaled[..., self._log] = np.log(scaled[..., self._log])
        return scaled


__all__ = ["SCALING_MODES", "DesignSpace", "uses_log_scaling"]
