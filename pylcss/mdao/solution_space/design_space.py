# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The inputs of a model, seen as normalized design variables.

The algorithms only see the variables that they may change, each from 0 to 1. A variable
with a step has one cell of equal width for each allowed value, so a uniform sample of a
box holds every allowed value equally often. The share of good designs then counts
allowed values, and the box of such a variable starts and ends at the border of a cell.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import qmc

from ..steps import nearest_step, step_count
from .contracts import BoolArray, FloatArray


class DesignSpace:
    """Design ranges, steps and held ranges of all inputs of a model.

    ``steps`` holds 0 for continuous inputs. ``held`` has one row ``(lower, upper)`` per
    input, NaN for the free ones: every value of a held range occurs, and the box keeps
    it. Inputs whose range is a single value are held there.
    """

    def __init__(
        self,
        lower: FloatArray,
        upper: FloatArray,
        steps: Optional[FloatArray] = None,
        held: Optional[FloatArray] = None,
    ) -> None:
        self.lower = np.array(lower, dtype=float)
        self.upper = np.array(upper, dtype=float)
        count = self.lower.size
        self.steps = np.zeros(count) if steps is None else np.array(steps, dtype=float)
        held = np.full((count, 2), np.nan) if held is None else np.array(held, float)
        self._validate(held)

        self._start = self.lower.copy()
        self._size = self.upper - self.lower
        for row in np.flatnonzero(self.steps):
            cells = step_count(self.lower[row], self.upper[row], self.steps[row])
            self._start[row] -= 0.5 * self.steps[row]
            self._size[row] = cells * self.steps[row] if cells > 1 else 0.0
        single = self._size == 0.0
        held[single] = self.lower[single, None]
        self.free: BoolArray = np.isnan(held[:, 0])
        if not self.free.any():
            raise ValueError("At least one design variable needs a range.")
        self._held = self._on_steps(self._to_unit(held), ~self.free)

    @classmethod
    def of_problem(
        cls, problem: object, lower: FloatArray, upper: FloatArray, **options: object
    ) -> "DesignSpace":
        """Take the steps from the design variables of the problem."""
        variables = getattr(problem, "design_variables", ())
        steps = [float(item.get("step") or 0.0) for item in variables]
        return cls(lower, upper, steps if len(steps) == len(lower) else None, **options)

    def _validate(self, held: FloatArray) -> None:
        count = self.lower.size
        if self.lower.ndim != 1 or count == 0 or self.upper.shape != (count,):
            raise ValueError("The design ranges must be equally long, non-empty vectors.")
        if not np.all(np.isfinite(self.lower) & np.isfinite(self.upper)):
            raise ValueError("The design ranges must be finite.")
        if np.any(self.lower > self.upper):
            raise ValueError("A design range ends before it starts.")
        if self.steps.shape != (count,) or not np.all(self.steps >= 0.0):
            raise ValueError("Each step must be positive, or 0 for no step.")
        if held.shape != (count, 2):
            raise ValueError("Held ranges need one row for each design variable.")
        kept = ~np.isnan(held[:, 0])
        if np.any(np.isnan(held[kept])) or np.any(held[kept, 0] > held[kept, 1]):
            raise ValueError("A held range ends before it starts.")
        if np.any(held[kept, 0] < self.lower[kept]) or np.any(
            held[kept, 1] > self.upper[kept]
        ):
            raise ValueError("A held range must lie inside the design range.")

    @property
    def dimension(self) -> int:
        """Number of variables that the algorithms may change."""
        return int(np.count_nonzero(self.free))

    @property
    def cell_widths(self) -> FloatArray:
        """Width of one allowed value for each free variable, 0 without a step."""
        return self.steps[self.free] / self._size[self.free]

    # ---- Designs ---------------------------------------------------------------

    def values(self, designs: FloatArray, held: FloatArray) -> FloatArray:
        """Return the model inputs for normalized free and held rows."""
        unit = np.empty((self.lower.size, designs.shape[1]))
        unit[self.free] = designs
        unit[~self.free] = held
        values = self._start[:, None] + unit * self._size[:, None]
        for row in np.flatnonzero(self.steps):
            values[row] = nearest_step(
                values[row], self.lower[row], self.upper[row], self.steps[row]
            )
        return np.clip(values, self.lower[:, None], self.upper[:, None])

    def random_held(self, count: int, rng: np.random.Generator) -> FloatArray:
        """Return random values of the held ranges in normalized units."""
        return latin_hypercube(self._held, count, rng)

    def held_scenarios(self, rng: np.random.Generator) -> FloatArray:
        """Return a few columns of held values that a good design has to survive.

        The middle comes first. With one or two held ranges all their corners follow,
        with more of them two random corners and the opposite ones, so every held range
        takes both its limits.
        """
        lower, upper = self._held.T
        center = np.mean(self._held, axis=1)
        wide = np.flatnonzero(lower < upper)
        if wide.size == 0:
            return center[:, None]
        if wide.size <= 2:
            at_upper = np.indices((2,) * wide.size).reshape(wide.size, -1) > 0
        else:
            corners = rng.random((wide.size, 2)) < 0.5
            at_upper = np.hstack((corners, ~corners))
        columns = np.repeat(center[:, None], at_upper.shape[1], axis=1)
        columns[wide] = np.where(at_upper, upper[wide, None], lower[wide, None])
        return np.column_stack((center, columns))

    # ---- Boxes -----------------------------------------------------------------

    def bounds(self, box: FloatArray) -> FloatArray:
        """Return the range of every model input for a normalized box."""
        unit = np.empty((self.lower.size, 2))
        unit[self.free] = box
        unit[~self.free] = self._held
        bounds = self._start[:, None] + unit * self._size[:, None]
        for row in np.flatnonzero(self.steps):
            # The borders of the outer cells lie half a step beyond their values.
            inner = bounds[row] + 0.5 * self.steps[row] * np.array([1.0, -1.0])
            bounds[row] = nearest_step(
                inner, self.lower[row], self.upper[row], self.steps[row]
            )
        return np.clip(bounds, self.lower[:, None], self.upper[:, None])

    def box(self, bounds: FloatArray) -> FloatArray:
        """Return the normalized box of the free variables, the inverse of bounds."""
        return self._to_unit(np.asarray(bounds, dtype=float))[self.free]

    def on_steps(self, box: FloatArray) -> FloatArray:
        """Move the sides of stepped variables to the nearest borders of cells."""
        unit = np.zeros((self.lower.size, 2))
        unit[self.free] = box
        return self._on_steps(unit, self.free)

    def _on_steps(self, unit: FloatArray, chosen: BoolArray) -> FloatArray:
        moved = unit.copy()
        for row in np.flatnonzero(chosen & (self.steps > 0.0) & (self._size > 0.0)):
            cells = round(self._size[row] / self.steps[row])
            first, last = np.round(unit[row] * cells)
            if last <= first:  # keep the allowed value that the box covers most of
                first = min(np.floor(np.mean(unit[row]) * cells), cells - 1.0)
                last = first + 1.0
            moved[row] = first / cells, last / cells
        return moved[chosen]

    def _to_unit(self, bounds: FloatArray) -> FloatArray:
        half_step = 0.5 * self.steps[:, None] * np.array([[-1.0, 1.0]])
        size = np.where(self._size > 0.0, self._size, 1.0)
        unit = (bounds + half_step - self._start[:, None]) / size[:, None]
        unit[self._size == 0.0] = 0.0
        return unit


def latin_hypercube(
    box: FloatArray, count: int, rng: np.random.Generator
) -> FloatArray:
    """Return ``count`` designs as columns, spread uniformly in a box."""
    dimension = box.shape[0]
    if dimension == 0 or count == 0:
        return np.zeros((dimension, count))
    unit = qmc.LatinHypercube(d=dimension, seed=rng).random(n=count).T
    return box[:, :1] + (box[:, 1:] - box[:, :1]) * unit


__all__ = ["DesignSpace", "latin_hypercube"]
