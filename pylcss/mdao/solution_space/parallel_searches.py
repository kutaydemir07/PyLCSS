# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Many searches for good designs side by side.

Each search follows the Levenberg-Marquardt method for inequalities (J. W. Daniel, "Newton's
Method for Nonlinear Inequalities", Numer. Math. 21, 1973): it linearizes all limits at its
design and takes the damped step after which the least is missing. The designs of all
searches go through the model in one batch, which costs a vectorized model hardly more than
a single design.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import numpy as np

from .contracts import BoolArray, FloatArray, ShouldStop
from .design_search import MET_LIMIT
from .feasibility import Feasibility

# Takes designs as rows; returns one value and one gradient per design.
Penalty = Callable[[FloatArray], tuple[FloatArray, FloatArray]]

_ITERATIONS = 40
_DIFFERENCE_STEP = 1e-6
_FIRST_DAMPING = 1e-2
_DAMPING_FACTORS = np.array([0.1, 1.0, 10.0, 100.0])  # tried in one batch
_DAMPING_AFTER_FAILURE = 1e3
_SMALLEST_DAMPING, _LARGEST_DAMPING = 1e-8, 1e4
_LEAST_GAIN = 1e-4  # of the value that a search minimizes
_ACTIVE_SET_ROUNDS = 4


def lead_to_good_designs(
    feasibility: Feasibility,
    starts: FloatArray,
    should_stop: ShouldStop,
    penalty: Optional[Penalty] = None,
) -> tuple[FloatArray, BoolArray]:
    """Search from every column of ``starts``; return the designs and which are good.

    A search minimizes the summed violation of the limits plus the penalty. It ends at the
    first design that meets all limits, or where it makes no more progress.
    """
    searches = _Searches(feasibility, starts, penalty or _no_penalty)
    for _iteration in range(_ITERATIONS):
        if should_stop() or not searches.are_running.any():
            break
        searches.advance()
    return searches.designs.T, searches.are_good


def _no_penalty(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
    return np.zeros(len(designs)), np.zeros_like(designs)


class _Searches:
    """The state of all searches, with one row per search.

    Variables with a step stay on the middle of the cells that stand for allowed values.
    """

    def __init__(self, feasibility: Feasibility, starts: FloatArray, penalty: Penalty) -> None:
        self._feasibility = feasibility
        self._penalty = penalty
        cells = feasibility.cell_widths
        self._stepped = cells > 0.0
        self._cells = cells[self._stepped]
        self._lower = 0.5 * cells
        self._upper = 1.0 - self._lower
        self._difference = np.where(self._stepped, cells, _DIFFERENCE_STEP)

        self.designs = np.clip(starts.T, self._lower, self._upper)
        numbers = np.round(self.designs[:, self._stepped] / self._cells - 0.5)
        self.designs[:, self._stepped] = (numbers + 0.5) * self._cells
        self._margins = feasibility.margins(self.designs.T).T
        self._penalties, self._slopes = penalty(self.designs)
        self._values = self._values_of(self._margins, self._penalties)
        self._damping = np.full(len(self.designs), _FIRST_DAMPING)
        self.are_running = ~self.are_good

    @property
    def are_good(self) -> BoolArray:
        return np.min(self._margins, axis=1, initial=np.inf) >= -MET_LIMIT

    def _values_of(self, margins: FloatArray, penalties: FloatArray) -> FloatArray:
        violations = np.sum(np.maximum(0.0, -margins), axis=1)
        return violations / self._feasibility.scenario_count + penalties

    def advance(self) -> None:
        """Take one step in every running search, with the damping that helps most."""
        rows = np.flatnonzero(self.are_running)
        jacobians = self._jacobians(rows)
        trials = np.concatenate([self._step(rows, jacobians, factor) for factor in _DAMPING_FACTORS])
        margins = self._feasibility.margins(trials.T).T
        penalties, slopes = self._penalty(trials)
        values = self._values_of(margins, penalties).reshape(len(_DAMPING_FACTORS), -1)

        best = np.argmin(values, axis=0)
        gains = self._values[rows] - values[best, np.arange(rows.size)]
        better = gains > 0.0
        self._damping[rows] *= np.where(better, _DAMPING_FACTORS[best], _DAMPING_AFTER_FAILURE)
        self.are_running[rows] = np.where(
            better, gains >= _LEAST_GAIN * self._values[rows], self._damping[rows] <= _LARGEST_DAMPING
        )
        self._damping = np.maximum(self._damping, _SMALLEST_DAMPING)
        moved, chosen = rows[better], (best * rows.size + np.arange(rows.size))[better]
        self.designs[moved], self._margins[moved] = trials[chosen], margins[chosen]
        self._penalties[moved], self._slopes[moved] = penalties[chosen], slopes[chosen]
        self._values[moved] = values.ravel()[chosen]
        self.are_running &= ~self.are_good

    def _jacobians(self, rows: np.ndarray) -> FloatArray:
        """Return the derivatives of the margins as ``(search, margin, variable)``."""
        designs, margins = self.designs[rows], self._margins[rows]
        count = designs.shape[1]
        fits = designs + self._difference <= self._upper + MET_LIMIT * self._difference
        differences = np.where(fits, self._difference, -self._difference)
        shifted = np.repeat(designs[:, None, :], count, axis=1)
        shifted[:, np.arange(count), np.arange(count)] += differences
        values = self._feasibility.margins(shifted.reshape(-1, count).T)
        # Beside a design that the model cannot evaluate, the slope is not known.
        known = ~self._feasibility.have_failed(values)
        slopes = values.reshape(-1, rows.size, count).transpose(1, 0, 2) - margins[:, :, None]
        return slopes * known.reshape(rows.size, 1, count) / differences[:, None, :]

    def _step(self, rows: np.ndarray, jacobians: FloatArray, factor: float) -> FloatArray:
        """Return the designs after a step with ``factor`` times the damping of each search."""
        designs = self.designs[rows]
        room = self._lower - designs, self._upper - designs
        problem = self._margins[rows], jacobians, self._slopes[rows], self._damping[rows] * factor
        change, fixed = np.zeros_like(designs), np.zeros(designs.shape, bool)
        change = _damped_step(*problem, *room, change, fixed)
        if self._stepped.any():
            # The variables without a step make up for the rounding of the others.
            change[:, self._stepped] = np.round(change[:, self._stepped] / self._cells) * self._cells
            fixed[:, self._stepped] = True
            change = _damped_step(*problem, *room, change, fixed)
        return np.clip(designs + change, self._lower, self._upper)


def _damped_step(
    margins: FloatArray,
    jacobians: FloatArray,
    slopes: FloatArray,
    damping: FloatArray,
    lowest: FloatArray,
    highest: FloatArray,
    change: FloatArray,
    fixed: BoolArray,
) -> FloatArray:
    """Minimize ``|max(0, -(m + J d))|^2 / 2 + s d + damping |d|^2 / 2`` for each search.

    ``d`` is the returned change. It stays from ``lowest`` to ``highest`` and keeps the
    ``fixed`` entries of ``change``. Each round solves the linear system of the limits that
    the last change misses, and fixes the variables that would leave their range.
    """
    identity = np.eye(change.shape[1])
    for _round in range(_ACTIVE_SET_ROUNDS):
        missed = (margins + (jacobians @ change[:, :, None])[:, :, 0]) < 0.0
        active = jacobians * missed[:, :, None]
        matrix = active.transpose(0, 2, 1) @ active
        # Rounding errors of large entries must not make the matrix singular.
        damping = np.maximum(damping, 1e-12 * np.trace(matrix, axis1=1, axis2=2))
        given = np.where(fixed, change, 0.0)
        right = -(active.transpose(0, 2, 1) @ margins[:, :, None])[:, :, 0] - slopes
        right -= (matrix @ given[:, :, None])[:, :, 0]
        matrix *= ~fixed[:, :, None] & ~fixed[:, None, :]
        matrix += np.where(fixed, 1.0, damping[:, None])[:, :, None] * identity
        solution = np.linalg.solve(matrix, (right * ~fixed)[:, :, None])[:, :, 0]
        change = np.where(fixed, given, solution)
        fixed = fixed | (change < lowest) | (change > highest)
        change = np.clip(change, lowest, highest)
    return change


__all__ = ["Penalty", "lead_to_good_designs"]
