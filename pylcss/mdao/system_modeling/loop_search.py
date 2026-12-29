# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the searches for the solution of a loop share: limits, reasons and one iteration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pylcss.mdao.array_run import array_run, failure_text

GOAL = 1e-12  # relative; optimizers take differences between almost equal designs
ACCEPTED = 1e-4  # relative; for studies whose mesh or solver adds noise
PATIENCE = 3  # iterations without progress before such a result is accepted
RUNAWAY = 1e12  # times the first values
LEAST_CHANGE = 1e-7  # relative; smaller ones say nothing about the slope
LARGEST_GAIN = 1 - 1e-6  # of a loop that settles; beyond, rounding decides the result
LONGEST_STEP = 1e3  # times the change of the last iteration

UNDETERMINED = "has no unique solution."
GROWS = "has no solution for this design: its values grow with every iteration."

OnePass = Callable[..., tuple[Sequence[Any], Any]]


class LoopError(RuntimeError):
    """Raised when a loop has no solution for a design, or none was found."""


class Search:
    """The guesses of all designs, one row per design and one column per value."""

    MAX_PASSES = 50

    def __init__(self, one_pass: OnePass, starts: Sequence[float], designs: int | None) -> None:
        self._one_pass = one_pass
        self._is_batch = designs is not None
        rows, count = designs or 1, len(starts)
        self.result: Any = None
        self.error: Exception | None = None  # of the last single iteration that failed
        self._failures: dict[int, str] = {}  # of the last iteration
        self.unsolved: dict[int, str] = {}

        self._starts = np.asarray(starts, dtype=float)
        self._guess = np.tile(self._starts, (rows, 1))
        self._active = np.ones(rows, dtype=bool)
        self._size = np.ones((rows, count))  # of the first new values
        # The last iteration that gave numbers: guess and new values.
        self._last = np.full((rows, count), np.nan)
        self._last_new = np.full((rows, count), np.nan)
        self._growing = np.zeros(rows, dtype=int)  # iterations in a row that made the loop grow
        # The closest agreement so far.
        self._closest = self._guess.copy()
        self._closest_gap = np.full(rows, np.inf)
        self._waited = np.zeros(rows, dtype=int)

    def run(self) -> None:
        for number in range(self.MAX_PASSES):
            passed = self._guess.copy()
            new = self._calculate(passed)
            self._judge(new, first=number == 0)
            if not self._active.any():
                break
        self._accept(self._active & (self._closest_gap <= ACCEPTED))
        for design in np.flatnonzero(self._active):
            self._give_up(design, no_end(self._closest_gap[design], self.MAX_PASSES))
        solved = np.ones(len(passed), dtype=bool)
        solved[list(self.unsolved)] = False
        if not np.array_equal(self._guess[solved], passed[solved]):
            self._calculate(np.where(solved[:, None], self._guess, passed))

    def _judge(self, new: np.ndarray, *, first: bool) -> None:
        """Learn from the new values, and choose the next guesses or end the search."""
        raise NotImplementedError

    def _calculate(self, guess: np.ndarray) -> np.ndarray:
        """Run the blocks once; NaN marks the designs that they cannot calculate."""
        table = np.full_like(guess, np.nan)
        designs = len(guess) if self._is_batch else None
        with np.errstate(all="ignore"):
            if self._is_batch:
                with array_run(designs) as run:
                    new, self.result = self._one_pass(*guess.T.copy())
                self._failures = run.failures
            else:
                try:
                    new, self.result = self._one_pass(*guess[0])  # numpy numbers: 1 / 0 is inf
                except (ArithmeticError, ValueError, LoopError) as exc:
                    self.error, self._failures = exc, {0: failure_text(exc)}
                    return table
        for column, value in enumerate(new):
            table[:, column] = numbers(value, designs)
        table[list(self._failures)] = np.nan
        return table

    def _scale(self, rows: np.ndarray, new: np.ndarray) -> np.ndarray:
        """What differences of the values are compared with."""
        return np.abs(new) + 1e-3 * self._size[rows]

    def _agree(
        self, rows: np.ndarray, guess: np.ndarray, new: np.ndarray, step: np.ndarray, settles: np.ndarray
    ) -> np.ndarray:
        """Note how well guess and new values agree; returns the designs that are solved."""
        off = np.maximum(np.abs(new - guess), np.abs(step))
        size = self._scale(rows, new)
        gap = np.divide(off, size, out=np.where(off > 0, np.inf, 0.0), where=size > 0).max(axis=1)
        progress = settles & (gap < 0.5 * self._closest_gap[rows])
        self._waited[rows] = np.where(progress, 0, self._waited[rows] + 1)
        better = settles & (gap < self._closest_gap[rows])
        self._closest[rows[better]], self._closest_gap[rows[better]] = guess[better], gap[better]
        closest = self._closest_gap[rows]
        solved = (closest <= GOAL) | ((closest <= ACCEPTED) & (self._waited[rows] >= PATIENCE))
        self._accept(rows[solved])
        return solved

    def _runs_away(self, rows: np.ndarray, target: np.ndarray) -> np.ndarray:
        limit = RUNAWAY * np.maximum(self._size[rows], np.abs(self._starts))
        return ~(np.abs(target) < limit).all(axis=1)

    def _accept(self, designs: np.ndarray) -> None:
        self._guess[designs] = self._closest[designs]
        self._active[designs] = False

    def _give_up(self, design: int, reason: str) -> None:
        self._active[design] = False
        self.unsolved[int(design)] = reason


def no_start(starts: Sequence[float], failure: str | None) -> str:
    values = ", ".join(f"{value:g}" for value in starts)
    return f"cannot be calculated with the start value {values}" + (f": {failure}" if failure else ".")


def no_end(gap: float, passes: int) -> str:
    still = f"; its values still change by {100 * gap:.2g}% per iteration" if gap < 10 else ""
    return f"did not converge in {passes} iterations{still}."


def numbers(value: Any, designs: int | None) -> Any:
    """A value of the loop as real numbers, one per design."""
    array = np.asarray(value)
    if designs is None and array.size == 1:
        array = array.reshape(())
    if array.dtype.kind not in "biufc" or array.shape not in ((), (designs,)):
        raise TypeError(
            f"The value that closes a loop has to be a single number, not {type(value).__name__}. "
            "Pass one of its numbers through an intermediate variable."
        )
    if array.dtype.kind == "c":
        return np.where(array.imag == 0, array.real, np.nan)
    return array
