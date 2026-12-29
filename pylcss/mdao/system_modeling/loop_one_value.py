# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solve a loop that is cut at one value, with the secant method.

As soon as one guess made the loop grow and another made it shrink, the search stays
between the two and halves the interval where the secant is slow.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from pylcss.mdao.array_run import failure_text

from .loop_search import (
    ACCEPTED,
    GOAL,
    GROWS,
    LARGEST_GAIN,
    LEAST_CHANGE,
    LONGEST_STEP,
    PATIENCE,
    RUNAWAY,
    UNDETERMINED,
    LoopError,
    OnePass,
    Search,
    no_end,
    no_start,
    numbers,
)


class OneDesign:
    """The search of :class:`ManyDesigns` for a single design.

    Code with an ``if`` cannot run on arrays. Plain numbers make such models about
    twenty times faster than arrays of length one.
    """

    def __init__(self, one_pass: OnePass, start: float) -> None:
        self._one_pass = one_pass
        self._start = float(start)
        self.result: Any = None
        self.error: Exception | None = None
        self.unsolved: dict[int, str] = {}

    def run(self) -> None:
        guess = self._start
        last = last_new = slope = None
        low, high = -math.inf, math.inf
        best, best_gap, waited, growing = guess, math.inf, 0, 0
        change_before = (math.inf, math.inf)
        first_size = 0.0
        for number in range(Search.MAX_PASSES):
            passed = guess
            new = self._calculate(guess)
            if not math.isfinite(new):
                if number == 0:
                    self.unsolved[0] = no_start((self._start,), self.error and failure_text(self.error))
                    return
                guess = (guess + last) / 2
                continue
            if number == 0:
                first_size = abs(new)
            elif abs(guess - last) > LEAST_CHANGE * max(abs(guess), abs(new)):
                slope = (new - last_new) / (guess - last)
            last, last_new = guess, new

            change = step = new - guess
            settles = slope is not None and slope < LARGEST_GAIN
            grows = slope is not None and not settles
            if settles:
                longest = LONGEST_STEP * abs(change)
                step = min(max(change / (1 - slope), -longest), longest)
                off = max(abs(change), abs(step))
                size = abs(new) + 1e-3 * first_size
                gap = off / size if size > 0 else (math.inf if off > 0 else 0.0)
                waited = 0 if gap < 0.5 * best_gap else waited + 1
                if gap < best_gap:
                    best, best_gap = guess, gap
            else:
                waited += 1
            if best_gap <= GOAL or (best_gap <= ACCEPTED and waited >= PATIENCE):
                break

            growing = growing + 1 if grows else 0
            step *= 4.0**growing
            if change == 0 and not settles:
                if grows:
                    self.unsolved[0] = UNDETERMINED
                    return
                step = 1e-3 * (guess or 1.0)
            low = guess if change > 0 else low
            high = guess if change < 0 else high
            if -math.inf < low < high < math.inf:
                slow = abs(change) > 0.5 * change_before[0]
                if slow or not low < guess + step < high:
                    far = 0 < 10 * low < high
                    step = (math.sqrt(low * high) if far else (low + high) / 2) - guess
            change_before = change_before[1], abs(change)
            if grows and not abs(guess + step) < RUNAWAY * max(first_size, abs(self._start)):
                self.unsolved[0] = GROWS
                return
            guess += step
        else:
            if best_gap > ACCEPTED:
                self.unsolved[0] = no_end(best_gap, Search.MAX_PASSES)
                return
        if best != passed:
            self._calculate(best)

    def _calculate(self, guess: float) -> float:
        try:
            with np.errstate(all="ignore"):
                (new,), self.result = self._one_pass(np.float64(guess))
        except (ArithmeticError, ValueError, LoopError) as exc:
            self.error = exc
            return math.nan
        return float(new) if isinstance(new, (float, int)) else float(numbers(new, None))


class ManyDesigns(Search):
    """The same search for many designs side by side."""

    def __init__(self, one_pass: OnePass, starts: Sequence[float], designs: int | None) -> None:
        super().__init__(one_pass, starts, designs)
        rows = len(self._guess)
        self._slope = np.full(rows, np.nan)
        self._low = np.full(rows, -np.inf)  # the loop grows here
        self._high = np.full(rows, np.inf)  # and shrinks here
        self._change_before = np.full((rows, 2), np.inf)

    def _judge(self, new: np.ndarray, *, first: bool) -> None:
        guess, active = self._guess, self._active
        calculated = np.isfinite(new[:, 0])
        for design in np.flatnonzero(active & ~calculated):
            if first:
                self._give_up(design, no_start(self._starts, self._failures.get(int(design))))
            else:  # outside of what the blocks accept, so go back halfway
                guess[design] = (guess[design] + self._last[design]) / 2
        rows = np.flatnonzero(active & calculated)
        if first:
            self._size[rows] = np.abs(new[rows])
        else:
            step = guess[rows, 0] - self._last[rows, 0]
            told = np.abs(step) > LEAST_CHANGE * np.maximum(np.abs(guess[rows, 0]), np.abs(new[rows, 0]))
            learned = rows[told]
            self._slope[learned] = (new[learned, 0] - self._last_new[learned, 0]) / step[told]
        self._last[rows], self._last_new[rows] = guess[rows], new[rows]
        if rows.size:
            self._move(rows, new[rows])

    def _move(self, rows: np.ndarray, new: np.ndarray) -> None:
        guess, slope = self._guess[rows], self._slope[rows]
        change = new[:, 0] - guess[:, 0]
        settles = slope < LARGEST_GAIN  # false as long as the slope is not known
        grows = slope >= LARGEST_GAIN

        step = change.copy()
        longest = LONGEST_STEP * np.abs(change[settles])
        step[settles] = np.clip(change[settles] / (1 - slope[settles]), -longest, longest)
        solved = self._agree(rows, guess, new, step[:, None], settles)

        self._growing[rows] = np.where(grows, self._growing[rows] + 1, 0)
        step[grows] *= 4.0 ** self._growing[rows[grows]]
        still = (change == 0) & ~settles
        step[still] = 1e-3 * np.where(guess[still, 0] == 0, 1.0, guess[still, 0])  # look beside it
        self._stay_between(rows, change, step)

        target = guess + step[:, None]
        away = self._runs_away(rows, target)
        for place in np.flatnonzero(~solved):
            if grows[place] and (still[place] or away[place]):
                self._give_up(rows[place], UNDETERMINED if still[place] else GROWS)
            else:
                self._guess[rows[place]] = target[place]

    def _stay_between(self, rows: np.ndarray, change: np.ndarray, step: np.ndarray) -> None:
        """Keep the value where the loop turns from growing to shrinking."""
        guess = self._guess[rows, 0]
        self._low[rows] = np.where(change > 0, guess, self._low[rows])
        self._high[rows] = np.where(change < 0, guess, self._high[rows])
        low, high = self._low[rows], self._high[rows]
        between = np.isfinite(low) & np.isfinite(high) & (low < high)
        target = guess + step
        slow = np.abs(change) > 0.5 * self._change_before[rows, 0]
        self._change_before[rows, 0] = self._change_before[rows, 1]
        self._change_before[rows, 1] = np.abs(change)
        halve = between & (slow | (target <= low) | (target >= high))
        low, high = low[halve], high[halve]
        middle = (low + high) / 2
        far = (low > 0) & (high > 10 * low)  # then the order of magnitude is unknown
        middle[far] = np.sqrt(low[far] * high[far])
        step[halve] = middle - guess[halve]
