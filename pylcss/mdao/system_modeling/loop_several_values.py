# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solve a loop that has to be cut at several values, with a quasi-Newton method.

The search first varies one value at a time and so measures how each new value
follows each guess. Newton steps with these slopes come next, and Broyden's update
keeps the slopes in line with what each step shows (C. T. Kelley, Solving Nonlinear
Equations with Newton's Method, SIAM 2003). Where a step brings no progress, the
slopes are measured again at the best guess, and then the step is halved.

A loop goes to a solution by itself if every eigenvalue of the slopes has a real part
below 1. Only such a solution is accepted.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .loop_search import (
    ACCEPTED,
    GROWS,
    LARGEST_GAIN,
    LEAST_CHANGE,
    LONGEST_STEP,
    UNDETERMINED,
    OnePass,
    Search,
    no_start,
)

_SMALLEST_TRIAL, _LARGEST_TRIAL = 1e-3, 0.1  # relative change of a value to measure slopes
_SMALLEST_SHARE = 1 / 16  # of a Newton step


class SeveralValues(Search):
    """The search for one design or many side by side."""

    def __init__(self, one_pass: OnePass, starts: Sequence[float], designs: int | None) -> None:
        super().__init__(one_pass, starts, designs)
        rows, count = self._guess.shape
        self.MAX_PASSES = 10 + 25 * count
        self._slope = np.zeros((rows, count, count))
        self._varied = np.full(rows, -1)  # the value that is varied now; -1 if none
        self._measured = np.zeros(rows, dtype=bool)  # the slopes at the last guess, not updated ones
        self._started = np.zeros(rows, dtype=bool)  # whether slopes were ever measured
        self._share = np.ones(rows)  # of the next Newton step

    def _judge(self, new: np.ndarray, *, first: bool) -> None:
        guess, active = self._guess, self._active
        calculated = np.isfinite(new).all(axis=1)
        for design in np.flatnonzero(active & ~calculated):
            if first:
                self._give_up(design, no_start(self._starts, self._failures.get(int(design))))
            elif self._varied[design] >= 0:  # try the other side, half as far
                guess[design] = self._last[design] - (guess[design] - self._last[design]) / 2
            else:
                guess[design] = (guess[design] + self._last[design]) / 2
        rows = np.flatnonzero(active & calculated)
        if first:  # the magnitudes are known only after one iteration
            self._size[rows] = np.abs(new[rows])
            self._last[rows], self._last_new[rows] = guess[rows], new[rows]
            guess[rows] = new[rows]
            return
        varied = self._varied[rows] >= 0
        self._note_slopes(rows[varied], new[rows[varied]])
        self._follow_step(rows[~varied], new[rows[~varied]])

    # -- slopes ------------------------------------------------------------------
    def _measure(self, rows: np.ndarray) -> None:
        """Vary the first value beside the last guess; the others follow one by one."""
        self._varied[rows] = 0
        self._vary(rows)

    def _vary(self, rows: np.ndarray) -> None:
        column = self._varied[rows]
        base, new = self._last[rows, column], self._last_new[rows, column]
        size = np.maximum(np.maximum(np.abs(base), np.abs(new)), 1e-3 * self._size[rows, column])
        size[size == 0] = 1.0
        change = new - base
        trial = np.clip(np.abs(change), _SMALLEST_TRIAL * size, _LARGEST_TRIAL * size)
        self._guess[rows] = self._last[rows]
        self._guess[rows, column] += np.where(change < 0, -trial, trial)

    def _note_slopes(self, rows: np.ndarray, new: np.ndarray) -> None:
        if not rows.size:
            return
        column = self._varied[rows]
        trial = self._guess[rows, column] - self._last[rows, column]
        self._slope[rows, :, column] = (new - self._last_new[rows]) / trial[:, None]
        self._varied[rows] += 1
        done = self._varied[rows] == self._guess.shape[1]
        self._vary(rows[~done])
        done = rows[done]
        self._varied[done], self._measured[done] = -1, True
        self._move(done)

    def _update_slopes(self, rows: np.ndarray, new: np.ndarray) -> None:
        """Broyden's update: the smallest change that explains the last step."""
        size = np.maximum(np.maximum(np.abs(self._guess[rows]), np.abs(new)), 1e-300)
        step = self._guess[rows] - self._last[rows]
        told = (np.abs(step) / size).max(axis=1) > LEAST_CHANGE
        rows, new, size, step = rows[told], new[told], size[told], step[told]
        missed = new - self._last_new[rows] - np.einsum("dij,dj->di", self._slope[rows], step)
        weight = step / size
        weight /= (weight**2).sum(axis=1, keepdims=True) * size
        self._slope[rows] += missed[:, :, None] * weight[:, None, :]

    # -- steps -------------------------------------------------------------------
    def _follow_step(self, rows: np.ndarray, new: np.ndarray) -> None:
        """Go on from a step that brought progress, and correct one that did not."""
        if not rows.size:
            return
        unknown = ~self._started[rows]
        size = np.maximum(np.maximum(np.abs(new), np.abs(self._last_new[rows])), 1e-300)
        off = (np.abs(new - self._guess[rows]) / size).max(axis=1)
        off_before = (np.abs(self._last_new[rows] - self._last[rows]) / size).max(axis=1)
        worse = ~unknown & (self._growing[rows] == 0) & (off >= off_before)
        retry = worse & (self._closest_gap[rows] > ACCEPTED) & (self._share[rows] > _SMALLEST_SHARE)
        again, shorter = rows[retry & ~self._measured[rows]], rows[retry & self._measured[rows]]

        on = ~retry
        ahead = rows[on]
        self._update_slopes(ahead[~unknown[on]], new[on & ~unknown])
        self._last[ahead], self._last_new[ahead] = self._guess[ahead], new[on]
        self._started[ahead] = True
        self._share[ahead] = 1.0
        self._measured[ahead] = False
        self._measure(rows[unknown])
        self._move(ahead[~unknown[on]])
        self._measure(again)
        self._share[shorter] /= 2
        self._move(shorter)

    def _move(self, rows: np.ndarray) -> None:
        """Accept the designs that agree at the last guess and choose the next one of the others."""
        if not rows.size:
            return
        guess, new, slope = self._last[rows], self._last_new[rows], self._slope[rows]
        change = new - guess
        settles = np.linalg.eigvals(slope).real.max(axis=1) < LARGEST_GAIN
        step = change.copy()
        if settles.any():
            left = np.eye(slope.shape[1]) - slope[settles]
            step[settles] = np.linalg.solve(left, change[settles][:, :, None])[:, :, 0]
            longest = LONGEST_STEP * np.abs(change[settles]).max(axis=1, keepdims=True)
            step[settles] = np.clip(step[settles], -longest, longest)
        solved = self._agree(rows, guess, new, step, settles)

        doubtful = ~solved & ~settles & ~self._measured[rows]
        grows = ~settles & ~doubtful
        self._growing[rows] = np.where(grows, self._growing[rows] + 1, 0)
        step[grows] *= 4.0 ** self._growing[rows[grows], None]
        step[settles] *= self._share[rows[settles], None]
        still = (change == 0).all(axis=1)
        target = guess + step
        away = self._runs_away(rows, target)
        for place in np.flatnonzero(~solved & ~doubtful):
            if grows[place] and (still[place] or away[place]):
                self._give_up(rows[place], UNDETERMINED if still[place] else GROWS)
            else:
                self._guess[rows[place]] = target[place]
        self._measure(rows[doubtful])
