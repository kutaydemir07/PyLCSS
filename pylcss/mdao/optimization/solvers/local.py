# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Gradient-based search with SLSQP (Kraft, 1988), as implemented in SciPy."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
from scipy.optimize import minimize

from ..evaluator import Designs, Evaluator, LimitReached
from ..models import FloatArray
from ..settings import Settings
from .outcome import LIMIT_REACHED, Outcome, all_failed

# SLSQP needs a finite number for a design that failed. It then shortens the step.
_FAILURE: Final = 1e15
_ITERATIONS: Final = 1000
_MAX_RESTARTS: Final = 20
_LARGEST_SLOPE: Final = 100.0

# All steps are fractions of the range of a variable.
_EXACT_STEP: Final = float(np.sqrt(np.finfo(float).eps))
_LARGEST_AUTOMATIC_STEP: Final = 1e-1
_NOISE_CHECK_SPACING: Final = 1e-6
_NOISE_CHECK_POINTS: Final = 5
_RELEVANT_NOISE: Final = 1e-12

_NEARBY_DISTANCE: Final = 0.1
_NEARBY_STARTS: Final = 5
_FAR_STARTS: Final = 16

_NOISE_ADVICE: Final = (
    "This often happens if the model is noisy, for example because of meshing or an "
    "iterative solver. Increase the finite difference step under More settings, or use L-SHADE."
)
_NOTHING_FEASIBLE: Final = (
    "No design near the starting point meets all constraints. The one shown violates them "
    "least. Relax a limit, or try another starting point or Multi-start."
)


class LocalSearch:
    """Local searches from one or several starts. ``best`` belongs to the latest one.

    Variables with a step keep the value of the start.
    """

    def __init__(self, evaluator: Evaluator, settings: Settings) -> None:
        self.best: Designs | None = None
        self._evaluator = evaluator
        self._settings = settings
        self._tried = 0  # designs, until the model could run one
        self._noise: float | None = None  # not known before the first search

    def run(self, start: FloatArray) -> Outcome:
        """Search from ``start``, or from the closest design that the model can run."""
        self.best, self._tried = None, 0
        try:
            found = self._valid_start(start)
            if found is None:
                return all_failed(self._evaluator.error)
            self._evaluator.report(self.best)
            if not self._evaluator.space.continuous.any():
                return Outcome(self.best, "", True, True)
            if self._noise is None:
                self._noise = 0.0 if self._settings.eps else self._estimated_noise(found)
            converged, message = self._search(found)
            if not self._feasible(self.best):
                self._reduce_violation()
                converged, message = False, _NOTHING_FEASIBLE
                if self._feasible(self.best):
                    converged, message = self._search(self.best.x[0])
        except LimitReached:
            if self.best is None or not self.best.valid[0]:
                return all_failed(self._evaluator.error)
            converged, message = False, LIMIT_REACHED
        messages = [message]
        if self._tried > 1:
            messages.append(
                "The model failed at the starting point, so the search started at another design."
            )
        if self._noise:
            messages.append(
                f"The model is noisy, so the gradients use steps of {100.0 * self._step():.1g}% of each range."
            )
        return Outcome(self.best, " ".join(filter(None, messages)), converged, converged)

    def _evaluate(self, x: FloatArray) -> Designs:
        """Run one design and keep it if it is the best one."""
        design = self._evaluator.evaluate(x)
        candidates = design if self.best is None else Designs.join([self.best, design])
        self.best = candidates[[self._evaluator.best_row(candidates)]]
        return design

    # -- start ---------------------------------------------------------------------
    def _valid_start(self, start: FloatArray) -> FloatArray | None:
        """The closest start that the model can run."""
        space = self._evaluator.space
        nearby = start + _NEARBY_DISTANCE * (space.sample(_NEARBY_STARTS, seed=0) - start)
        far = space.sample(_FAR_STARTS, seed=1)
        far = far[np.argsort(np.linalg.norm(far - start, axis=1))]
        for x in (start, *nearby, *far):
            self._tried += 1
            if self._evaluate(x).valid[0]:
                return x
        return None

    # -- noise ---------------------------------------------------------------------
    def _step(self) -> float:
        """Step of the gradients: forward differences are most accurate near this one."""
        noisy = np.clip(2.0 * np.sqrt(self._noise), _EXACT_STEP, _LARGEST_AUTOMATIC_STEP)
        return self._settings.eps or float(noisy)

    def _estimated_noise(self, start: FloatArray) -> float:
        """Relative noise of the outputs, or 0 if it does not matter.

        Noise shows at most designs. A steep spot looks like noise at one design only, and
        rounding can hide the noise at one of them, so a third design decides in doubt.
        """
        noisy: list[float] = []
        for x in (start, *self._evaluator.space.sample(2, seed=0)):
            noise = self._noise_at(x)
            if noise > _RELEVANT_NOISE:
                noisy.append(noise)
            if not noisy or len(noisy) == 2:
                break
        return min(noisy) if len(noisy) == 2 else 0.0

    def _noise_at(self, x: FloatArray) -> float:
        """Noise from third differences over a tiny spacing (Moré and Wild, 2011).

        They vanish for smooth outputs, so that only the noise is left.
        """
        away = np.where(x < 0.5, 1.0, -1.0)  # from the closer bound
        spacing = away * _NOISE_CHECK_SPACING * self._evaluator.space.continuous
        line = self._evaluator.evaluate(x + np.arange(_NOISE_CHECK_POINTS)[:, None] * spacing)
        if not line.valid.all():
            return 0.0
        rows = np.column_stack([line.objective, *self._evaluator.limit_residuals(line.outputs)])
        third = np.abs(np.diff(rows, n=3, axis=0))
        size = np.maximum(1.0, np.abs(rows[0]))
        return float((third / size).max() / np.sqrt(20.0))

    # -- search --------------------------------------------------------------------
    def _search(self, start: FloatArray) -> tuple[bool, str]:
        """Restart SLSQP until a restart brings no gain.

        SLSQP compares objective changes with an absolute tolerance, so a search that began
        at a large objective stops long before a small optimum. Each restart measures the
        objective by its current size and forgets the curvature of the previous search.
        """
        evaluator, tolerance = self._evaluator, self._settings.tol
        accuracy, converged = tolerance, False
        slopes = _Slopes(evaluator, self._step())
        assert self.best is not None
        previous, x = self.best, start
        for restart in range(_MAX_RESTARTS + 1):
            try:
                result = self._slsqp(x, slopes, evaluator.objective_size(previous), accuracy)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                return False, f"SLSQP failed with {type(exc).__name__}: {exc}."
            self._evaluate(result.x)
            if not self._feasible(self.best):
                return False, ""
            gained = self.gained(previous, self.best)
            converged = bool(result.success) or (converged and not gained)
            if restart and not gained:
                if self._feasible(self.best) or accuracy <= evaluator.tolerance:
                    break
                # SLSQP uses its accuracy for the constraints as well.
                accuracy = evaluator.tolerance
            previous, x = self.best, self.best.x[0]
        else:
            return False, (
                f"The objective was still improving after {_MAX_RESTARTS} restarts. "
                "Run again from the last result to continue."
            )
        if converged:
            return True, ""
        reason = str(result.message).rstrip(".")
        return False, f"SLSQP stopped early: {reason}. {_NOISE_ADVICE}"

    def _slsqp(self, x: FloatArray, slopes: _Slopes, size: float, accuracy: float) -> Any:
        """Run SLSQP once with functions that are scaled for this start.

        A huge slope makes SLSQP stop without a step, so slopes are limited as in IPOPT
        (Wächter and Biegler, 2006).
        """
        evaluator = self._evaluator
        slope, *jacobians = slopes.at(x)
        size = max(size, float(np.abs(slope).max()) / _LARGEST_SLOPE)
        sizes = [
            np.maximum(1.0, np.abs(jacobian).max(axis=1) / _LARGEST_SLOPE)
            for jacobian in jacobians
        ]

        def objective(point: FloatArray) -> float:
            design = self._evaluate(point)
            evaluator.report(design)
            return float(design.objective[0]) / size if design.valid[0] else _FAILURE

        def residuals(point: FloatArray, kind: int) -> FloatArray:
            values = evaluator.limit_residuals(evaluator.outputs(point))[kind][0]
            return np.nan_to_num(values / sizes[kind], nan=-_FAILURE)

        constraints = [
            {
                "type": name,
                "fun": residuals,
                "jac": lambda point, kind: slopes.at(point)[1 + kind] / sizes[kind][:, None],
                "args": (kind,),
            }
            for kind, name in enumerate(("ineq", "eq"))
            if len(sizes[kind])
        ]
        return minimize(
            objective,
            x,
            jac=lambda point: slopes.at(point)[0] / size,
            bounds=self._bounds(x),
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": _ITERATIONS, "ftol": accuracy},
        )

    def _reduce_violation(self) -> None:
        """Minimize the largest violation, starting at the best design.

        SLSQP can end far from the closest feasible design if its linear constraints
        contradict each other. With the violation as another variable they never do.
        """
        evaluator, slopes = self._evaluator, _Slopes(self._evaluator, self._step())
        assert self.best is not None
        *_, dimension = self.best.x.shape
        only_violation = np.append(np.zeros(dimension), 1.0)

        def rooms(point: FloatArray) -> FloatArray:
            design = self._evaluate(point[:-1])
            evaluator.report(design)
            inside, exact = evaluator.limit_residuals(design.outputs)
            values = np.concatenate([inside[0], exact[0], -exact[0]])
            return np.nan_to_num(values, nan=-_FAILURE) + point[-1]

        def room_slopes(point: FloatArray) -> FloatArray:
            _, inside, exact = slopes.at(point[:-1])
            rows = np.vstack([inside, exact, -exact])
            return np.column_stack([rows, np.ones(len(rows))])

        for _restart in range(_MAX_RESTARTS):
            before = self.best
            start = np.append(before.x[0], before.violation[0])
            size = max(1.0, float(np.abs(room_slopes(start)).max()) / _LARGEST_SLOPE)
            minimize(
                lambda point: point[-1],
                start,
                jac=lambda _point: only_violation,
                bounds=[*self._bounds(before.x[0]), (0.0, None)],
                constraints={
                    "type": "ineq",
                    "fun": lambda point, size: rooms(point) / size,
                    "jac": lambda point, size: room_slopes(point) / size,
                    "args": (size,),
                },
                method="SLSQP",
                options={"maxiter": _ITERATIONS, "ftol": evaluator.tolerance},
            )
            if self._feasible(self.best) or not self.gained(before, self.best):
                return

    def _bounds(self, x: FloatArray) -> list[tuple[float, float]]:
        moving = self._evaluator.space.continuous
        return [(0.0, 1.0) if free else (value, value) for value, free in zip(x, moving)]

    def _feasible(self, design: Designs) -> bool:
        return bool(design.violation[0] <= self._evaluator.tolerance)

    def gained(self, before: Designs, after: Designs) -> bool:
        """Whether the step from one best design to the next still matters."""
        if self._feasible(before) != self._feasible(after):
            return self._feasible(after)
        if not self._feasible(after):
            return before.violation[0] - after.violation[0] > self._evaluator.tolerance
        gain = before.objective[0] - after.objective[0]
        return bool(gain > self._settings.tol * self._evaluator.objective_size(after))


class _Slopes:
    """Derivatives by one-sided differences; all steps are run as one batch."""

    def __init__(self, evaluator: Evaluator, step: float) -> None:
        self._evaluator = evaluator
        self._step = step
        self._point: FloatArray | None = None
        self._slopes: tuple[FloatArray, FloatArray, FloatArray] | None = None

    def at(self, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Gradient of the objective, then the Jacobians of both kinds of residuals."""
        if self._point is None or not np.array_equal(self._point, x):
            self._slopes = self._differences(x)
            self._point = np.array(x)
        return self._slopes

    def _differences(self, x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        moving = np.flatnonzero(self._evaluator.space.continuous)
        directions = np.eye(len(x))[moving]
        steps = np.where(x[moving] + self._step <= 1.0, self._step, -self._step)[:, None]
        designs = self._evaluator.evaluate(x + steps * directions)
        failed = ~designs.valid
        if failed.any():
            steps[failed] *= -1.0
            designs = self._evaluator.evaluate(np.clip(x + steps * directions, 0.0, 1.0))
        here = self._evaluator.evaluate(x)
        base = [here.objective[:, None], *self._evaluator.limit_residuals(here.outputs)]
        moved = [designs.objective[:, None], *self._evaluator.limit_residuals(designs.outputs)]
        # The step as it was really made, after rounding. Where the model fails on both
        # sides, the variable counts as having no influence.
        made = ((designs.x - x) * directions).sum(axis=1, keepdims=True)
        slopes = [np.zeros((len(x), before.shape[1])) for before in base]
        for all_slopes, after, before in zip(slopes, moved, base):
            with np.errstate(invalid="ignore", divide="ignore"):
                found = (after - before) / made
            all_slopes[moving] = np.where(np.isfinite(found), found, 0.0)
        return slopes[0][:, 0], slopes[1].T, slopes[2].T


__all__ = ["LocalSearch"]
