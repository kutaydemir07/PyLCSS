# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check the optimum of a model with surrogates on the original functions.

An optimizer finds the spots where a surrogate is wrong in its favor. The optimum of a
model with surrogates is therefore run on the original functions. The surrogates learn
from it, and the search repeats until both agree. This is the surrogate-based optimization
with a trust region and an additive correction that is known from Dakota (Alexandrov et
al., 1998; Eldred et al., 2004):

- The model is shifted so that it is exact at the best design checked so far.
- The search is limited to a box around that design. The box is halved whenever the new
  optimum turns out no better.
- After an optimum that violates a limit of the original functions, the limit is tightened
  by the error seen there.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, TypeAlias

import numpy as np

from pylcss.mdao.array_run import failure_text
from pylcss.mdao.system_modeling.surrogate_block import (
    RealCall,
    real_functions,
    replaced_surrogates,
)

from .evaluator import Designs, ModelFunction
from .methods import NSGA2
from .models import Constraint, FloatArray, OptimizationResult, Problem, Variable

if TYPE_CHECKING:
    from .run import OptimizationRun

logger = logging.getLogger(__name__)

# Agreement of surrogates and original functions, relative to objective and limit sizes.
_AGREEMENT: Final = 1e-3
_FRONT_AGREEMENT: Final = 1e-2
_FRONT_CHECKS: Final = 5  # designs of a Pareto front that are checked at once
_VIOLATION_WEIGHT: Final = 10.0
_LARGEST_MARGIN: Final = 0.05  # relative to the size of a limit
# In 32 trials on 8 functions every optimum that missed the best one by far came
# from surrogates below this R².
_WEAK_R2: Final = 0.95

# How far to stay away from the lower and the upper limit of each output.
Margins: TypeAlias = Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class _CheckedDesign:
    x: FloatArray
    design: Designs  # with the outputs of the original functions
    outputs: dict[str, float]

    @property
    def violation(self) -> float:
        return float(self.design.violation[0])

    def merit(self, tolerance: float) -> float:
        beyond = max(self.violation - tolerance, 0.0)
        return float(self.design.objective[0]) + _VIOLATION_WEIGHT * beyond


class SurrogateCheck:
    """Search with the surrogates, and check what is found on the original functions."""

    def __init__(self, run: OptimizationRun) -> None:
        self._run = run
        self._limit = run.settings.real_runs
        self._runs = 0
        self._failures = 0
        self._error = ""
        self._r2 = 1.0  # of the weakest surrogate, before it learned from the checks

    def solve(self) -> OptimizationResult:
        return self._front() if self._run.settings.method == NSGA2 else self._optimum()

    def _search(
        self, model: ModelFunction, problem: Problem, start: FloatArray
    ) -> OptimizationResult:
        with replaced_surrogates(self._run.improved_surrogates):
            return self._run.search(model, problem, start)

    # -- original functions --------------------------------------------------------
    def _run_original(self, x: FloatArray) -> tuple[_CheckedDesign | None, list[RealCall]]:
        """Run the original functions for one design; ``None`` if they fail there."""
        self._runs += 1
        self._run.report_status(
            f"Checking with the original functions ({self._runs}, at most {self._limit})\u2026"
        )
        judge = self._run.judge
        with real_functions() as calls:
            try:
                raw = self._run.model(**self._inputs(x))
                outputs = {name: float(raw[name]) for name in judge.output_names}
            except Exception as exc:
                logger.warning("The original functions failed", exc_info=True)
                self._error = f" ({failure_text(exc)})"
                outputs = dict.fromkeys(judge.output_names, np.nan)
        scores = [getattr(call.surrogate, "r2", None) for call in calls]
        self._r2 = min([self._r2, *(score for score in scores if score is not None)])
        design = judge.judge(
            judge.space.to_unit(x)[None], np.array([list(outputs.values())])
        )
        if not design.valid[0]:
            self._failures += 1
            return None, calls
        return _CheckedDesign(np.array(x), design, outputs), calls

    def _inputs(self, x: FloatArray) -> dict[str, Any]:
        problem = self._run.problem
        names = (item.name for item in problem.variables)
        return {**dict(zip(names, map(float, x))), **problem.parameters}

    def _learn(self, calls: Sequence[RealCall]) -> bool:
        """Train the surrogates with the new samples; ``False`` if none changed."""
        learned = False
        improved_surrogates = self._run.improved_surrogates
        for key in dict.fromkeys(call.key for call in calls):
            new = [call for call in calls if call.key == key]
            surrogate = improved_surrogates.get(key, new[0].surrogate)
            X = np.array([call.inputs for call in new])
            y = np.array([call.outputs for call in new])
            usable = np.isfinite(X).all(axis=1) & np.isfinite(y).all(axis=1)
            if getattr(surrogate, "with_samples", None) is None or not usable.any():
                continue
            improved = surrogate.with_samples(X[usable], y[usable])
            if improved is not surrogate:
                improved_surrogates[key] = improved
                learned = True
        return learned

    def _largest_error(
        self, predicted: Mapping[str, float], original: Mapping[str, float]
    ) -> float:
        """Relative to the size of the limits and objectives."""
        judge = self._run.judge
        sizes = [(name, min(size)) for name, size in judge.limit_sizes().items()]
        sizes += judge.objective_scales().items()
        return max(abs(original[name] - predicted[name]) / size for name, size in sizes)

    # -- one optimum ---------------------------------------------------------------
    def _optimum(self) -> OptimizationResult:
        run = self._run
        checked: list[_CheckedDesign] = []
        best: _CheckedDesign | None = None
        size, margins, errors, confirmed = 1.0, {}, [], False
        while True:
            problem = self._narrowed(best, size, margins)
            result = self._search(
                self._corrected(best), problem, run.start if best is None else best.x
            )
            if run.stopped or not result.objectives:
                break
            tolerance = run.judge.tolerance
            design, calls = self._run_original(result.x)
            if design is None:
                self._learn(calls)  # from the functions that did work
                if best is None or self._runs == self._limit:
                    break
                size /= 2
                continue
            predicted = {**result.objectives, **result.constraints}
            errors.append(self._largest_error(predicted, design.outputs))
            feasible = design.violation <= tolerance
            widest = max((max(sides) for sides in margins.values()), default=0.0)
            confirmed = errors[-1] <= _AGREEMENT and feasible and widest <= _AGREEMENT
            if not confirmed:
                self._learn(calls)
            margins = {} if feasible else self._margins(predicted, design.outputs)
            checked.append(design)
            if best is None or design.merit(tolerance) < best.merit(tolerance):
                best = design
            elif errors[-1] > _AGREEMENT:
                size /= 2
            if confirmed or self._runs == self._limit:
                break
        if confirmed and errors[0] <= _AGREEMENT:
            run.improved_surrogates.clear()  # they were right, so nothing has to change
        if not checked:
            return self._unchecked(result)
        final = checked[run.judge.best_row(Designs.join([item.design for item in checked]))]
        return replace(
            self._with_original_values(result, final),
            success=confirmed,
            converged=confirmed,
            budget_completed=False,
            message=self._message(confirmed),
            real_check=self._record(errors, confirmed),
        )

    def _corrected(self, best: _CheckedDesign | None) -> ModelFunction:
        """Shift the model so that it is exact at the best checked design."""
        model = self._run.model
        if best is None:
            return model
        with replaced_surrogates(self._run.improved_surrogates):
            raw = model(**self._inputs(best.x))
        shifts = {name: value - float(raw[name]) for name, value in best.outputs.items()}

        def corrected(**values: Any) -> dict[str, Any]:
            outputs = model(**values)
            return {name: outputs[name] + shift for name, shift in shifts.items()}

        return corrected

    def _narrowed(
        self, best: _CheckedDesign | None, size: float, margins: Margins
    ) -> Problem:
        """Stay in a box around the best checked design."""
        problem = self._run.problem
        if best is None:
            return problem
        space = self._run.judge.space
        center = space.to_unit(best.x)
        low = space.to_physical(np.maximum(center - 0.5 * size, 0.0))
        high = space.to_physical(np.minimum(center + 0.5 * size, 1.0))
        if size == 1.0:
            low, high = space.lower, space.upper
        return replace(
            problem,
            variables=tuple(
                Variable(item.name, min(a, x), max(b, x), item.step)
                for item, a, b, x in zip(problem.variables, low, high, best.x)
            ),
            constraints=tuple(self._tightened(item, margins) for item in problem.constraints),
        )

    def _margins(
        self, predicted: Mapping[str, float], original: Mapping[str, float]
    ) -> Margins:
        """Tighten each limit by the error of the surrogates there."""
        margins = {}
        for name, sizes in self._run.judge.limit_sizes().items():
            change = (original[name] - predicted[name]) / min(sizes)
            low, high = np.clip([-change, change], 0.0, _LARGEST_MARGIN)
            margins[name] = (float(low), float(high))
        return margins

    def _tightened(self, item: Constraint, margins: Margins) -> Constraint:
        size = min(self._run.judge.limit_sizes()[item.name])
        if item.name not in margins or not np.isfinite(size):
            return item
        low, high = (margin * size for margin in margins[item.name])
        if low + high >= item.max_val - item.min_val:
            return item
        return Constraint(item.name, item.min_val + low, item.max_val - high)

    def _with_original_values(
        self, result: OptimizationResult, checked: _CheckedDesign
    ) -> OptimizationResult:
        judge = self._run.judge
        design = {**judge.describe(checked.design)[0], "x": checked.x}
        return replace(result.with_design(design), limit_sizes=judge.limit_sizes())

    # -- Pareto front --------------------------------------------------------------
    def _front(self) -> OptimizationResult:
        run = self._run
        errors, confirmed = [], False
        while True:
            result = self._search(run.model, run.problem, run.start)
            front = result.pareto_front or []
            count = min(_FRONT_CHECKS, self._limit - self._runs, len(front))
            if run.stopped or count <= 0:
                break
            chosen = next(
                index for index, item in enumerate(front) if np.array_equal(item["x"], result.x)
            )
            spread = np.linspace(0, len(front) - 1, count).round().astype(int)
            calls, worst = [], 0.0
            for index in dict.fromkeys([chosen, *spread][:count]):
                item = front[index]
                checked, new_calls = self._run_original(np.array(item["x"]))
                calls += new_calls
                if checked is None:
                    worst = np.inf
                    continue
                predicted = {**item["objectives"], **item["constraints"]}
                worst = max(worst, self._largest_error(predicted, checked.outputs))
                values = {**run.judge.describe(checked.design)[0], "cost": item["cost"]}
                item.update(values, x=item["x"])
                if index == chosen:
                    result = result.with_design(item)
            errors.append(worst)
            confirmed = worst <= _FRONT_AGREEMENT
            if confirmed or run.stopped or not self._learn(calls):
                break
        if errors:
            result.message = self._message(confirmed) or result.message
            result.real_check = self._record(errors, confirmed)
        return result

    # -- reporting -----------------------------------------------------------------
    def _unchecked(self, result: OptimizationResult) -> OptimizationResult:
        """The result of a search whose design the original functions never confirmed."""
        if not self._failures:
            return result
        return replace(
            result,
            success=False,
            converged=False,
            budget_completed=False,
            message=(
                "The original functions fail at the design that the surrogates found"
                f"{self._error}, so the values below are only predictions."
            ),
            real_check=self._record([], False),
        )

    def _record(self, errors: Sequence[float], confirmed: bool) -> dict[str, Any]:
        return {
            "runs": self._runs,
            "failed": self._failures,
            "confirmed": confirmed,
            "first_error": float(errors[0]) if errors else float("nan"),
            "last_error": float(errors[-1]) if errors else float("nan"),
        }

    def _message(self, confirmed: bool) -> str:
        if not confirmed:
            return (
                "Surrogates and original functions do not agree well enough yet. Allow more runs, "
                "or train the surrogates with more samples."
            )
        if self._r2 < _WEAK_R2:
            return (
                f"Elsewhere the surrogates are weak (R\u00b2 {self._r2:.2f}), so there may be a "
                "better design. Train them with more samples to find it."
            )
        return ""


__all__ = ["SurrogateCheck"]
