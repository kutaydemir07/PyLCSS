# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One optimization run."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from .evaluator import Designs, Evaluator, ModelFunction, SearchEnded
from .methods import NSGA2, check_method
from .models import FloatArray, OptimizationResult, Problem
from .settings import Settings
from .solvers import SOLVERS, Outcome, ParetoOutcome
from .surrogate_check import SurrogateCheck

# Gets the design at hand, and whether it is the final one.
ProgressReport: TypeAlias = Callable[[dict[str, Any], bool], None]
StatusReport: TypeAlias = Callable[[str], None]


class OptimizationRun:
    """Solve one problem from a physical start design.

    :meth:`stop` may be called from another thread. ``improved_surrogates`` holds the
    surrogates that learned from original functions, by their file.
    """

    def __init__(
        self,
        model: ModelFunction,
        problem: Problem,
        settings: Settings,
        start: ArrayLike,
        on_progress: ProgressReport = lambda _data, _final: None,
        on_status: StatusReport = lambda _text: None,
    ) -> None:
        check_method(settings.method, problem)
        self.model = model
        self.problem = problem
        self.settings = settings
        self.start = np.asarray(start, dtype=float)
        self.improved_surrogates: dict[str, Any] = {}
        self.judge: Evaluator | None = None  # of the first search; its scales stay
        self.report_status = on_status
        self._on_progress = on_progress
        self._stop = Event()
        self._evaluator: Evaluator | None = None  # of the current search
        self._evaluations = 0  # of the searches before it
        self._failures = 0

    @property
    def evaluations(self) -> int:
        """Evaluations so far; also for other threads."""
        current = self._evaluator
        return self._evaluations + (0 if current is None else current.evaluations)

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def solve(self) -> OptimizationResult:
        if self.settings.check_real_functions:
            result = SurrogateCheck(self).solve()
        else:
            result = self.search(self.model, self.problem, self.start)
        result.evaluations = self.evaluations
        result.failed_evaluations = self._failures
        judge = self.judge
        start = judge.known(judge.space.to_unit(self.start)[None])
        if len(start) and start.valid[0]:
            result.start = judge.describe(start)[0]
        if result.objectives:
            names = ("x", "cost", "objectives", "constraints", "max_violation", "violations")
            design = {name: getattr(result, name) for name in names}
            self._report(design, result.pareto_front, True)
        return result

    def search(
        self, model: ModelFunction, problem: Problem, start: FloatArray
    ) -> OptimizationResult:
        """Search once; later searches of a run use the scales of the first one."""

        def show(design: Designs, front: Designs | None) -> None:
            x = self.judge.space.to_unit(evaluator.space.to_physical(design.x))
            items = None if front is None else evaluator.describe(front)
            self._report(self.judge.describe(self.judge.judge(x, design.outputs))[0], items)

        settings = self.settings
        evaluator = Evaluator(
            model,
            problem,
            settings,
            limit=None if settings.method == NSGA2 else settings.max_evaluations,
            scales=None if self.judge is None else self.judge.scales,
            should_stop=self._stop.is_set,
            on_design=show,
        )
        self.judge = self.judge or evaluator
        self._evaluator = evaluator
        x = evaluator.space.to_unit(start)
        try:
            if evaluator.space.dimension:
                evaluator.find_scales(x)
                outcome = SOLVERS[settings.method](evaluator, x, settings)
            else:
                evaluator.evaluate(x)
                outcome = Outcome(evaluator.best, "All design variables are fixed.", True, True)
        except SearchEnded:
            outcome = Outcome(evaluator.best, "")
        self._evaluator = None
        self._evaluations += evaluator.evaluations
        self._failures += evaluator.failures
        return _result(evaluator, outcome, start)

    def _report(
        self, design: dict[str, Any], front: list[dict[str, Any]] | None, final: bool = False
    ) -> None:
        self._on_progress(
            {
                "evaluations": self.evaluations,
                "design": design,
                "front": front,
                "limit_sizes": self.judge.limit_sizes(),
            },
            final,
        )


def _result(evaluator: Evaluator, outcome: Outcome, start: FloatArray) -> OptimizationResult:
    design = outcome.design
    if design is None:
        return OptimizationResult(
            x=start,
            cost=float("inf"),
            objectives={},
            constraints={},
            max_violation=float("inf"),
            message=outcome.message,
            success=False,
            feasibility_tolerance=evaluator.tolerance,
        )
    shown, front = evaluator.describe(design)[0], None
    if isinstance(outcome, ParetoOutcome) and outcome.front is not None:
        front = evaluator.describe(outcome.front)
        for item, distance in zip(front, outcome.distances.tolist()):
            item["cost"] = distance
        shown["cost"] = float(outcome.distances.min())
    feasible = design.violation[0] <= evaluator.tolerance
    return OptimizationResult(
        **shown,
        message=outcome.message,
        success=bool(feasible and (outcome.converged or outcome.completed)),
        pareto_front=front,
        feasibility_tolerance=evaluator.tolerance,
        converged=outcome.converged,
        budget_completed=outcome.completed and not outcome.converged,
        limit_sizes=evaluator.limit_sizes(),
        objective_scales=evaluator.objective_scales(),
    )


__all__ = ["OptimizationRun"]
