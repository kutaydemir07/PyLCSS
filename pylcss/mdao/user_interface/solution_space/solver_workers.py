# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
# Markus Zimmermann, Johannes Edler von Hoessle
# Computing solution spaces for robust design
# https://doi.org/10.1002/nme.4450

"""Background threads of the solution-space page."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore

from pylcss.translation import tr, tr_message

from ...batch import EvaluationCancelled
from ...problem import DesignProblem
from ...solution_space import (
    FamilyResult,
    Limits,
    MultipleBoxResult,
    MultipleBoxSolver,
    ProductFamilySolver,
    Requirement,
    SolutionSpaceSolver,
)
from ...solution_space.box_problem import BoxProblem
from ...solution_space.box_test import check_box
from ...solution_space.contracts import SampleBatch
from ...solution_space.design_space import DesignSpace
from ...solution_space.resampling import PlotAxes, sample_for_plots
from .results import SolverRun, TestedBox

logger = logging.getLogger(__name__)

__all__ = [
    "SEED_LIMIT",
    "AnalysisWorker",
    "BoxTestWorker",
    "MultipleBoxWorker",
    "ProductFamilyWorker",
    "ResampleWorker",
    "RunInputs",
    "SolverWorker",
]

SEED_LIMIT = 2**31


@dataclass(frozen=True)
class RunInputs:
    """What a calculation starts from; ``problem`` must be a private copy."""

    problem: DesignProblem
    lower: np.ndarray  # design range, one value per variable
    upper: np.ndarray
    limits: Limits
    held: np.ndarray  # ranges that the box keeps, NaN for the free variables
    requirement: Requirement
    seed: int


class AnalysisWorker(QtCore.QThread):
    """Run one calculation; ``finished`` always follows, also after cancel or error.

    The model is wrapped so that a stop request also ends a long batch of slow model calls,
    and to count the evaluations while they run.
    """

    progress_signal = QtCore.Signal(str)
    result_signal = QtCore.Signal(object)
    error_signal = QtCore.Signal(str)

    def __init__(self, inputs: RunInputs) -> None:
        super().__init__()
        self.inputs = inputs
        self._stop_requested = False
        self.evaluations = 0
        self.model_seconds = 0.0
        self._model = inputs.problem.system_model
        inputs.problem.set_system_model(self._run_model)

    def _run_model(self, **values):
        if self._stop_requested:
            raise EvaluationCancelled("Stopped by the user.")
        designs = max(map(np.size, values.values()), default=1)
        started = time.perf_counter()
        try:
            return self._model(**values)
        except Exception:
            if designs > 1:  # these designs follow one by one
                designs, started = 0, time.perf_counter()
            raise
        finally:
            self.evaluations += designs
            self.model_seconds += time.perf_counter() - started

    def stop(self) -> None:
        self._stop_requested = True

    def stopped(self) -> bool:
        return self._stop_requested

    def run(self) -> None:
        try:
            result = self.calculate()
        except Exception as exc:
            if not self._stop_requested:
                logger.exception("%s failed", type(self).__name__)
                self.error_signal.emit(str(exc))
        else:
            if not self._stop_requested:
                self.result_signal.emit(result)

    def calculate(self) -> object:
        """Return the result; runs in the background thread."""
        raise NotImplementedError

    def report(self, text: str) -> None:
        self.progress_signal.emit(tr_message(text))

    def box_problem(self) -> BoxProblem:
        inputs = self.inputs
        space = DesignSpace.of_problem(inputs.problem, inputs.lower, inputs.upper, held=inputs.held)
        return BoxProblem(inputs.problem, space, inputs.limits)


class SolverWorker(AnalysisWorker):
    """Compute one box, once per seed; the result is a list of ``SolverRun``."""

    def __init__(
        self, inputs: RunInputs, *, include_objectives: bool, max_evaluations: int | None = None, run_count: int = 1
    ) -> None:
        super().__init__(inputs)
        self.include_objectives = include_objectives
        self.max_evaluations = max_evaluations
        self.run_count = run_count

    def calculate(self) -> list[SolverRun]:
        runs = []
        while len(runs) < self.run_count and not self.stopped():
            runs.append(self._solve(len(runs)))
        return runs

    def _solve(self, number: int) -> SolverRun:
        inputs = self.inputs
        solver = SolutionSpaceSolver(
            inputs.problem,
            inputs.lower,
            inputs.upper,
            inputs.limits.lower,
            inputs.limits.upper,
            held=inputs.held,
            include_objectives=self.include_objectives,
            requirement=inputs.requirement,
            max_evaluations=self.max_evaluations,
            seed=(inputs.seed + number) % SEED_LIMIT,
        )

        def report(text: str) -> None:
            text = tr_message(text)
            if self.run_count > 1:
                text = tr("Run {number} of {count}: {step}", number=number + 1, count=self.run_count, step=text)
            self.progress_signal.emit(text)

        started = time.perf_counter()
        box, samples = solver.solve(report, self.stopped)
        return SolverRun(box, samples, solver.summary, time.perf_counter() - started, solver.optimum)


class MultipleBoxWorker(AnalysisWorker):
    """Find several separate boxes; the result is a ``MultipleBoxResult``."""

    def calculate(self) -> MultipleBoxResult:
        inputs = self.inputs
        solver = MultipleBoxSolver(
            inputs.problem,
            inputs.lower,
            inputs.upper,
            inputs.limits.lower,
            inputs.limits.upper,
            held=inputs.held,
            requirement=inputs.requirement,
            seed=inputs.seed,
        )
        return solver.solve(self.report, self.stopped)


class ProductFamilyWorker(AnalysisWorker):
    """Solve every product variant with common ranges; the result is a ``FamilyResult``."""

    def __init__(self, inputs: RunInputs, variants: dict[str, Limits]) -> None:
        super().__init__(inputs)
        self.variants = variants

    def calculate(self) -> FamilyResult | None:
        inputs = self.inputs
        solver = ProductFamilySolver(
            inputs.problem,
            inputs.lower,
            inputs.upper,
            self.variants,
            held=inputs.held,
            requirement=inputs.requirement,
            seed=inputs.seed,
        )
        return solver.solve(self.report, self.stopped)


class BoxTestWorker(AnalysisWorker):
    """Count the good designs in a given box; the result is a ``TestedBox``."""

    def __init__(self, inputs: RunInputs, bounds: np.ndarray) -> None:
        super().__init__(inputs)
        self.bounds = bounds.copy()

    def calculate(self) -> TestedBox:
        inputs, box_problem = self.inputs, self.box_problem()
        started = time.perf_counter()
        test = check_box(box_problem, self.bounds, inputs.requirement, np.random.default_rng(inputs.seed))
        elapsed = time.perf_counter() - started
        box = box_problem.space.box(self.bounds)
        return TestedBox(self.bounds, float(np.prod(box[:, 1] - box[:, 0])), test, elapsed)


class ResampleWorker(AnalysisWorker):
    """Evaluate fresh points for every plot; the result is one batch per plot."""

    def __init__(
        self,
        inputs: RunInputs,
        boxes: Sequence[np.ndarray],
        *,
        sample_size: int,
        plot_axes: Sequence[PlotAxes],
        others_at_center: bool,
    ) -> None:
        super().__init__(inputs)
        self.boxes = [box.copy() for box in boxes]
        self.sample_size = sample_size
        self.plot_axes = plot_axes
        self.others_at_center = others_at_center

    def calculate(self) -> list[SampleBatch]:
        return sample_for_plots(
            self.box_problem(),
            self.boxes,
            self.plot_axes,
            self.sample_size,
            np.random.default_rng(),
            others_at_center=self.others_at_center,
        )
