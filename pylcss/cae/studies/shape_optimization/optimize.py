# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The optimization run: analyzes the designs that the search proposes and reports the best one."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..run_control import CancelCallback, ProgressCallback, StudyCancelled, stage
from ..study_result import StudyResult
from .evaluate import Design, DesignEvaluator, parallel_trials
from .report import live_report, optimization_report, trial_row
from .search import TrustRegionSearch
from .variables import allowed_values

logger = logging.getLogger(__name__)


@dataclass
class Trial:
    """One row of the history; the design itself is kept only for the best trials."""

    number: int
    values: np.ndarray
    in_bounds: bool = True
    design: Design | None = None
    reason: str = ""  # why the design could not be analyzed

    @property
    def feasible(self) -> bool:
        return self.in_bounds and self.design is not None and self.design.assessment.feasible

    def rank(self) -> tuple[int, float, float]:
        """Sorts feasible designs by objective, before the others by violation."""
        assessment = self.design.assessment
        if self.feasible:
            return 0, assessment.objective, 0.0
        return 1 if self.in_bounds else 2, assessment.violation, assessment.objective


class OptimizationRun:
    """Runs the search within the budget and remembers the best design."""

    def __init__(self, study: Any, evaluator: DesignEvaluator, progress_callback: ProgressCallback | None = None,
                 stop_callback: Callable[[], bool] = lambda: False):
        settings = study.solver
        self.evaluator = evaluator
        self.budget = max(2, int(settings.get_property("budget")))
        self.stall_limit = max(0, int(settings.get_property("stall_limit") or 0))
        self._progress, self._stop_requested = progress_callback, stop_callback
        variables = evaluator.variables
        self.mesh_limits = evaluator.mesh_limits()
        self.low = np.array([variable["min"] for variable in variables], dtype=float)
        self.high = np.array([variable["max"] for variable in variables], dtype=float)
        for index, (low, high) in self.mesh_limits.items():
            self.low[index], self.high[index] = low, high
        self.span = self.high - self.low
        self.choices = {
            index: sizes[(sizes >= self.low[index] - 1e-9) & (sizes <= self.high[index] + 1e-9)]
            for index, variable in enumerate(variables) if (sizes := allowed_values(variable)) is not None}
        self.trials_at_once, self.threads = parallel_trials(max(
            np.asarray(component["mesh"].p).shape[1] for component in evaluator.baseline.model.components))
        self.search = TrustRegionSearch(
            self._share(evaluator.baseline_values),
            choices={index: self._share(sizes, index) for index, sizes in self.choices.items()},
            batch=self.trials_at_once, fits=lambda share: evaluator.fits_mesh(self._values(share)),
        )
        start = evaluator.baseline_values
        in_bounds = bool(np.all((self.low - 1e-9 <= start) & (start <= self.high + 1e-9))) and all(
            np.any(np.isclose(sizes, start[index])) for index, sizes in self.choices.items())
        self.baseline = Trial(0, start, in_bounds, evaluator.baseline)
        self.best = self.baseline
        self.history = [trial_row(self.baseline)]
        self._last_improvement = 0
        if in_bounds:
            self.search.tell([self._share(start)], [self._response(self.baseline)])
        self._show_trials()

    def run(self) -> str:
        """Analyze designs until the search ends; returns the reason for the end."""
        with ThreadPoolExecutor(self.trials_at_once) as pool:
            while True:
                done = len(self.history) - 1
                if self._stop_requested():
                    return "Stopped"
                if done >= self.budget:
                    return "All trials used"
                if self.stall_limit and done - self._last_improvement >= self.stall_limit:
                    return f"No improvement in {self.stall_limit} trials"
                shares = self.search.ask()[:self.budget - done]
                if not shares:
                    return "Converged"
                trials = self._analyze(pool, [Trial(done + 1 + i, self._values(share)) for i, share in enumerate(shares)])
                if len(trials) == len(shares):
                    self.search.tell(shares, [self._response(trial) for trial in trials])

    def _analyze(self, pool: ThreadPoolExecutor, trials: list[Trial]) -> list[Trial]:
        """Analyze designs in parallel; returns those that ended before a stop."""
        self._report_progress(trials[0].number - 1)
        futures = {pool.submit(self.evaluator.evaluate, trial.number, trial.values, self.threads): trial
                   for trial in trials}
        ended = []
        for future in as_completed(futures):
            trial = futures[future]
            try:
                trial.design = future.result()
            except StudyCancelled:
                if not self._stop_requested():
                    raise
                continue
            except Exception as exc:
                if self._stop_requested():
                    continue  # the stop also ends the mesher and the solver, which then report an error
                # One design that cannot be built, meshed or solved must not end the run.
                logger.debug("Trial %d failed", trial.number, exc_info=exc)
                trial.reason = str(exc) or type(exc).__name__
            ended.append(trial)
            if trial.design is not None and trial.rank() < self.best.rank():
                self.best = trial
                self._last_improvement = trial.number
            self._report_progress(trials[0].number - 1 + len(ended))
        ended.sort(key=lambda trial: trial.number)
        self.history.extend(trial_row(trial) for trial in ended)
        self._show_trials()
        return ended

    def _report_progress(self, done: int) -> None:
        text = f"Trial {done} of {self.budget}"
        if self.best.number:
            metrics = self.best.design.solution.metrics
            text += (f" · Best: {metrics['mass_kg']:.3g} kg, {metrics['metric_stress_mpa']:.0f} MPa"
                     + ("" if self.best.feasible else ", limits not met"))
        stage(self._progress, text, done, self.budget)

    def _show_trials(self) -> None:
        """Send the trials and the best design so far, for the display during the run."""
        if self._progress is None:
            return
        solution = self.best.design.solution
        shown = {key: solution.cases[solution.governing_case].get(key)
                 for key in ("type", "mesh", "stress", "displacement", "stress_location")}
        self._progress({**shown, "shape_opt": live_report(self)}, None, len(self.history) - 1, self.budget)

    def _response(self, trial: Trial) -> tuple[Sequence[float], list[float]] | None:
        """Objective and margins for the search."""
        if trial.design is None or not trial.design.assessment.interfaces_intact:
            # A broken bond carries no load, so the stresses mean nothing for the next designs.
            return None
        objective, ratios = self.evaluator.requirements.for_search(
            trial.design.assessment, trial.design.solution.cases)
        return objective, [-float(np.log(max(ratio, 1e-6))) for ratio in ratios]

    def _share(self, values: np.ndarray, index: int | None = None) -> np.ndarray:
        rows = slice(None) if index is None else index
        return np.clip((values - self.low[rows]) / self.span[rows], 0.0, 1.0)

    def _values(self, share: np.ndarray) -> np.ndarray:
        """Sizes without needless digits, in steps of about a ten thousandth of the range."""
        values = self.low + np.asarray(share) * self.span
        digits = 4 - np.floor(np.log10(self.span)).astype(int)
        rounded = np.clip([round(float(value), int(count)) for value, count in zip(values, digits)], self.low, self.high)
        for index, sizes in self.choices.items():
            rounded[index] = sizes[np.argmin(np.abs(sizes - values[index]))]
        return rounded


def run_shape_optimization(
    study: Any, cache: Any, progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None, stop_callback: Callable[[], bool] = lambda: False,
) -> Any:
    """Run a shape or size optimization and return a ``StudyResult``.

    *cancel_callback* ends the run without a result, *stop_callback* with the best design so far.
    """
    def interrupted() -> bool:
        return stop_callback() or (cancel_callback is not None and cancel_callback())

    stage(progress_callback, "Analyzing the baseline")
    evaluator = DesignEvaluator(
        study, cache, study.solver.enabled_variables(), progress_callback, interrupted)
    if evaluator.morphs:
        evaluator.check_dragging()
        stage(progress_callback, "Checking how far the mesh can be morphed")
    run = OptimizationRun(study, evaluator, progress_callback, stop_callback)
    stop_reason = run.run()

    report = optimization_report(run, stop_reason)
    best, baseline = run.best.design, evaluator.baseline
    result = StudyResult(study.kind)
    for name, payload in best.solution.cases.items():
        entry = {
            **payload,
            "shape_opt": report,
        }
        if best is not baseline:
            entry["_baseline_contour"] = {key: baseline.solution.cases[name].get(key)
                                          for key in ("mesh", "stress", "displacement", "stress_location")}
        if best.movement is not None:
            entry["shape_change_mm"] = np.concatenate(best.movement)
        result.results[name] = entry
    stage(progress_callback, report["status"], run.budget, run.budget)
    return result
