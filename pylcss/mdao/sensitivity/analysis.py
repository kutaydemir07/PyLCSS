# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One sensitivity analysis: from the problem to the indices of every output."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np

from pylcss.mdao.batch import ModelFunction
from pylcss.mdao.steps import nearest_step, step_count

from .design import FloatArray, SaltelliDesign, SampledInput
from .effects import main_effects
from .evaluation import ModelRuns, run_model
from .indices import sobol_indices
from .results import SobolResult

__all__ = ["Analysis", "Study", "analyze", "can_vary", "nominal_value"]

_LEAST_BASE_SAMPLES = 32
_FIRST_STAGE = 64  # base samples; the spreads of fewer are too rough to end a run
_ROUND_OFF = 1e-12  # relative change that an output can have from rounding alone


class Problem(Protocol):
    """The part of the design problem that the analysis reads."""

    design_variables: Sequence[Mapping[str, Any]]
    parameters: Sequence[Mapping[str, Any]]
    quantities_of_interest: Sequence[Mapping[str, Any]]
    system_model: ModelFunction | None


def nominal_value(variable: Mapping[str, Any]) -> float:
    """The value of the design in use, if there is one, or the middle of the range."""
    low, high, step = float(variable["min"]), float(variable["max"]), variable.get("step")
    value = min(max(float(variable.get("value", 0.5 * (low + high))), low), high)
    return float(nearest_step(value, low, high, step)) if step else value


def can_vary(variable: Mapping[str, Any]) -> bool:
    """Whether the limits, and the step if there is one, leave more than one value."""
    low, high, step = float(variable["min"]), float(variable["max"]), variable.get("step")
    return step_count(low, high, step) > 1 if step else low < high


@dataclass(frozen=True)
class Study:
    """Everything the result depends on. It does not change with the problem it came from."""

    model: ModelFunction
    inputs: tuple[SampledInput, ...]
    constants: Mapping[str, Any]
    units: Mapping[str, str]  # of every output
    accuracy: float = 0.05  # wanted for every S1 and ST, as half the width of the interval
    base_samples: int = 16_384  # at most, if the accuracy is not reached earlier
    seed: int = 42

    @classmethod
    def of(cls, problem: Problem, *, held: Mapping[str, float] | None = None,
           distributions: Mapping[str, str] | None = None, **settings: Any) -> Study:
        """The study of a problem; *held* are the inputs that keep one value.

        An input with only one allowed value is held as well.
        """
        if problem.system_model is None:
            raise ValueError("The model has not been started yet.")
        if not problem.quantities_of_interest:
            raise ValueError("The model has no quantity of interest.")
        constants = {str(item["name"]): item["value"] for item in problem.parameters}
        inputs = []
        for variable in problem.design_variables:
            name, low, high = str(variable["name"]), float(variable["min"]), float(variable["max"])
            if name in (held or {}):
                constants[name] = float(held[name])
            elif not can_vary(variable):
                constants[name] = low
            else:
                distribution = (distributions or {}).get(name, "unif")
                inputs.append(SampledInput(name, low, high, distribution, variable.get("step")))
        units = {str(item["name"]): str(item.get("unit", "-")) for item in problem.quantities_of_interest}
        return cls(problem.system_model, tuple(inputs), constants, units, **settings)

    def continues(self, other: Study) -> bool:
        """Whether the runs of the other study are the same, except for their number."""
        return replace(self, base_samples=other.base_samples, accuracy=other.accuracy) == other


@dataclass(frozen=True)
class Analysis:
    """The results by output, why the others have none, and the runs for a later, larger study."""

    study: Study
    runs: ModelRuns
    stopped: bool
    results: dict[str, SobolResult] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def analyze(
    study: Study,
    *,
    earlier: Analysis | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] = lambda _done, _expected: None,
    show: Callable[[Analysis], None] = lambda _analysis: None,
) -> Analysis:
    """Double the base samples until the indices of every output are accurate enough.

    ``show`` gets the analysis after each doubling but the last. The runs of an *earlier*
    analysis are used again if they belong to the same study. After a stop, the indices come from
    the base samples that are complete.
    """
    runs = earlier.runs if earlier is not None and study.continues(earlier.study) else None
    base_samples = min(runs.design.base_samples if runs else _FIRST_STAGE, study.base_samples)
    expected = base_samples
    while True:
        design = SaltelliDesign(study.inputs, base_samples, seed=study.seed)
        runs = ModelRuns.prepare(design, tuple(study.units), runs)
        expected_runs = expected * design.shape[1]
        finished = run_model(study.model, runs, study.constants, should_stop=should_stop,
                             progress=lambda done, expected=expected_runs: progress(done, expected))
        analysis = _evaluate(study, runs, stopped=not finished)
        uncertain = [result for result in analysis.results.values() if not result.converged]
        if not finished or not uncertain or base_samples >= study.base_samples:
            return analysis
        show(analysis)
        base_samples *= 2
        needed = max(result.sufficient_base_samples for result in uncertain)
        expected = min(max(needed, base_samples), study.base_samples)


def _evaluate(study: Study, runs: ModelRuns, *, stopped: bool) -> Analysis:
    analysis = Analysis(study, runs, stopped)
    if runs.complete < min(_LEAST_BASE_SAMPLES, study.base_samples):
        return analysis
    for (name, unit), values in zip(study.units.items(), runs.values[:, :runs.complete]):
        reason = _why_not(values, runs.error)
        if reason:
            analysis.errors[name] = reason
        else:
            analysis.results[name] = _result(study, runs.design, values, unit)
    return analysis


def _why_not(values: FloatArray, first_error: str) -> str:
    """Why an output has no indices, or an empty string."""
    finite = np.isfinite(values)
    ab, ba = np.split(finite[:, 2:], 2, axis=1)
    usable = finite[:, :2].all(axis=1, keepdims=True) & ab & ba
    if usable.sum(axis=0).min() < max(_LEAST_BASE_SAMPLES, len(values) / 2):
        # The rest would describe another region than the ranges that the user entered.
        text = (f"{np.count_nonzero(~finite):,} of {values.size:,} evaluations have no value for this quantity of interest, "
                "which is too many. Narrow the ranges to where the model works, or fix the model.")
        return f"{text} First error: {first_error}" if first_error else text
    known = values[finite]
    if np.ptp(known) <= _ROUND_OFF * np.abs(known).max():
        return f"This quantity of interest has the same value in all {values.size:,} evaluations."
    return ""


def _result(study: Study, design: SaltelliDesign, values: FloatArray, unit: str) -> SobolResult:
    indices = sobol_indices(values, len(design.inputs))
    independent = values[:, :2][np.isfinite(values[:, :2])]
    return SobolResult(
        unit=unit,
        inputs=[item.name for item in design.inputs],
        distributions=[item.distribution for item in design.inputs],
        first=indices.first,
        total=indices.total,
        first_spread=indices.first_spread,
        total_spread=indices.total_spread,
        second=indices.second,
        second_spread=indices.second_spread,
        base_samples=len(values),
        model_runs=values.size,
        failed_runs=int(np.count_nonzero(~np.isfinite(values))),
        accuracy=study.accuracy,
        mean=float(independent.mean()),
        deviation=float(independent.std()),
        lowest=float(independent.min()),
        highest=float(independent.max()),
        extreme_share=_extreme_share(independent),
        effects=main_effects(design, values),
    )


def _extreme_share(values: FloatArray) -> float:
    """The part of the variance that comes from the 0.1 % of the values farthest from the mean."""
    squares = np.sort((values - values.mean()) ** 2)
    return float(squares[-max(len(squares) // 1000, 1):].sum() / squares.sum())
