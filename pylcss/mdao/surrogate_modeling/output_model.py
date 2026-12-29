# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Find the best surrogate for one output.

Every output gets its own choice of three things: whether the model works on the
values or on their logarithms, the kind of model, and which inputs it uses. All
choices are made by cross-validation: each sample is predicted by a model that was
fitted without it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .contracts import FloatArray, Folds
from .kriging import KrigingRegressor
from .polynomial_chaos import PolynomialChaosRegressor

# Other kinds (radial basis functions, support vector regression, trees, PLS with
# Kriging) and weighted averages of models were compared on twenty engineering
# functions with 30 to 250 samples. None of them lowered the error.
KINDS: tuple[tuple[str, Callable[[], Any]], ...] = (
    ("Kriging", KrigingRegressor),
    ("Kriging (product kernel)", partial(KrigingRegressor, product=True)),
    ("Polynomial chaos", PolynomialChaosRegressor),
)
_POLYNOMIAL = KINDS[-1][0]
_FOLDS = 5
# An input whose total effect on the variance is below one of these is left out,
# if that does not raise the error noticeably.
_EFFECT_THRESHOLDS = (0.001, 0.01, 0.03, 0.09)
_ACCEPTED_INCREASE = 1.02
_NEGLIGIBLE_ERROR = 1e-4  # relative to the standard deviation of the output
_MIN_LOG_RATIO = 1.5  # with less spread, the logarithm is almost a straight line
_MAX_EXPONENT = 700.0


class OutputModel:
    """One kind of model for one output, with its inputs and its scale.

    Many laws of engineering are products of powers, such as F L³ / (3 E I). On
    logarithmic scales they are straight lines, which take far fewer samples to learn.
    This is a fixed form of the input warping of Snoek et al., "Input warping for
    Bayesian optimization of non-stationary functions" (2014).
    """

    def __init__(
        self, kind: str, model: Any, inputs: FloatArray, logarithmic: bool = False
    ) -> None:
        self.kind = kind
        self.model = model
        self.inputs = inputs
        self.logarithmic = logarithmic  # where the values suit it

    def fit(self, X: FloatArray, y: FloatArray) -> OutputModel:
        columns = X[:, self.inputs]
        self._input_scale = _LogColumns(columns) if self.logarithmic else None
        self._log_output = self.logarithmic and _suits_logarithm(y)
        self._sign = float(np.sign(y[0])) if self._log_output else 1.0
        self.model.fit(self._scaled(columns), self._transformed(y))
        return self

    def tuned_copy(self) -> OutputModel:
        """Return an unfitted copy that keeps the tuning, for similar samples."""
        model = self.model.tuned_copy()
        return OutputModel(self.kind, model, self.inputs, self.logarithmic)

    def predict(self, X: FloatArray, return_std: bool = False) -> Any:
        columns = self._scaled(X[:, self.inputs])
        if not return_std:
            return self._restored(self.model.predict(columns))
        mean, std = self.model.predict(columns, return_std=True)
        if not self._log_output:
            return mean, std
        # Half the width of the range that one standard deviation covers.
        return self._restored(mean), 0.5 * (_exp(mean + std) - _exp(mean - std))

    def covariance(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the covariance of the errors at these points, and the noise variance."""
        columns = self._scaled(X[:, self.inputs])
        covariance, noise = self.model.covariance(columns)
        if not self._log_output:
            return covariance, np.full(len(X), noise)
        # A small change of the logarithm is a relative change of the value.
        size = _exp(self.model.predict(columns))
        return covariance * np.outer(size, size), noise * size**2

    def left_out(self, X: FloatArray, y: FloatArray, folds: Folds) -> FloatArray:
        """Predict every row of the fitted data without the rows of its fold."""
        columns = self._scaled(X[:, self.inputs])
        return self._restored(self.model.left_out(columns, self._transformed(y), folds))

    def _scaled(self, columns: FloatArray) -> FloatArray:
        return columns if self._input_scale is None else self._input_scale(columns)

    def _transformed(self, y: FloatArray) -> FloatArray:
        return np.log(self._sign * y) if self._log_output else y

    def _restored(self, values: FloatArray) -> FloatArray:
        return self._sign * _exp(values) if self._log_output else values

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Earlier versions took the logarithm of the output only.
        self._input_scale = None
        self._log_output = state["logarithmic"]
        self.__dict__.update(state)


class _LogColumns:
    """Take the logarithm of the columns that it suits."""

    def __init__(self, X: FloatArray) -> None:
        self._columns = [i for i, column in enumerate(X.T) if _suits_logarithm(column)]
        chosen = X[:, self._columns]
        self._signs = np.sign(chosen[0])
        # Sampling rarely reaches the limits of an input, so there is room below.
        self._smallest = 0.5 * np.abs(chosen).min(axis=0)

    def __call__(self, X: FloatArray) -> FloatArray:
        X = X.copy()
        sizes = X[:, self._columns] * self._signs
        # Further below, the tangent goes on, because zero has no logarithm.
        above = np.maximum(sizes, self._smallest)
        X[:, self._columns] = np.log(above) + (sizes - above) / self._smallest
        return X


@dataclass
class Candidate:
    """A fitted model that was tried, and how well it compared."""

    model: OutputModel
    min_effect: float  # inputs with a smaller effect were left out
    error: float  # root mean square of the left-out errors


@dataclass
class Search:
    """All models that were tried for one output, the best one first.

    ``left_out`` holds a prediction for every sample, and its standard deviation,
    by a model that has not used that sample in any way.
    """

    tried: list[Candidate]
    left_out: FloatArray
    left_out_std: FloatArray


def find_output_model(
    X: FloatArray,
    y: FloatArray,
    random_state: int = 42,
    report: Callable[[str], None] = lambda _kind: None,
) -> Search:
    """Find the best model for ``y``.

    ``report`` gets the kind of each model before it is fitted and may raise to stop
    the search.
    """
    # Splitting matrices of this size among the cores takes longer than using one core.
    with threadpool_limits(1, user_api="blas"):
        folds = cross_validation_folds(X, random_state)

        def attempt(
            kind: str, inputs: FloatArray, logarithmic: bool, min_effect: float = 0.0
        ) -> Candidate:
            report(kind)
            model = _new_model(kind, inputs, logarithmic).fit(X, y)
            with np.errstate(over="ignore"):  # the exponential of a bad logarithm
                error = float(np.sqrt(np.mean((model.left_out(X, y, folds) - y) ** 2)))
            return Candidate(model, min_effect, error)

        tried = _compare(X, y, attempt)

        # The comparison saw all samples when it tuned the models and chose the inputs.
        # That is fair between models, but with few samples it makes all of them look
        # too good. So the winner is judged by repeating both in each fold.
        left_out, std = np.empty_like(y), np.empty_like(y)
        for kept, held in folds:
            report(tried[0].model.kind)
            part = _repeat(tried[0], X[kept], y[kept])
            left_out[held], std[held] = part.predict(X[held], return_std=True)
    return Search(tried, left_out, std)


def _compare(
    X: FloatArray, y: FloatArray, attempt: Callable[..., Candidate]
) -> list[Candidate]:
    """Try one choice after the other and return all models, the best one first."""
    first, *others = (kind for kind, _make in KINDS)
    every_input = _varying(X)

    # One kind is enough to tell which scale suits the data.
    scales = [False]
    if _suits_logarithm(y) or any(map(_suits_logarithm, X.T)):
        scales.append(True)
    tried = [attempt(first, every_input, scale) for scale in scales]
    scale = _best(tried).model.logarithmic
    tried += [attempt(kind, every_input, scale) for kind in others]
    best = _best(tried)

    # The sparse polynomial tells which inputs matter, for any kind of model.
    polynomial = tried[-1].model
    # It is sparse itself, so Kriging has to show what fewer inputs gain.
    leaders = [first] if best.model is polynomial else [best.model.kind]
    if best.model is polynomial:
        leaders.append(_POLYNOMIAL)
    negligible = _NEGLIGIBLE_ERROR * float(y.std())
    lowest, reduced = best.error, []
    for min_effect, inputs in _smaller_input_sets(polynomial):
        smaller = [attempt(kind, inputs, scale, min_effect) for kind in leaders]
        tried += smaller
        error = _best(smaller).error
        if error <= max(lowest * _ACCEPTED_INCREASE, negligible):
            reduced, lowest = smaller, min(lowest, error)
    if reduced:
        fewest = reduced[0]
        reduced += [
            attempt(kind, fewest.model.inputs, scale, fewest.min_effect)
            for kind in (first, *others)
            if kind not in leaders and kind != _POLYNOMIAL
        ]
        tried += reduced[len(leaders) :]
        best = _best(reduced)
    return sorted(tried, key=lambda candidate: (candidate is not best, candidate.error))


def _best(candidates: Iterable[Candidate]) -> Candidate:
    return min(candidates, key=lambda candidate: candidate.error)


def _new_model(kind: str, inputs: FloatArray, logarithmic: bool) -> OutputModel:
    return OutputModel(kind, dict(KINDS)[kind](), inputs, logarithmic)


def _repeat(candidate: Candidate, X: FloatArray, y: FloatArray) -> OutputModel:
    """Make the same kind of model from other samples, from the beginning."""
    inputs, logarithmic = _varying(X), candidate.model.logarithmic
    if candidate.min_effect:
        polynomial = _new_model(_POLYNOMIAL, inputs, logarithmic).fit(X, y)
        strong = polynomial.model.total_effects_ >= candidate.min_effect
        if strong.any():
            inputs = inputs[strong]
    return _new_model(candidate.model.kind, inputs, logarithmic).fit(X, y)


def cross_validation_folds(X: FloatArray, random_state: int = 42) -> Folds:
    """Split the rows for cross-validation; repeated designs stay together."""
    _designs, design_of_row = np.unique(X, axis=0, return_inverse=True)
    design_of_row = design_of_row.ravel()
    count = design_of_row.max() + 1
    parts = min(_FOLDS, count)
    if parts < 2:
        raise ValueError("All samples have the same inputs. Vary at least one.")
    order = np.random.default_rng(random_state).permutation(count)
    fold_of_row = (order % parts)[design_of_row]
    return [
        (np.flatnonzero(fold_of_row != part), np.flatnonzero(fold_of_row == part))
        for part in range(parts)
    ]


def _varying(X: FloatArray) -> FloatArray:
    """Return the inputs that a model can learn from."""
    varying = np.flatnonzero(np.ptp(X, axis=0) > 0)
    return varying if len(varying) else np.arange(X.shape[1])


def _smaller_input_sets(polynomial: OutputModel) -> list[tuple[float, FloatArray]]:
    """Return ever smaller sets of inputs, each with its smallest accepted effect."""
    sets, size = [], len(polynomial.inputs)
    for threshold in _EFFECT_THRESHOLDS:
        inputs = polynomial.inputs[polynomial.model.total_effects_ >= threshold]
        if 0 < len(inputs) < size:
            sets.append((threshold, inputs))
            size = len(inputs)
    return sets


def _suits_logarithm(values: FloatArray) -> bool:
    sizes = np.abs(values)
    same_sign = bool((values > 0).all() or (values < 0).all())
    return same_sign and sizes.max() > _MIN_LOG_RATIO * sizes.min()


def _exp(values: FloatArray) -> FloatArray:
    return np.exp(np.clip(values, -_MAX_EXPONENT, _MAX_EXPONENT))


__all__ = [
    "KINDS",
    "Candidate",
    "OutputModel",
    "Search",
    "cross_validation_folds",
    "find_output_model",
]
