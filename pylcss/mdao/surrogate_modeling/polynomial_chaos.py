# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Sparse polynomial chaos expansion for one output.

Least angle regression ranks the terms, and the corrected leave-one-out error
decides how many of them, and which degree, the data support. This is the method
of Blatman and Sudret, "Adaptive sparse polynomial chaos expansion based on least
angle regression" (2011), which UQLab and OpenTURNS use as well.
"""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from scipy import linalg
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lars_path

from .contracts import FloatArray, Folds

_MAX_DEGREE = 12
_MAX_TERMS = 1500
# Terms that combine many inputs in high degree are rare in practice; this norm
# leaves them out (1 would keep the full expansion).
_NORM = 0.75
_TRUNCATION_SLACK = 1e-9
_FIRST_STEPS = 40

Term = tuple[tuple[int, int], ...]  # (input, degree) of every factor


class PolynomialChaosRegressor:
    """Polynomial in all inputs that keeps only the terms the data support."""

    def __init__(self) -> None:
        self.terms_: list[Term] = []  # besides the constant
        self.total_effects_: FloatArray | None = None

    def fit(self, X: FloatArray, y: FloatArray) -> PolynomialChaosRegressor:
        self.terms_ = []
        self._lower, self._upper = X.min(axis=0), X.max(axis=0)
        unit = self._to_unit(X)
        # Without a term that helps, the mean is the model.
        count, worse = len(y), 0
        best_error = _leave_one_out_error_of_mean(y)
        self._coefficients = np.array([y.mean()])
        self._inverse = np.array([[1.0 / np.sqrt(count)]])
        for degree in range(1, _MAX_DEGREE + 1):
            terms = _truncated_terms(X.shape[1], degree)
            if len(terms) > _MAX_TERMS:
                break
            expansion = _best_expansion(_basis(unit, terms), y)
            if expansion is not None and expansion[0] < best_error:
                best_error, chosen, coefficients, inverse = expansion
                self.terms_ = [terms[index] for index in chosen]
                self._coefficients, self._inverse = coefficients, inverse
                worse = 0
            elif self.terms_:
                worse += 1
            if worse == 2:
                break
        self._error_std = float(np.sqrt(best_error))
        self.total_effects_ = self._total_effects(X.shape[1])
        return self

    def tuned_copy(self) -> PolynomialChaosRegressor:
        """Return an unfitted copy; the terms are chosen again from its data."""
        return PolynomialChaosRegressor()

    def left_out(self, X: FloatArray, y: FloatArray, folds: Folds) -> FloatArray:
        """Predict every row with a polynomial that was fitted without its fold."""
        predicted = np.empty_like(y)
        for kept, held in folds:
            predicted[held] = PolynomialChaosRegressor().fit(X[kept], y[kept]).predict(X[held])
        return predicted

    def predict(self, X: FloatArray, return_std: bool = False) -> Any:
        basis = _with_constant(_basis(self._to_unit(X), self.terms_))
        mean = basis @ self._coefficients
        if not return_std:
            return mean
        # The usual prediction error of least squares, with the leave-one-out error
        # in place of the residual, which is too small for a fitted polynomial.
        leverage = ((basis @ self._inverse) ** 2).sum(axis=1)
        return mean, self._error_std * np.sqrt(1.0 + leverage)

    def _to_unit(self, X: FloatArray) -> FloatArray:
        span = np.where(self._upper > self._lower, self._upper - self._lower, 1.0)
        return 2.0 * (X - self._lower) / span - 1.0

    def _total_effects(self, inputs: int) -> FloatArray:
        """Share of the variance that each input takes part in (total Sobol index)."""
        effects = np.zeros(inputs)
        parts = self._coefficients[1:] ** 2
        for term, part in zip(self.terms_, parts):
            for index, _degree in term:
                effects[index] += part
        return effects / parts.sum() if parts.sum() > 0 else effects


def _truncated_terms(inputs: int, degree: int) -> list[Term]:
    """Return all products whose degrees stay within the truncation norm."""
    limit = degree**_NORM + _TRUNCATION_SLACK
    found: list[tuple[Term, float]] = [((), 0.0)]
    for index in range(inputs):
        found += [
            ((*term, (index, power)), used + power**_NORM)
            for term, used in found
            for power in range(1, degree + 1)
            if used + power**_NORM <= limit
        ]
        if len(found) > _MAX_TERMS + 1:
            break
    return [term for term, _used in found[1:]]


def _basis(unit: FloatArray, terms: list[Term]) -> FloatArray:
    """Evaluate products of Legendre polynomials with variance 1, one per column."""
    degree = max((power for term in terms for _index, power in term), default=0)
    legendre = np.ones((degree + 1, *unit.shape))
    if degree:
        legendre[1] = unit
    for power in range(1, degree):
        legendre[power + 1] = (
            (2 * power + 1) * unit * legendre[power] - power * legendre[power - 1]
        ) / (power + 1)
    legendre *= np.sqrt(2.0 * np.arange(degree + 1) + 1.0)[:, None, None]
    basis = np.ones((len(unit), len(terms)))
    for column, term in enumerate(terms):
        for index, power in term:
            basis[:, column] *= legendre[power][:, index]
    return basis


def _leave_one_out_error_of_mean(values: FloatArray) -> float:
    """Corrected error of the constant alone, by the same formula as below."""
    count = len(values)
    if count < 2:
        return 0.0
    return float(values.var()) * (count + 1) * count**2 / (count - 1) ** 3


def _with_constant(basis: FloatArray) -> FloatArray:
    return np.column_stack((np.ones(len(basis)), basis))


def _best_expansion(
    basis: FloatArray, values: FloatArray
) -> tuple[float, list[int], FloatArray, FloatArray] | None:
    """Return error, terms, coefficients and inverse factor of the best subset."""
    count, terms = basis.shape
    centered = basis - basis.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    usable = np.flatnonzero(norms > 1e-10 * np.sqrt(count))
    most = min(len(usable), count - 2, int(0.8 * count))
    if most < 1:
        return None
    columns = centered[:, usable] / norms[usable]
    gram = columns.T @ columns if count > len(usable) else None
    # The error falls to a minimum and rises again, so the path ends well after it.
    steps = min(_FIRST_STEPS, most)
    while True:
        expansion = _best_on_path(basis, values, columns, gram, usable, steps)
        if expansion is None or steps == most or len(expansion[1]) < 0.7 * steps:
            return expansion
        steps = min(2 * steps, most)


def _best_on_path(
    basis: FloatArray,
    values: FloatArray,
    columns: FloatArray,
    gram: FloatArray | None,
    usable: FloatArray,
    steps: int,
) -> tuple[float, list[int], FloatArray, FloatArray] | None:
    count = len(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _alphas, active, _path = lars_path(
            columns,
            values - values.mean(),
            Gram=gram,
            method="lar",
            max_iter=steps,
            return_path=False,
        )
    order = [int(usable[index]) for index in active]
    if not order:
        return None
    # One factorization gives the leave-one-out error for every number of terms.
    orthogonal, factor = np.linalg.qr(_with_constant(basis[:, order]))
    diagonal = np.abs(np.diag(factor))
    kept = int(np.argmax(np.append(diagonal, 0.0) <= 1e-10 * diagonal[0]))
    orthogonal, factor = orthogonal[:, :kept], factor[:kept, :kept]
    inverse = linalg.solve_triangular(factor, np.eye(kept))
    projections = orthogonal.T @ values
    fitted = np.cumsum(orthogonal * projections, axis=1)
    leverage = np.cumsum(orthogonal**2, axis=1)
    left_out = (values[:, None] - fitted) / np.maximum(1.0 - leverage, 1e-9)
    used = np.arange(1, kept + 1)
    correction = (1.0 + np.cumsum((inverse**2).sum(axis=0))) * count / (count - used)
    errors = (left_out**2).mean(axis=0) * correction
    size = int(np.argmin(errors)) + 1
    inverse = inverse[:size, :size]
    return (
        float(errors[size - 1]),
        order[: size - 1],
        inverse @ projections[:size],
        inverse,
    )


__all__ = ["PolynomialChaosRegressor"]
