# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Kriging (Gaussian process regression) for one output.

The model has a constant mean, a Matérn 5/2 covariance with one length scale per
input, and a noise term. Mean and variance follow from the data in closed form;
length scales and noise maximize the likelihood.

Few samples in many inputs leave the length scales undetermined. They therefore
get the prior of Hvarfner et al., "Vanilla Bayesian Optimization Performs Great in
High Dimensions" (2024), which expects smoother responses in more dimensions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg, optimize
from scipy.spatial.distance import cdist

from .contracts import FloatArray, Folds

# Solving for n samples takes memory of n² and time of n³, and tuning solves
# about a hundred times.
MAX_ROWS = 3000
_TUNING_ROWS = 300

_ROOT5 = np.sqrt(5.0)
_LENGTH_BOUNDS = np.log((1e-2, 1e3))  # inputs have a standard deviation of 1
_NOISE_BOUNDS = np.log((1e-9, 10.0))  # variance relative to the response
# Simulations have no noise, measurements can hide a third of their variance in
# it. The likelihood often has one optimum for each case, and more than one for
# the length scales. The best two of these starts are followed.
_NOISE_STARTS = np.log((1e-6, 1e-1))
_LENGTH_STARTS = np.log((1.0, 10.0))
_FOLLOWED_STARTS = 2
_TUNING_TOLERANCE = 1e-7  # relative change of the log likelihood
_PRIOR_VARIANCE = 3.0
_PRIOR_MEAN = np.sqrt(2.0) + np.log(np.sqrt(12.0))  # for ranges of length 1


def _random_rows(count: int, limit: int) -> np.ndarray:
    """Return at most ``limit`` row numbers, always the same ones for the same count."""
    if count <= limit:
        return np.arange(count)
    return np.random.default_rng(0).choice(count, limit, replace=False)


class KrigingRegressor:
    """Interpolate smooth responses, or smooth noisy ones, with an error estimate.

    With ``product`` the covariance is the product of one Matérn function per
    input, which suits responses that add up effects of single inputs. Otherwise
    it is one Matérn function of the scaled distance.
    """

    def __init__(self, product: bool = False) -> None:
        self.product = product
        self.parameters_: FloatArray | None = None  # log length scales, log noise
        self._tuned = False

    def fit(self, X: FloatArray, y: FloatArray) -> KrigingRegressor:
        rows = _random_rows(len(X), MAX_ROWS)
        features, targets = X[rows], y[rows]
        self._center, self._spread = _standardization(features)
        self._mean_y, self._scale_y = (
            float(part) for part in _standardization(targets)
        )
        points = (features - self._center) / self._spread
        values = (targets - self._mean_y) / self._scale_y
        if not self._tuned:
            self.parameters_ = self._tune(points, values)
        covariance = self._covariance(points, points)
        covariance[np.diag_indices(len(points))] += np.exp(self.parameters_[-1])
        self._factor = linalg.cholesky(covariance, lower=True)
        ones = linalg.cho_solve((self._factor, True), np.ones(len(points)))
        self._ones = ones
        self._constant = float(ones @ values / ones.sum())
        residual = values - self._constant
        self._weights = linalg.cho_solve((self._factor, True), residual)
        self._variance = float(residual @ self._weights / len(points))
        self._points = points
        return self

    def tuned_copy(self) -> KrigingRegressor:
        """Return an unfitted copy that keeps length scales and noise."""
        copy = KrigingRegressor(self.product)
        copy.parameters_, copy._tuned = self.parameters_, True
        return copy

    def left_out(self, X: FloatArray, y: FloatArray, folds: Folds) -> FloatArray:
        """Predict every row with this model, its length scales kept, without its fold.

        ``X`` and ``y`` are the data that it was fitted to. One inverse gives the
        errors of all folds, see Dubrule, "Cross validation of kriging in a unique
        neighborhood" (1983), and Ginsbourger and Schaerer, "Fast calculation of
        Gaussian process multiple-fold cross-validation residuals" (2023).
        """
        rows = _random_rows(len(X), MAX_ROWS)
        place = np.full(len(X), -1)
        place[rows] = np.arange(len(rows))
        inverse = linalg.cho_solve((self._factor, True), np.eye(len(rows)))
        inverse -= np.outer(self._ones, self._ones / self._ones.sum())
        # Rows beyond the limit were not used, so the model has not seen them.
        predicted = np.empty_like(y)
        unseen = place < 0
        predicted[unseen] = self.predict(X[unseen]) if unseen.any() else 0.0
        for _kept, held in folds:
            held = held[~unseen[held]]
            part = place[held]
            block = inverse[np.ix_(part, part)]
            error = linalg.solve(block, self._weights[part], assume_a="pos")
            predicted[held] = y[held] - error * self._scale_y
        return predicted

    def predict(self, X: FloatArray, return_std: bool = False) -> Any:
        points = (X - self._center) / self._spread
        covariance = self._covariance(points, self._points)
        mean = covariance @ self._weights + self._constant
        mean = mean * self._scale_y + self._mean_y
        if not return_std:
            return mean
        solved = linalg.solve_triangular(self._factor, covariance.T, lower=True)
        relative = 1.0 + np.exp(self.parameters_[-1]) - (solved**2).sum(axis=0)
        relative += (1.0 - covariance @ self._ones) ** 2 / self._ones.sum()
        std = np.sqrt(self._variance * np.maximum(relative, 0.0)) * self._scale_y
        return mean, std

    def covariance(self, X: FloatArray) -> tuple[FloatArray, float]:
        """Return how the errors at these points are related, and the noise variance."""
        points = (X - self._center) / self._spread
        cross = self._covariance(points, self._points)
        solved = linalg.solve_triangular(self._factor, cross.T, lower=True)
        gap = 1.0 - cross @ self._ones
        relative = self._covariance(points, points) - solved.T @ solved
        relative += np.outer(gap, gap / self._ones.sum())
        scale = self._variance * self._scale_y**2
        return relative * scale, float(np.exp(self.parameters_[-1])) * scale

    # -- covariance ----------------------------------------------------------------
    def _covariance(self, first: FloatArray, second: FloatArray) -> FloatArray:
        lengths = np.exp(self.parameters_[:-1])
        first, second = first / lengths, second / lengths
        if not self.product:
            distance = _ROOT5 * cdist(first, second)
            return (1.0 + distance + distance**2 / 3.0) * np.exp(-distance)
        exponent = np.zeros((len(first), len(second)))
        factor = np.ones_like(exponent)
        for column, other in zip(first.T, second.T):
            distance = _ROOT5 * np.abs(column[:, None] - other)
            exponent -= distance
            factor *= 1.0 + distance + distance**2 / 3.0
        return factor * np.exp(exponent)

    def _tune(self, points: FloatArray, values: FloatArray) -> FloatArray:
        rows = _random_rows(len(points), _TUNING_ROWS)
        points, values = points[rows], values[rows]
        inputs = points.shape[1]
        first, second = np.triu_indices(len(points), 1)
        distances = _ROOT5 * np.abs(points[first] - points[second])
        distances = np.asfortranarray(distances)  # every step below goes by columns
        loss = _ProductLoss if self.product else _RadialLoss
        loss = loss(distances, values)

        starts = [
            np.append(np.full(inputs, length), noise)
            for length in _LENGTH_STARTS
            for noise in _NOISE_STARTS
        ]
        starts.sort(key=lambda start: loss(start)[0])
        starts = starts[:_FOLLOWED_STARTS]
        results = [
            optimize.minimize(
                loss,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=[_LENGTH_BOUNDS] * inputs + [_NOISE_BOUNDS],
                options={"ftol": _TUNING_TOLERANCE},
            )
            for start in starts
        ]
        return min(results, key=lambda result: result.fun).x


class _Loss:
    """Negative log likelihood with prior, and its gradient.

    ``distances`` holds one row per pair of samples and one column per input.
    """

    def __init__(self, distances: FloatArray, values: FloatArray) -> None:
        self._distances = distances
        self._values = values
        count = len(values)
        self._pairs = np.triu_indices(count, 1)
        self._prior_mean = _PRIOR_MEAN + 0.5 * np.log(distances.shape[1])

    def __call__(self, parameters: FloatArray) -> tuple[float, FloatArray]:
        lengths, noise = parameters[:-1], np.exp(parameters[-1])
        count = len(self._values)
        covariance = np.eye(count) * (1.0 + noise)
        # Cholesky and its inverse read and write one triangle only.
        covariance[self._pairs[1], self._pairs[0]] = self._correlate(lengths)
        factor, failed = linalg.lapack.dpotrf(covariance, lower=True)
        if failed:
            return 1e25, np.zeros_like(parameters)
        inverse, _info = linalg.lapack.dpotri(factor, lower=True)
        diagonal = np.diag(inverse).copy()
        inverse = np.tril(inverse, -1)
        inverse += inverse.T
        inverse[np.diag_indices(count)] = diagonal

        ones = inverse.sum(axis=1)
        residual = self._values - ones @ self._values / ones.sum()
        weights = inverse @ residual
        variance = max(residual @ weights / count, 1e-300)
        loss = 0.5 * count * np.log(variance) + np.log(np.diag(factor)).sum()
        first, second = self._pairs
        inner = inverse[first, second] - weights[first] * weights[second] / variance
        gradient = np.append(
            self._length_gradient(inner),
            0.5 * noise * (diagonal.sum() - weights @ weights / variance),
        )
        deviation = lengths - self._prior_mean
        gradient[:-1] += deviation / _PRIOR_VARIANCE
        return loss + 0.5 * (deviation**2).sum() / _PRIOR_VARIANCE, gradient


class _RadialLoss(_Loss):
    def _correlate(self, lengths: FloatArray) -> FloatArray:
        if not hasattr(self, "_squares"):
            self._squares = self._distances**2
        self._inverse_squares = np.exp(-2.0 * lengths)
        distance = np.sqrt(self._squares @ self._inverse_squares)
        decay = np.exp(-distance)
        self._slope = (1.0 + distance) * decay / 3.0
        return (1.0 + distance + distance**2 / 3.0) * decay

    def _length_gradient(self, inner: FloatArray) -> FloatArray:
        return (inner * self._slope) @ self._squares * self._inverse_squares


class _ProductLoss(_Loss):
    def _correlate(self, lengths: FloatArray) -> FloatArray:
        scaled = self._distances * np.exp(-lengths)
        squared = scaled**2
        polynomial = 1.0 + scaled + squared / 3.0
        self._correlation = np.exp(-scaled.sum(axis=1)) * polynomial.prod(axis=1)
        self._slopes = squared * (1.0 + scaled) / (3.0 * polynomial)
        return self._correlation

    def _length_gradient(self, inner: FloatArray) -> FloatArray:
        return (inner * self._correlation) @ self._slopes


def _standardization(values: FloatArray) -> tuple[Any, Any]:
    """Return mean and standard deviation; 1 for a column that never changes."""
    mean, spread = values.mean(axis=0), values.std(axis=0)
    constant = spread <= 1e-12 * np.abs(values).max(axis=0)
    return mean, np.where(constant, 1.0, spread)


__all__ = ["MAX_ROWS", "KrigingRegressor"]
