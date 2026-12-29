# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Models inside surrogate files of earlier versions; they can only predict.

Such files name these classes, so names and attributes must stay as they are.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .contracts import FloatArray
from .metrics import as_target_matrix


class _EarlierRegressor:
    """A model that knows its mean, but not its uncertainty."""

    def predict(self, X: FloatArray, return_std: bool = False) -> Any:
        if not return_std:
            return self._mean(X)
        mean, std = self._mean_and_std(X)
        return mean, std

    def _mean(self, X: FloatArray) -> FloatArray:
        raise NotImplementedError

    def _mean_and_std(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        mean = self._mean(X)
        return mean, np.full_like(mean, np.nan)


class MdaoKrigingRegressor(_EarlierRegressor):
    def _mean(self, X: FloatArray) -> FloatArray:
        mean = self.gp_.predict(self.scaler_x.transform(X))
        return self.scaler_y.inverse_transform(as_target_matrix(mean))

    def _mean_and_std(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        mean, std = self.gp_.predict(self.scaler_x.transform(X), return_std=True)
        return (
            self.scaler_y.inverse_transform(as_target_matrix(mean)),
            as_target_matrix(std) * self.scaler_y.scale_,
        )


class MdaoKPLSRegressor(_EarlierRegressor):
    def _mean(self, X: FloatArray) -> FloatArray:
        return self.kriging_.predict(self._projected(X))

    def _mean_and_std(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        return self.kriging_.predict(self._projected(X), return_std=True)

    def _projected(self, X: FloatArray) -> FloatArray:
        return self.pls_.transform(self.scaler_x.transform(X))


class MdaoRBFRegressor(_EarlierRegressor):
    def _mean(self, X: FloatArray) -> FloatArray:
        return self.scaler_y.inverse_transform(self.rbf_(self.scaler_x.transform(X)))


class MdaoPolynomialRegressor(_EarlierRegressor):
    def _mean(self, X: FloatArray) -> FloatArray:
        return as_target_matrix(self.pipe_.predict(X))


class MdaoSVRRegressor(MdaoPolynomialRegressor):
    pass


class MdaoEnsembleOfSurrogates(_EarlierRegressor):
    def _mean(self, X: FloatArray) -> FloatArray:
        means = [as_target_matrix(model.predict(X)) for _name, model in self.models]
        return np.tensordot(self.weights_, means, axes=1)

    def _mean_and_std(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        members = [model.predict(X, return_std=True) for _name, model in self.models]
        means, stds = (np.stack(part) for part in zip(*members))
        mean = np.tensordot(self.weights_, means, axes=1)
        # Members without an uncertainty of their own are taken to be as uncertain
        # as the others.
        weights = self.weights_[:, None, None] * np.isfinite(stds)
        with np.errstate(invalid="ignore"):
            within = (weights * np.nan_to_num(stds) ** 2).sum(axis=0) / weights.sum(0)
        spread = np.tensordot(self.weights_, (means - mean) ** 2, axes=1)
        return mean, np.sqrt(within + spread)
