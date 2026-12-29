# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The method Automatic: find the best model for every output and say how good it is."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .contracts import FloatArray, Metrics, ProgressCallback, StopFlag
from .domain import TrainingDomain
from .metrics import (
    as_target_matrix,
    evaluate_predictions,
    format_prediction,
    format_uncertainty,
    output_labels,
    prediction_features,
    split_test_rows,
    weakest_output,
)
from .output_model import (
    OutputModel,
    Search,
    cross_validation_folds,
    find_output_model,
)

_MIN_SAMPLES = 3
# A few more samples can change which model is best only if there are not many yet.
_SEARCHED_SAMPLES = 300
_SAME_DESIGN = 1e-6  # relative to the range of an input


class AutoSurrogateModel:
    """One model per output, together with the samples they were fitted to."""

    # Files of earlier versions may lack each of these.
    domain: TrainingDomain | None = None
    r2: float | None = None  # of the output that is predicted worst
    metrics: Metrics | None = None

    def __init__(
        self,
        outputs: Sequence[OutputModel],
        X: FloatArray,
        y: FloatArray,
        domain: TrainingDomain,
    ) -> None:
        self.outputs = list(outputs)
        self.X = X
        self.y = y
        self.domain = domain

    def rate(self, metrics: Metrics) -> None:
        """Keep the scores that belong to this model."""
        self.metrics = metrics
        self.r2 = weakest_output(metrics)["R2"]

    def predict(self, X: np.ndarray, return_std: bool = False) -> Any:
        """Predict one design or a batch, on request with standard deviations."""
        features, single = prediction_features(X)
        if self.domain is not None:
            self.domain.check(features)
        if not return_std:
            return format_prediction(self._means(features), single=single)
        mean, std = self._means_and_stds(features)
        return format_prediction(mean, single=single), format_uncertainty(
            std, single=single
        )

    def _means(self, features: FloatArray) -> FloatArray:
        return np.column_stack([model.predict(features) for model in self.outputs])

    def _means_and_stds(self, features: FloatArray) -> tuple[FloatArray, FloatArray]:
        parts = [model.predict(features, return_std=True) for model in self.outputs]
        means, stds = zip(*parts)
        return np.column_stack(means), np.column_stack(stds)

    def with_samples(self, X: FloatArray, y: FloatArray) -> AutoSurrogateModel:
        """Return a surrogate that has learned these samples as well.

        Designs that it knows already are left out; it returns itself without others.
        """
        span = np.maximum(np.ptp(self.X, axis=0), np.finfo(float).tiny)
        new = [not (abs(self.X - x) <= _SAME_DESIGN * span).all(axis=1).any() for x in X]
        if not any(new):
            return self
        X, y = np.vstack([self.X, X[new]]), np.vstack([self.y, y[new]])
        names = {
            "input_names": self.domain.input_names,
            "output_names": self.domain.output_names,
        }
        if len(X) <= _SEARCHED_SAMPLES:
            return train_automatically(X, y, names)[0]
        outputs = [
            model.tuned_copy().fit(X, y[:, index])
            for index, model in enumerate(self.outputs)
        ]
        model = AutoSurrogateModel(outputs, X, y, TrainingDomain.from_config(X, names))
        folds = cross_validation_folds(X)
        left_out = [part.left_out(X, y[:, i], folds) for i, part in enumerate(outputs)]
        metrics = evaluate_predictions(
            y, np.column_stack(left_out), output_names=names["output_names"]
        )
        model.rate(
            {
                **metrics,
                "evaluation_source": "cross-validation",
                "evaluation_samples": len(X),
            }
        )
        return model

    def __setstate__(self, state: dict[str, Any]) -> None:
        earlier = state.get("champion_model")
        if earlier is not None:  # one model for all outputs, and no samples
            self.__class__ = _EarlierModel
            state = {"champion_model": earlier, "domain": state.get("domain")}
        self.__dict__.update(state)


class _EarlierModel(AutoSurrogateModel):
    """A model from a file that was written before outputs had their own models."""

    def _means(self, features: FloatArray) -> FloatArray:
        return as_target_matrix(self.champion_model.predict(features))

    with_samples = None  # its samples were not stored

    def _means_and_stds(self, features: FloatArray) -> tuple[FloatArray, FloatArray]:
        mean, std = self.champion_model.predict(features, return_std=True)
        return as_target_matrix(mean), np.reshape(std, (len(features), -1))


def train_automatically(
    X: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    callback: ProgressCallback | None = None,
    stop_flag: StopFlag | None = None,
) -> tuple[AutoSurrogateModel, Metrics]:
    """Compare models by cross-validation, separately for every output.

    The scores come from separate test samples if there are any, and otherwise
    from the cross-validation. Either way the model learns from all of ``X``.
    """
    X, y, test = split_test_rows(X, y, X_test, y_test)
    if len(X) < _MIN_SAMPLES:
        raise ValueError(
            f"Training needs at least {_MIN_SAMPLES} samples, but there are {len(X)}. "
            "Add samples or load more data."
        )
    names = output_labels(config.get("output_names", ()), y.shape[1])

    def search(index: int) -> Search:
        def report(kind: str) -> None:
            if stop_flag and stop_flag():
                raise RuntimeError("The training was stopped.")
            if callback:
                callback(100 * index // len(names), f"{names[index]}: {kind}")

        return find_output_model(X, y[:, index], report=report)

    searches = [search(index) for index in range(len(names))]
    model = AutoSurrogateModel(
        [found.tried[0].model for found in searches],
        X,
        y,
        TrainingDomain.from_config(X, config),
    )
    if test is None:
        actual, source = y, "cross-validation"
        predicted = np.column_stack([found.left_out for found in searches])
        std = np.column_stack([found.left_out_std for found in searches])
    else:
        (features, actual), source = test, "holdout"
        predicted, std = model._means_and_stds(features)
    metrics = evaluate_predictions(actual, predicted, std, output_names=names)
    inputs = output_labels(config.get("input_names", ()), X.shape[1], "Input")
    for item, chosen in zip(metrics["per_output"], model.outputs):
        item["model"] = chosen.kind
        item["logarithmic"] = chosen.logarithmic
        item["inputs"] = [inputs[index] for index in chosen.inputs]
    metrics.update(
        {
            "leaderboard": [
                {
                    "output": name,
                    "model": candidate.model.kind,
                    "logarithmic": candidate.model.logarithmic,
                    "inputs": [inputs[i] for i in candidate.model.inputs],
                    "rmse": candidate.error,
                    "used": candidate is found.tried[0],
                }
                for name, found in zip(names, searches)
                for candidate in found.tried
            ],
            "evaluation_source": source,
            "evaluation_samples": len(actual),
        }
    )
    model.rate(metrics)
    return model, metrics


__all__ = ["AutoSurrogateModel", "train_automatically"]
