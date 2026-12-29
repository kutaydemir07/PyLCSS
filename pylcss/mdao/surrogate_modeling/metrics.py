# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Error measures and checks of arrays for all kinds of models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import mean_squared_error, r2_score

from .contracts import FloatArray, Metrics

# Below this R², a surrogate explains too little to replace the function it
# was trained on.
MINIMUM_USABLE_R2 = 0.8


def as_feature_matrix(values: ArrayLike, *, name: str = "X") -> FloatArray:
    """Return a finite ``(samples, features)`` float array."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array; received shape {array.shape}.")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample and one feature.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def as_target_matrix(values: ArrayLike, *, name: str = "y") -> FloatArray:
    """Return a finite ``(samples, outputs)`` float array."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be one- or two-dimensional; received shape {array.shape}."
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample and one output.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def validate_training_data(
    X: ArrayLike,
    y: ArrayLike,
    *,
    minimum_samples: int = 2,
) -> tuple[FloatArray, FloatArray]:
    """Validate and normalize a supervised regression data set."""
    features = as_feature_matrix(X)
    targets = as_target_matrix(y)
    if features.shape[0] != targets.shape[0]:
        raise ValueError(
            "X and y must have the same number of samples; "
            f"received {features.shape[0]} and {targets.shape[0]}."
        )
    if features.shape[0] < minimum_samples:
        raise ValueError(
            f"At least {minimum_samples} samples are required; "
            f"received {features.shape[0]}."
        )
    return features, targets


def split_test_rows(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> tuple[FloatArray, FloatArray, tuple[FloatArray, FloatArray] | None]:
    """Return the training rows, and the test rows or None if there are none."""
    features, targets = validate_training_data(X, y)
    sizes = [0 if rows is None else np.size(rows) for rows in (X_test, y_test)]
    if not any(sizes):
        return features, targets, None
    if not all(sizes):
        raise ValueError("X_test and y_test must both be empty or both contain rows.")
    test_X, test_y = validate_training_data(X_test, y_test, minimum_samples=1)
    if test_X.shape[1] != features.shape[1]:
        raise ValueError("Training and test feature counts differ.")
    if test_y.shape[1] != targets.shape[1]:
        raise ValueError("Training and test output counts differ.")
    return features, targets, (test_X, test_y)


def evaluate_predictions(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    std: ArrayLike | None = None,
    *,
    max_samples: int = 500,
    output_names: Sequence[str] = (),
) -> Metrics:
    """Score the predictions of each output; arrays of different shape are an error.

    The first ``max_samples`` rows are kept for display, together with their
    standard deviations if the model knows them.
    """
    if max_samples < 0:
        raise ValueError("max_samples must be non-negative.")

    actual = as_target_matrix(y_true, name="y_true")
    predicted = as_target_matrix(y_pred, name="y_pred")
    if actual.shape != predicted.shape:
        raise ValueError(
            "y_true and y_pred must have identical shapes; "
            f"received {actual.shape} and {predicted.shape}."
        )
    names = output_labels(output_names, actual.shape[1])

    per_output = [
        {
            "name": name,
            "R2": _r2_of_output(actual[:, index], predicted[:, index]),
            "RMSE": float(
                np.sqrt(mean_squared_error(actual[:, index], predicted[:, index]))
            ),
            "max_error": float(np.abs(actual[:, index] - predicted[:, index]).max()),
        }
        for index, name in enumerate(names)
    ]
    return {
        "per_output": per_output,
        "y_test": actual[:max_samples].tolist(),
        "y_pred": predicted[:max_samples].tolist(),
        "y_std": None
        if std is None or not np.isfinite(std).all()
        else np.reshape(std, actual.shape)[:max_samples].tolist(),
    }


def output_labels(
    names: Sequence[str], count: int, kind: str = "Output"
) -> list[str]:
    """Return the names, or numbered ones when there are none."""
    labels = [str(name) for name in names]
    if not labels:
        labels = [f"{kind} {index + 1}" for index in range(count)]
    if len(labels) != count:
        raise ValueError(f"Expected {count} {kind.lower()} names, got {len(labels)}.")
    return labels


def _r2_of_output(actual: FloatArray, predicted: FloatArray) -> float:
    """R² of one output; an output that never changes counts as right or wrong."""
    size = float(np.abs(actual).max())
    if np.ptp(actual) <= 1e-12 * size:
        worst = float(np.abs(actual - predicted).max())
        return 1.0 if worst <= 1e-6 * size or worst == 0.0 else 0.0
    return float(r2_score(actual, predicted))


def weakest_output(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scores of the output the model predicts worst."""
    return min(metrics["per_output"], key=lambda item: item["R2"])


def prediction_features(X: ArrayLike) -> tuple[FloatArray, bool]:
    """Accept one design or several and remember which it was."""
    features = np.asarray(X, dtype=np.float64)
    single = features.ndim == 1
    if single:
        features = features.reshape(1, -1)
    return as_feature_matrix(features), single


def format_prediction(values: ArrayLike, *, single: bool = False) -> FloatArray:
    """Preserve batch rows, including a one-row single-output prediction."""
    matrix = as_target_matrix(values, name="prediction")
    if single:
        return matrix[0]
    return matrix[:, 0] if matrix.shape[1] == 1 else matrix


def format_uncertainty(values: ArrayLike, *, single: bool = False) -> FloatArray:
    """Shape standard deviations like predictions; NaN means "not available"."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if single:
        return matrix[0]
    return matrix[:, 0] if matrix.shape[1] == 1 else matrix
