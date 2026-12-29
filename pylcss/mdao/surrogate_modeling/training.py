# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Train a surrogate with the method that was chosen."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.util import find_spec
from typing import Any

import numpy as np

from .auto_surrogate import train_automatically
from .contracts import LossCallback, Metrics, ProgressCallback, StopFlag

# Projects store these names.
AUTOMATIC = "Auto Mode"
OWN_ARCHITECTURE = "Your Own Architecture (Deep Learning)"
# Loading PyTorch takes seconds, so it waits until a network is trained or opened.
METHODS = (AUTOMATIC, OWN_ARCHITECTURE) if find_spec("torch") else (AUTOMATIC,)


def train_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    callback: ProgressCallback | None = None,
    stop_flag: StopFlag | None = None,
    loss_callback: LossCallback | None = None,
) -> tuple[Any, Metrics]:
    """Return a surrogate and its accuracy; ``config["model_type"]`` is the method."""
    method = config.get("model_type", AUTOMATIC)
    if method not in METHODS:
        raise ValueError(f"The method {method!r} is not available. PyTorch may be missing.")
    data = X, y, config, X_test, y_test, callback, stop_flag
    if method == AUTOMATIC:
        return train_automatically(*data)
    from .custom_architecture import train_network

    return train_network(*data, loss_callback)


__all__ = ["AUTOMATIC", "METHODS", "OWN_ARCHITECTURE", "train_surrogate"]
