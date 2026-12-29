# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Types of the surrogate training."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
ProgressCallback: TypeAlias = Callable[[int, str], None]
StopFlag: TypeAlias = Callable[[], bool]
LossCallback: TypeAlias = Callable[[dict[str, float | int]], None]
Metrics: TypeAlias = dict[str, Any]
# The rows to fit and the rows to predict, once for each fold of a cross-validation.
Folds: TypeAlias = list[tuple[NDArray[np.intp], NDArray[np.intp]]]
