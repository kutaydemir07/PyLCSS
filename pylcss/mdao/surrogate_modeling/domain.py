# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Remember what a surrogate was trained on and notice use outside of it."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .contracts import FloatArray

logger = logging.getLogger(__name__)

# Samples rarely touch the edges of the sampled range, so the design space ends
# slightly outside of the data. Only points well beyond that are reported.
_MARGIN = 0.1


class TrainingDomain:
    """Names and ranges of the data behind one trained surrogate."""

    def __init__(
        self,
        features: FloatArray,
        input_names: Sequence[str] = (),
        output_names: Sequence[str] = (),
    ) -> None:
        self.lower = features.min(axis=0)
        self.upper = features.max(axis=0)
        self.input_names = tuple(input_names)
        self.output_names = tuple(output_names)
        self._warned = False

    @classmethod
    def from_config(
        cls, features: FloatArray, config: Mapping[str, Any]
    ) -> TrainingDomain:
        """Describe training rows, with port names if the caller supplied them."""
        return cls(
            features, config.get("input_names", ()), config.get("output_names", ())
        )

    def ranges(self) -> list[tuple[str, float, float]]:
        """Return the name and the trained range of every input."""
        return [(self._label(index), float(self.lower[index]), float(self.upper[index]))
                for index in range(len(self.lower))]

    def outside(self, features: FloatArray) -> np.ndarray:
        """Return which values lie clearly outside the training range."""
        span = self.upper - self.lower
        margin = np.where(span > 0, _MARGIN * span, 1e-6 * np.abs(self.lower))
        return (features < self.lower - margin) | (features > self.upper + margin)

    def check(self, features: FloatArray) -> None:
        """Warn the first time a prediction is requested far from the data."""
        if self._warned:
            return
        outside = self.outside(features)
        if not outside.any():
            return
        self._warned = True
        row, column = np.argwhere(outside)[0]
        logger.warning(
            "A surrogate is used outside the range of its training data: %s = %.4g, trained "
            "for %.4g to %.4g. Its results there are not reliable. Narrow the design ranges or "
            "train the surrogate on a wider range.",
            self._label(column),
            features[row, column],
            self.lower[column],
            self.upper[column],
        )

    def require_ports(
        self, input_names: Sequence[str], output_names: Sequence[str]
    ) -> None:
        """Raise when a block's ports are not the ones the model was trained for."""
        for kind, trained, ports in (
            ("inputs", self.input_names, tuple(input_names)),
            ("outputs", self.output_names, tuple(output_names)),
        ):
            if trained and trained != ports:
                raise ValueError(
                    f"The surrogate was trained for the {kind} "
                    f"{', '.join(trained)}, but the block has {', '.join(ports)}. "
                    "Train it again for this block."
                )

    def _label(self, index: int) -> str:
        if self.input_names:
            return self.input_names[index]
        return f"input {index + 1}"

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_warned": False}


__all__ = ["TrainingDomain"]
