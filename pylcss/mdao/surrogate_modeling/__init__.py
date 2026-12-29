# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Surrogates of slow functions: samples, training and accuracy."""

from .adaptive_sampling import AdaptiveSamplingConfig, train_adaptively
from .auto_surrogate import AutoSurrogateModel
from .block_sampling import BlockSampling, RunOptions
from .training import AUTOMATIC, METHODS, OWN_ARCHITECTURE, train_surrogate

__all__ = [
    "AUTOMATIC",
    "METHODS",
    "OWN_ARCHITECTURE",
    "AdaptiveSamplingConfig",
    "AutoSurrogateModel",
    "BlockSampling",
    "RunOptions",
    "train_adaptively",
    "train_surrogate",
]
