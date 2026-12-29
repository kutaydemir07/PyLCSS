# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Supports and loads, each applied to a selection."""

from .base import AXIS_DIRECTIONS, ConditionSettings, geometries_of
from .loads import (
    BODY_LOAD_TYPES,
    FACE_ONLY_LOAD_TYPES,
    FORCE_DIRECTIONS,
    LOAD_KINDS,
    LOAD_TYPES,
    LoadSettings,
)
from .supports import (
    CRASH_SUPPORT_LABELS,
    CRASH_SUPPORT_TYPES,
    FEA_SUPPORT_TYPES,
    LOCAL_FRAME_SUPPORT_TYPES,
    SUPPORT_DEFAULT_NAMES,
    SUPPORT_LABELS,
    SUPPORT_TYPES,
    TOPOPT_SUPPORT_TYPES,
    SupportSettings,
)

__all__ = [
    "AXIS_DIRECTIONS",
    "BODY_LOAD_TYPES",
    "CRASH_SUPPORT_LABELS",
    "CRASH_SUPPORT_TYPES",
    "FACE_ONLY_LOAD_TYPES",
    "FEA_SUPPORT_TYPES",
    "FORCE_DIRECTIONS",
    "LOAD_KINDS",
    "LOAD_TYPES",
    "LOCAL_FRAME_SUPPORT_TYPES",
    "SUPPORT_DEFAULT_NAMES",
    "SUPPORT_LABELS",
    "SUPPORT_TYPES",
    "TOPOPT_SUPPORT_TYPES",
    "ConditionSettings",
    "LoadSettings",
    "SupportSettings",
    "geometries_of",
]
