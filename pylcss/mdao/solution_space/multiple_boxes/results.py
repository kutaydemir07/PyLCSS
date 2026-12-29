# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Results of a search for several boxes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..contracts import FloatArray, SolveSummary


@dataclass
class RegionBox:
    """One verified box; boxes with equal ``region`` are connected by good designs."""

    index: int
    bounds: FloatArray  # one row per model input
    good_share: float  # lower bound at ``confidence``
    confidence: float
    checks: int  # independent designs in the final test
    volume: float  # share of the design space
    region: int = 0

    @property
    def label(self) -> str:
        return f"Box {self.index + 1}"


@dataclass
class CommonRanges:
    """Boxes that share the ranges of the ``common`` variables.

    The ``separating`` variables tell the boxes apart. ``note`` says what limits this
    result, for the user.
    """

    boxes: list[RegionBox] = field(default_factory=list)
    common: list[int] = field(default_factory=list)
    separating: list[int] = field(default_factory=list)
    note: str = ""


@dataclass
class MultipleBoxResult:
    boxes: list[RegionBox]
    common_ranges: Optional[CommonRanges]  # with two boxes or more
    region_count: int
    total_volume: float  # without counting overlap twice
    elapsed: float  # seconds
    summary: SolveSummary


__all__ = ["CommonRanges", "MultipleBoxResult", "RegionBox"]
