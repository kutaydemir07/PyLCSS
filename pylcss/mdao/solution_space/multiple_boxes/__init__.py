# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Several separate boxes for good regions that one box cannot describe."""

from .results import CommonRanges, MultipleBoxResult, RegionBox
from .solver import MultipleBoxSolver

__all__ = ["CommonRanges", "MultipleBoxResult", "MultipleBoxSolver", "RegionBox"]
