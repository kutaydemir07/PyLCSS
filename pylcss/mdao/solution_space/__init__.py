# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Box-shaped solution spaces.

``single_box``, ``multiple_boxes`` and ``product_family`` hold the solvers. This package
does not use Qt; the page is in ``pylcss.mdao.user_interface.solution_space``.
"""

from .box_test import Requirement
from .contracts import SolveSummary
from .limits import Limits
from .multiple_boxes import MultipleBoxResult, MultipleBoxSolver
from .product_family import FamilyResult, ProductFamilySolver
from .single_box import SolutionSpaceSolver

__all__ = [
    "FamilyResult",
    "Limits",
    "MultipleBoxResult",
    "MultipleBoxSolver",
    "ProductFamilySolver",
    "Requirement",
    "SolutionSpaceSolver",
    "SolveSummary",
]
