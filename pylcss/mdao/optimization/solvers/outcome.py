# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a solver says about its search."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..evaluator import Designs
from ..models import FloatArray

LIMIT_REACHED = (
    "The maximum number of evaluations was reached. Increase it, or run again from the last result."
)
NOTHING_FEASIBLE = (
    "No design meets all constraints. The one shown violates them least. Relax a limit, or widen "
    "the ranges."
)


@dataclass(frozen=True)
class Outcome:
    """``design`` is the one to show. ``converged``: SLSQP found no better one nearby.
    ``completed``: the search was carried out as planned."""

    design: Designs | None
    message: str
    converged: bool = False
    completed: bool = False


@dataclass(frozen=True)
class ParetoOutcome(Outcome):
    """``distances`` are those of the designs of the front to its ideal point."""

    front: Designs | None = None
    distances: FloatArray = field(default_factory=lambda: np.empty(0))


def all_failed(error: str) -> Outcome:
    """No design could be evaluated at all."""
    return Outcome(
        None,
        f"The model failed for every design. {error.rstrip('. ')}. "
        "Check the model, or narrow the ranges of the variables.",
    )


__all__ = ["LIMIT_REACHED", "NOTHING_FEASIBLE", "Outcome", "ParetoOutcome", "all_failed"]
