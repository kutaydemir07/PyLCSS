# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a result is worth, in one sentence for the user."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .box_optimization import OptimizedBox, variables_with_width
from .box_test import Requirement
from .contracts import EvaluatableProblem, FloatArray, SolveSummary
from .design_space import DesignSpace

_CANCELLED = "The computation was stopped."


def cancelled(seed: int, evaluations: int) -> SolveSummary:
    return SolveSummary("cancelled", _CANCELLED, evaluations=evaluations, seed=seed)


def describe_box(
    problem: EvaluatableProblem,
    space: DesignSpace,
    result: OptimizedBox,
    requirement: Requirement,
    max_evaluations: Optional[int],
    *,
    evaluations: int,
    seed: int,
) -> SolveSummary:
    """Describe a computed box by its final test."""
    test = result.test
    target = f"{100.0 * requirement.good_share:g}%"
    tested = f"{test.good} of {test.count} tested designs are good" if test else ""
    narrow = np.flatnonzero(space.free)[~variables_with_width(result.box)]
    if narrow.size:
        names = ", ".join(_name(problem, "design_variables", i) for i in narrow)
        status = "degenerate"
        message = (
            f"There are good designs, but {names} can hardly vary. Relax the requirements that "
            "link these variables."
        )
    elif result.is_verified:
        status = "verified"
        message = (
            f"At least {target} of the designs in the box are good "
            f"({100.0 * requirement.confidence:g}% confidence, {tested})."
        )
    elif result.limit_reached:
        status = "unverified"
        message = (
            f"The limit of {max_evaluations} evaluations was reached before the box was "
            "confirmed. Allow more evaluations."
        )
    else:
        status = "unverified"
        message = (
            f"The box probably has less than {target} good designs ({tested}). Relax the "
            "requirements."
        )
    return SolveSummary(
        status=status,
        message=message,
        good_fraction=test.good / test.count if test else float("nan"),
        good_fraction_lower_bound=test.lower_bound if test else float("nan"),
        confidence=requirement.confidence,
        target_good_fraction=requirement.good_share,
        sample_count=test.count if test else 0,
        evaluations=evaluations,
        seed=seed,
        degenerate_variables=tuple(int(row) for row in narrow),
    )


def nothing_found(
    problem: EvaluatableProblem,
    screened_outputs: FloatArray,
    missed_output: Optional[int],
    reached_limit: Optional[int],
    *,
    evaluations: int,
    seed: int,
) -> SolveSummary:
    """Say why there is no box."""
    usable = np.all(np.isfinite(screened_outputs), axis=0)
    if not usable.any():
        message = (
            f"The model gave no usable results for any of {usable.size} designs. Check the "
            "model and the design ranges."
        )
    elif reached_limit is not None or missed_output is None:
        message = (
            f"The limit of {reached_limit} evaluations was reached before a good design was "
            "found. Allow more evaluations."
        )
    else:
        name = _name(problem, "quantities_of_interest", missed_output)
        message = (
            f"No design that meets all requirements was found in {evaluations} evaluations. "
            f"The closest one misses the limit of {name}. Relax this limit or widen the "
            "design ranges."
        )
    return SolveSummary("not_found", message, evaluations=evaluations, seed=seed)


def _name(problem: EvaluatableProblem, attribute: str, index: int) -> str:
    items = getattr(problem, attribute, ())
    if index < len(items):
        return str(items[index]["name"])
    return f"{'variable' if attribute == 'design_variables' else 'output'} {index + 1}"


__all__ = ["cancelled", "describe_box", "nothing_found"]
