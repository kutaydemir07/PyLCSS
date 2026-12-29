# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""SLSQP from several starting points."""

from __future__ import annotations

from typing import Final

import numpy as np

from ..evaluator import Designs, Evaluator
from ..models import FloatArray
from ..settings import Settings
from .local import LocalSearch
from .outcome import LIMIT_REACHED, NOTHING_FEASIBLE, Outcome, all_failed

# Relative difference of the objective up to which two starts found the same optimum.
_SAME_OPTIMUM: Final = 1e-3


def run_multi_start(evaluator: Evaluator, start: FloatArray, settings: Settings) -> Outcome:
    """Start at ``start`` and at points of a Latin hypercube, and keep the best optimum."""
    samples = evaluator.space.sample(settings.ms_n_starts - 1, settings.seed)
    search = LocalSearch(evaluator, settings)
    outcomes = [search.run(start)]
    for x in samples:
        if evaluator.remaining <= 0:
            break
        outcomes.append(search.run(x))
    found = [item for item in outcomes if item.design is not None and item.design.valid[0]]
    if not found:
        return all_failed(evaluator.error)

    designs = Designs.join([item.design for item in found])
    row = evaluator.best_row(designs)
    best = found[row]
    violation = evaluator.excess(designs.violation)
    difference = np.abs(designs.objective - designs.objective[row])
    close = difference <= _SAME_OPTIMUM * evaluator.objective_size(best.design)
    same = int((close & (violation == violation[row])).sum())
    messages = [best.message, f"{same} of {len(outcomes)} starts led to this optimum."]
    if violation[row]:
        messages = [NOTHING_FEASIBLE]
    if evaluator.remaining <= 0 and LIMIT_REACHED not in best.message:
        messages.append(LIMIT_REACHED)
    return Outcome(best.design, " ".join(filter(None, messages)), best.converged, best.completed)


__all__ = ["run_multi_start"]
