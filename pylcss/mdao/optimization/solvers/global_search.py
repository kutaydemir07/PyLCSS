# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Search of the whole design space with L-SHADE, refined by local searches."""

from __future__ import annotations

from typing import Final

import numpy as np

from pylcss.mdao.numerics import minimize_lshade

from ..evaluator import Evaluator, LimitReached
from ..models import FloatArray
from ..settings import Settings
from .local import LocalSearch
from .outcome import NOTHING_FEASIBLE, Outcome, all_failed

# Part of the evaluations that L-SHADE gets. The local searches usually need less than the rest.
_GLOBAL_SHARE: Final = 0.8


class _NothingWorks(Exception):
    pass


def run_global(evaluator: Evaluator, start: FloatArray, settings: Settings) -> Outcome:
    """Differential evolution finds the region of the optimum, a local search the optimum."""

    def judged(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        designs = evaluator.evaluate(x)
        if evaluator.best is None:
            raise _NothingWorks  # a whole generation without one valid design
        evaluator.report(evaluator.best)
        return designs.objective, evaluator.excess(designs.violation)

    budget = max(1, int(_GLOBAL_SHARE * evaluator.remaining))
    rng = np.random.default_rng(settings.seed)
    try:
        minimize_lshade(judged, evaluator.space.dimension, budget, rng, start=start)
    except _NothingWorks:
        return all_failed(evaluator.error)
    converged = _refine(evaluator, settings)
    if not evaluator.feasible:
        message = NOTHING_FEASIBLE
    elif not converged:
        message = (
            "The local search from the best design of L-SHADE did not converge, so there may be a "
            "slightly better one."
        )
    else:
        message = ""
    return Outcome(evaluator.best, message, converged, completed=True)


def _refine(evaluator: Evaluator, settings: Settings) -> bool:
    """Improve the best design; returns whether nothing better is nearby.

    SLSQP moves the variables without a step. Those with a step then move to a neighboring
    value, each followed by SLSQP, until none of these moves helps.
    """
    search = LocalSearch(evaluator, settings)
    converged = search.run(evaluator.best.x[0]).converged
    improved = not evaluator.space.continuous.all()
    try:
        while improved:
            best, improved = evaluator.best, False
            neighbors = evaluator.evaluate(evaluator.space.neighbors(best.x[0]))
            neighbors = neighbors[neighbors.valid]
            order = np.lexsort((neighbors.objective, evaluator.excess(neighbors.violation)))
            for x in neighbors.x[order]:
                outcome = search.run(x)
                if improved := search.gained(best, evaluator.best):
                    converged = outcome.converged
                    break
    except LimitReached:
        return False
    return converged and evaluator.remaining > 0


__all__ = ["run_global"]
