# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solve blocks that depend on each other in a loop.

A loop is cut at one or a few values. One pass through its blocks turns a guess for
these values into new ones, and the loop is solved when both agree. The next guess
comes from the secant method (see :mod:`.loop_one_value`) or, for several values, from
a quasi-Newton method (see :mod:`.loop_several_values`). Both need few passes and also
converge for loops in which plain fixed-point iteration oscillates and diverges.

Not every pair of equal values is a design. In ``mass = 10 + 1.2 * mass`` each pass
adds more mass than the last one, so there is no such product, although the equation
holds at -50. A step therefore never goes against the direction in which the loop
itself moves, and a loop that strengthens itself without end counts as unsolved.

Every design starts from the same guess. Its result therefore does not depend on
the designs that were calculated before it, and arrays give the same results as
single designs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pylcss.mdao.array_run import current_run, failure_text

from .loop_one_value import ManyDesigns, OneDesign
from .loop_search import LoopError, OnePass
from .loop_several_values import SeveralValues

__all__ = ["DEFAULT_START", "LoopError", "solve_loop"]

DEFAULT_START = 1.0


def solve_loop(
    one_pass: OnePass,
    starts: Sequence[float],
    label: str,
    inputs: Sequence[Any] = (),
) -> Any:
    """Return what ``one_pass`` calculates once its values agree with the guess.

    ``one_pass`` takes one guess per entry of ``starts`` and returns the new values
    and anything else the caller needs. If one of ``inputs`` is an array, its entries
    are designs that are solved side by side, and those that cannot be solved are
    noted in the array run; a single one raises :class:`LoopError`.
    """
    sizes = [np.size(value) for value in inputs if np.ndim(value) == 1]
    designs = sizes[0] if sizes else None
    if len(starts) > 1:
        search = SeveralValues(one_pass, starts, designs)
    elif designs is None:
        search = OneDesign(one_pass, starts[0])
    else:
        search = ManyDesigns(one_pass, starts, designs)
    search.run()
    errors = {
        design: LoopError(f"The loop {label} {reason}")
        for design, reason in sorted(search.unsolved.items())
    }
    if errors:
        run = current_run()
        if designs is None or run is None:
            raise next(iter(errors.values())) from search.error
        run.note_failures({design: failure_text(error) for design, error in errors.items()})
    return search.result
