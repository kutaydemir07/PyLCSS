# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Matrices for uniform cubic B-splines that end at their first and last pole."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def _insert_knot(knots: np.ndarray, poles: np.ndarray, position: float) -> tuple[np.ndarray, np.ndarray]:
    """Boehm's knot insertion; *poles* has one pole in each row."""
    span = int(np.searchsorted(knots, position, side="right")) - 1
    result = np.empty((len(poles) + 1, poles.shape[1]))
    result[:span - 2] = poles[:span - 2]
    result[span + 1:] = poles[span:]
    for row in range(span - 2, span + 1):
        share = (position - knots[row]) / (knots[row + 3] - knots[row])
        result[row] = (1.0 - share) * poles[row - 1] + share * poles[row]
    return np.insert(knots, span + 1, position), result


def _with_double_knots(spans: int, positions: range | tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Insert knots until each of the inner *positions* has three."""
    knots = np.concatenate([np.zeros(4), np.arange(1.0, spans), np.full(4, float(spans))])
    poles = np.identity(spans + 3)
    for position in positions:
        if 0 < position < spans:
            for _ in range(2):
                knots, poles = _insert_knot(knots, poles, float(position))
    return knots, poles


@lru_cache(maxsize=None)
def piece_matrix(spans: int, start: int, stop: int) -> np.ndarray:
    """The ``stop - start + 3`` poles of a piece from the ``spans + 3`` poles of the whole curve."""
    knots, poles = _with_double_knots(spans, (start, stop))
    first = int(np.flatnonzero(knots == start)[-1]) - 3
    last = int(np.flatnonzero(knots == stop)[0]) - 1
    return poles[first:last + 1]


@lru_cache(maxsize=None)
def ring_piece_matrix(spans: int) -> np.ndarray:
    """The ``spans + 3`` poles of a piece of a closed curve from the poles of the closed curve.

    The first of these poles is the one before the start of the piece.
    """
    # With three more spans on each side, the ends of the curve do not change the piece.
    return piece_matrix(spans + 6, 3, spans + 3)[:, 3:spans + 6]


@lru_cache(maxsize=None)
def bezier_matrix(spans: int) -> np.ndarray:
    """The ``3 * spans + 1`` Bezier points of the curve from its poles."""
    return _with_double_knots(spans, range(1, spans))[1]
