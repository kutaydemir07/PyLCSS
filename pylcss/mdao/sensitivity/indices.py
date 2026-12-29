# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Sobol indices and their confidence intervals from the outputs of a Saltelli design.

S1 and ST are the estimators of Azzini, Mara and Rosati (2020, arXiv:2006.08232), which use
all runs of the design. S2 is the estimator of Saltelli (2002,
doi:10.1016/S0010-4655(02)00280-1), averaged over the two ways to combine a pair.

A Sobol sequence is much more accurate than independent random samples, so a bootstrap over
single base samples gives intervals that are far too wide. Every eighth of the sequence is
a balanced sequence itself. The intervals follow from the spread between these eighths with
Student's t distribution, as L'Ecuyer et al. (2023) recommend for randomized sequences.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from .design import FloatArray

__all__ = ["Indices", "sobol_indices"]

_PARTS = 8
_CONFIDENCE = 0.95


@dataclass(frozen=True)
class Indices:
    """Sobol indices and half the widths of their 95 % confidence intervals."""

    first: FloatArray
    total: FloatArray
    first_spread: FloatArray
    total_spread: FloatArray
    second: FloatArray  # symmetric, with NaN on the diagonal
    second_spread: FloatArray


def sobol_indices(outputs: FloatArray, inputs: int) -> Indices:
    """Estimate the indices of one output, given as ``(base sample, column)``.

    A failed run is NaN. It only removes its base sample from the indices that need it.
    """
    # Centered and scaled, so that no unit or offset costs digits.
    outputs = outputs - np.nanmean(outputs[:, :2])
    outputs = outputs / np.nanmax(np.abs(outputs))
    a, b = outputs[:, :1], outputs[:, 1:2]
    ab, ba = outputs[:, 2:2 + inputs], outputs[:, 2 + inputs:]
    terms = [2.0 * (ba - b) * (a - ab), (ba - b) ** 2 + (a - ab) ** 2, (a - b) ** 2 + (ba - ab) ** 2]
    (first, total), (first_spread, total_spread) = _with_spread(_first_and_total, _part_sums(terms))
    second, second_spread = _with_spread(_second_order, _pair_sums(a, b, ab, ba))
    return Indices(first, total, first_spread, total_spread, second, second_spread)


def _parts(rows: int) -> list[slice]:
    edges = np.arange(_PARTS + 1) * rows // _PARTS
    return [slice(start, stop) for start, stop in zip(edges, edges[1:])]


def _part_sums(terms: list[FloatArray]) -> FloatArray:
    """Sums over the rows without a failed run as ``(part, term, input)``."""
    table = np.stack(terms)
    table = np.where(np.isfinite(table).all(axis=0), table, 0.0)
    return np.stack([table[:, part].sum(axis=1) for part in _parts(table.shape[1])])


def _pair_sums(a: FloatArray, b: FloatArray, ab: FloatArray, ba: FloatArray) -> FloatArray:
    """Sums for every two inputs as ``(part, term, input, input)``; the last term counts the rows."""
    usable = np.isfinite(a) & np.isfinite(b) & np.isfinite(ab) & np.isfinite(ba)
    weight = usable.astype(float)
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    ab, ba = np.where(usable, ab, 0.0), np.where(usable, ba, 0.0)
    products = [b * ab + a * ba, weight * (a * b), weight * 0.5 * (a**2 + b**2), weight * 0.5 * (a + b), weight]
    return np.stack([
        np.stack([ba[part].T @ ab[part], *(item[part].T @ weight[part] for item in products)])
        for part in _parts(len(a))
    ])


def _first_and_total(sums: FloatArray) -> FloatArray:
    first, total, variance = np.moveaxis(sums, -2, 0)
    return np.stack([first, total]) / variance


def _second_order(sums: FloatArray) -> FloatArray:
    crossed, single, offset, square, mean, rows = np.moveaxis(sums, -3, 0)
    variance = square / rows - (mean / rows) ** 2
    both_ways = 0.5 * (crossed - single + np.swapaxes(crossed - single, -1, -2))
    second = (both_ways + offset) / rows / variance
    count = second.shape[-1]
    second[..., range(count), range(count)] = np.nan
    return second


def _with_spread(statistic: Callable[[FloatArray], FloatArray], sums: FloatArray) -> tuple[FloatArray, FloatArray]:
    """A statistic of all rows, and half its interval from leaving out one part at a time."""
    total = sums.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = statistic(total)
        without = np.stack([statistic(total - part) for part in sums])
    deviation = np.sqrt((_PARTS - 1) / _PARTS * np.sum((without - without.mean(axis=0)) ** 2, axis=0))
    return estimate, student_t.ppf(0.5 + _CONFIDENCE / 2.0, _PARTS - 1) * deviation
