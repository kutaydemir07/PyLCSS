# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""How an output changes over the range of each input, from the runs of the Sobol indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import FloatArray, SaltelliDesign

__all__ = ["MainEffects", "main_effects"]

# In half, quarter, eighth... of the range of an input, a Sobol sequence still fills the other
# inputs evenly. With 16 bins the error of the means is about half of that with 20.
_BINS = 16
_FEW_BINS = 8  # for less than 256 base samples
_BAND = (0.1, 0.9)
_NO_EFFECT = 0.001  # total-order index
_ONE_WAY = 0.9


@dataclass(frozen=True)
class MainEffects:
    """The mean of an output over the value of each input, all as ``(input, bin)``.

    An input with few allowed values has one bin for each, and NaN after them. ``low`` and
    ``high`` hold 80 % of the outputs in the bin. ``trends`` says for each input what
    the output does while only this input increases: ``rising``, ``falling``, ``mixed`` or ``flat``.
    """

    positions: FloatArray
    mean: FloatArray
    low: FloatArray
    high: FloatArray
    trends: list[str]


def main_effects(design: SaltelliDesign, outputs: FloatArray) -> MainEffects:
    """The effects of all inputs on one output, given as ``(base sample, column)``."""
    rows, count = len(outputs), len(design.inputs)
    bins = _BINS if rows >= 256 else _FEW_BINS
    curves = np.full((4, count, bins), np.nan)
    trends = []
    variance = np.nanvar(outputs[:, :2])
    for index, item in enumerate(design.inputs):
        a, b = (part[:rows] for part in design.probabilities(index))
        # A, B and the runs in which only this input differs from them.
        of_a, of_b, of_ab, of_ba = outputs[:, [0, 1, 2 + index, 2 + count + index]].T
        used = min(bins, item.levels or bins)
        curves[0, index, :used] = item.positions((np.arange(used) + 0.5) / used)
        curves[1:, index, :used] = _bin_statistics(np.concatenate([a, b, b, a]),
                                                   np.concatenate([of_a, of_b, of_ab, of_ba]), used)
        trends.append(_trend(np.concatenate([of_ab - of_a, of_b - of_ba]), np.tile(b - a, 2), variance))
    return MainEffects(*curves, trends)


def _trend(changes: FloatArray, steps: FloatArray, variance: float) -> str:
    """Compare the mean change with the mean size of the changes, as Campolongo et al. do for
    elementary effects (mu and mu*, https://doi.org/10.1016/j.envsoft.2006.10.004).
    """
    finite = np.isfinite(changes)
    changes = changes[finite] * np.sign(steps[finite])
    if np.mean(np.square(changes)) / 2.0 <= _NO_EFFECT * variance:
        return "flat"
    direction = changes.sum() / np.abs(changes).sum()
    if abs(direction) < _ONE_WAY:
        return "mixed"
    return "rising" if direction > 0 else "falling"


def _bin_statistics(where: FloatArray, values: FloatArray, bins: int) -> FloatArray:
    """Mean and band of the finite values in each bin of equal probability."""
    finite = np.isfinite(values)
    number, values = np.minimum((where[finite] * bins).astype(int), bins - 1), values[finite]
    order = np.lexsort((values, number))
    number, values = number[order], values[order]
    counts = np.bincount(number, minlength=bins)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    statistics = np.full((3, bins), np.nan)
    filled = counts > 0
    statistics[0, filled] = np.bincount(number, values, minlength=bins)[filled] / counts[filled]
    for row, share in enumerate(_BAND, start=1):
        statistics[row, filled] = values[(starts + np.rint(share * (counts - 1)).astype(int))[filled]]
    return statistics
