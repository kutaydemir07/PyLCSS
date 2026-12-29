# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The regular grid on which the fields of a lattice are sampled."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatticeGrid:
    """Positions of the samples along X, Y and Z, and the box of the part that the cells are laid out in."""

    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    lower: np.ndarray
    upper: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(len(axis) for axis in self.axes)

    @property
    def spacing(self) -> np.ndarray:
        return np.array([axis[1] - axis[0] if len(axis) > 1 else 1.0 for axis in self.axes])

    @property
    def origin(self) -> np.ndarray:
        return np.array([axis[0] for axis in self.axes])


def open_grid(axes, center=(0.0, 0.0, 0.0)) -> list[np.ndarray]:
    """X, Y and Z of the samples as arrays that broadcast to the grid."""
    return [np.asarray(axis - middle, dtype=np.float32).reshape([-1 if i == d else 1 for i in range(3)])
            for d, (axis, middle) in enumerate(zip(axes, center))]


def resample(values: np.ndarray, axes, onto, *, extrapolate: bool = False) -> np.ndarray:
    """Interpolate a field on a regular grid linearly at the samples of another one.

    Outside its own grid a field keeps its last value, or its last slope if ``extrapolate``.
    """
    result = np.asarray(values, dtype=np.float32)
    for dimension, (old, new) in enumerate(zip(axes, onto)):
        if len(old) == 1:
            result = np.repeat(result, len(new), axis=dimension)
            continue
        low = np.clip(np.searchsorted(old, new) - 1, 0, len(old) - 2)
        weight = (new - old[low]) / (old[low + 1] - old[low])
        if not extrapolate:
            weight = np.clip(weight, 0.0, 1.0)
        weight = weight.astype(np.float32).reshape([-1 if i == dimension else 1 for i in range(3)])
        result = np.take(result, low, axis=dimension) * (1 - weight) + np.take(result, low + 1, axis=dimension) * weight
    return result


def coarse_axes(lower, upper, step: float, most: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axes of a grid over a box with about this ``step`` and at most ``most`` samples per axis."""
    counts = np.clip(np.ceil((np.asarray(upper) - lower) / step).astype(int) + 1, 9, most)
    return tuple(np.linspace(lower[d], upper[d], counts[d]) for d in range(3))


__all__ = ["LatticeGrid", "coarse_axes", "open_grid", "resample"]
