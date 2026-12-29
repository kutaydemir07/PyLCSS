# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Spinodoid cells: level sets of a random field of waves (Kumar et al., npj Comput. Mater. 6, 73, 2020).

The field is ``sqrt(2 / N) * sum cos(k . x + phase)`` with N waves of the length of one cell, whose
directions lie in cones around the axes. It has the mean 0 and the variance 1.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri

WAVES = 200
#: Densities between which a wall thickness is converted to a density
_DENSITY_LIMITS = 1e-4, 0.5


def in_cones(directions: np.ndarray, half_angles) -> np.ndarray:
    """Which unit vectors lie in the cones around X, Y and Z. A half angle of 0 leaves a cone out."""
    angles = np.clip(np.asarray(half_angles, dtype=float), 0.0, 90.0)
    if not np.any(angles > 1e-6):
        raise ValueError("A spinodoid needs at least one cone angle above 0 degrees.")
    return np.any((np.abs(directions) >= np.cos(np.radians(angles))) & (angles > 1e-6), axis=1)


def random_waves(half_angles, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit wave directions, spread evenly over the cones, and their phases."""
    rng = np.random.default_rng(seed)
    directions = np.empty((0, 3))
    while len(directions) < WAVES:
        batch = rng.normal(size=(4 * WAVES, 3))
        batch /= np.linalg.norm(batch, axis=1, keepdims=True)
        directions = np.vstack((directions, batch[in_cones(batch, half_angles)]))
    return directions[:WAVES], rng.uniform(0.0, 2.0 * math.pi, size=WAVES)


def wave_field(axes, vectors: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Sum of the waves ``cos(k . x + phase)`` on a grid, scaled to the variance 1.

    ``exp(i k . x)`` is a product of three factors, one per axis, so the sum over the waves is a
    matrix product.
    """
    x, y, z = (np.exp(1j * np.outer(axis, vectors[:, d])).astype(np.complex64) for d, axis in enumerate(axes))
    z = np.ascontiguousarray((z * np.exp(1j * phases)).astype(np.complex64).T)
    field = np.empty((len(x), len(y), z.shape[1]), dtype=np.float32)
    slabs = max(1, 8_000_000 // (len(y) * len(vectors)))
    for start in range(0, len(x), slabs):
        part = x[start:start + slabs]
        waves = (part[:, None] * y[None]).reshape((-1, len(vectors)))
        field[start:start + slabs] = (waves @ z).real.reshape((len(part), len(y), -1))
    return field * np.float32(math.sqrt(2.0 / len(vectors)))


def mean_chord(density: float) -> float:
    """Mean thickness of the material along a straight line, in cell sizes.

    It is ``4 * density / S`` with the surface per volume S of the level set of a Gaussian field from
    Rice's formula.
    """
    level = float(ndtri(density))
    surface = 2.0 / math.pi * (2.0 * math.pi / math.sqrt(3.0)) * math.exp(-0.5 * level * level)
    return 4.0 * density / surface


def density_for_chord(chord: float) -> float:
    """Relative density at which the mean chord has this length in cell sizes, at most 0.5."""
    low, high = _DENSITY_LIMITS
    if chord <= mean_chord(low):
        return low
    if chord >= mean_chord(high):
        return high
    return float(brentq(lambda density: mean_chord(density) - chord, low, high))


def random_field(axes, lower, cell: float, *, half_angles, seed: int) -> np.ndarray:
    """The field for cells of this size, divided by the mean size of its slope: about a distance in mm."""
    directions, phases = random_waves(half_angles, seed)
    wave_number = 2.0 * math.pi / cell
    field = wave_field([axis - start for axis, start in zip(axes, lower)], wave_number * directions, phases)
    return field / np.float32(wave_number)


def level_for_density(density, cell: float) -> np.ndarray:
    """Level of :func:`random_field` below which the share ``density`` of a large part lies."""
    return np.asarray(ndtri(np.clip(density, 0.002, 0.98)) * cell / (2.0 * math.pi), dtype=np.float32)


__all__ = ["density_for_chord", "in_cones", "level_for_density", "mean_chord", "random_field", "wave_field"]
