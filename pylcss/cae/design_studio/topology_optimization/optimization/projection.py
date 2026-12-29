# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Smooth step projection of the filtered densities (three-field SIMP).

Wang, Lazarov and Sigmund, "On projection methods, convergence and robust formulations in topology
optimization", Struct. Multidisc. Optim. 43, 2011.
"""

from __future__ import annotations

import numpy as np

from .design_region import DesignRegion


def _step_range(beta: float, eta: float) -> tuple[float, float]:
    low = np.tanh(beta * eta)
    return low, low + np.tanh(beta * (1.0 - eta))


def project(density: np.ndarray, beta: float, eta: float) -> np.ndarray:
    """Values in [0, 1] that approach 0 below ``eta`` and 1 above it for large ``beta``."""
    low, span = _step_range(beta, eta)
    return (low + np.tanh(beta * (np.asarray(density, dtype=float) - eta))) / span


def projection_slope(density: np.ndarray, beta: float, eta: float) -> np.ndarray:
    _, span = _step_range(beta, eta)
    return beta * (1.0 - np.tanh(beta * (np.asarray(density, dtype=float) - eta)) ** 2) / span


def filtered_level(projected: float, beta: float, eta: float) -> float:
    """The filtered density whose projection is ``projected``.

    The surface is made from the filtered densities, because the projected ones are nearly 0 or 1
    and give a stepped surface.
    """
    low, span = _step_range(beta, eta)
    inner = np.clip(projected * span - low, -1.0 + 1e-15, 1.0 - 1e-15)
    # At exactly 0 or 1 marching cubes would give a stepped surface again.
    return float(np.clip(eta + np.arctanh(inner) / beta, 0.02, 0.98))


def volume_preserving_eta(filtered: np.ndarray, beta: float, region: DesignRegion) -> float:
    """The threshold at which the projected densities keep the volume limit.

    With a fixed threshold the volume jumps when ``beta`` increases (Xu, Cai and Cheng, "Volume
    preserving nonlinear density filter based on heaviside functions", Struct. Multidisc. Optim.
    41, 2010).
    """
    values = np.asarray(filtered, dtype=float)[region.active]
    target = region.active_fraction * values.size
    lower, upper = 1e-6, 1.0 - 1e-6
    for _ in range(40):
        middle = 0.5 * (lower + upper)
        if float(np.sum(project(values, beta, middle))) > target:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def grey_fraction(density: np.ndarray, region: DesignRegion) -> float:
    """Share of the design region that is neither empty nor solid (0.1 < density < 0.9)."""
    values = np.asarray(density, dtype=float)[region.active]
    return float(np.mean((values > 0.1) & (values < 0.9)))
