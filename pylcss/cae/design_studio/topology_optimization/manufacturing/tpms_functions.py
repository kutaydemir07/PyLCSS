# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Level-set functions of the TPMS cells.

Each function takes the phases ``2 pi x / cell size`` of the three axes and returns the nodal
approximation of the surface, which is where the value is zero. The phases can be axes of the shapes
(n,1,1), (1,n,1) and (1,1,n), which saves the memory of three full grids.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _diamond(x, y, z):
    return (
        np.sin(x) * np.sin(y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(z)
        + np.cos(x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(y) * np.sin(z)
    )


def _primitive(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)


def _iwp(x, y, z):
    return 2.0 * (
        np.cos(x) * np.cos(y) + np.cos(y) * np.cos(z) + np.cos(z) * np.cos(x)
    ) - (np.cos(2.0 * x) + np.cos(2.0 * y) + np.cos(2.0 * z))


def _neovius(x, y, z):
    return 3.0 * (np.cos(x) + np.cos(y) + np.cos(z)) + 4.0 * (
        np.cos(x) * np.cos(y) * np.cos(z)
    )


def _fischer_koch_s(x, y, z):
    return (
        np.cos(2.0 * x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(2.0 * y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(2.0 * z)
    )


def _lidinoid(x, y, z):
    return (
        0.5
        * (
            np.sin(2.0 * x) * np.cos(y) * np.sin(z)
            + np.sin(2.0 * y) * np.cos(z) * np.sin(x)
            + np.sin(2.0 * z) * np.cos(x) * np.sin(y)
        )
        - 0.5
        * (
            np.cos(2.0 * x) * np.cos(2.0 * y)
            + np.cos(2.0 * y) * np.cos(2.0 * z)
            + np.cos(2.0 * z) * np.cos(2.0 * x)
        )
        + 0.15
    )


def _split_p(x, y, z):
    return (
        1.1
        * (
            np.sin(2.0 * x) * np.sin(z) * np.cos(y)
            + np.sin(2.0 * y) * np.sin(x) * np.cos(z)
            + np.sin(2.0 * z) * np.sin(y) * np.cos(x)
        )
        - 0.2
        * (
            np.cos(2.0 * x) * np.cos(2.0 * y)
            + np.cos(2.0 * y) * np.cos(2.0 * z)
            + np.cos(2.0 * z) * np.cos(2.0 * x)
        )
        - 0.4 * (np.cos(2.0 * x) + np.cos(2.0 * y) + np.cos(2.0 * z))
    )


def _frd(x, y, z):
    """Schoen F-RD minimal surface Fourier approximation."""
    return 4.0 * np.cos(x) * np.cos(y) * np.cos(z) - (
        np.cos(2.0 * x) * np.cos(2.0 * y)
        + np.cos(2.0 * y) * np.cos(2.0 * z)
        + np.cos(2.0 * z) * np.cos(2.0 * x)
    )


def _double_gyroid(x, y, z):
    """Two offset gyroid sheets with a gap between them."""
    return np.abs(_gyroid(x, y, z)) - 0.65


SURFACES: dict[str, Callable[..., np.ndarray]] = {
    "gyroid": _gyroid,
    "diamond": _diamond,
    "primitive": _primitive,
    "iwp": _iwp,
    "neovius": _neovius,
    "fischer_koch": _fischer_koch_s,
    "lidinoid": _lidinoid,
    "split_p": _split_p,
    "frd": _frd,
    "double_gyroid": _double_gyroid,
}

__all__ = ["SURFACES"]
