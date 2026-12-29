# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Failure criteria of a composite ply."""

from __future__ import annotations

import math

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.validation import positive_float

_STRENGTHS = {
    "Xt": "Longitudinal tensile strength", "Xc": "Longitudinal compressive strength",
    "Yt": "Transverse tensile strength", "Yc": "Transverse compressive strength", "S12": "In-plane shear strength",
}
# A failure mode a + b = 1, with a quadratic and b linear in the stress.
_Mode = tuple[np.ndarray, np.ndarray]


def load_factor_at_failure(
    stress: np.ndarray, strengths: dict[str, float], criterion: str,
) -> np.ndarray:
    """The factor on the load that fails the ply, for every row of *stress*.

    The columns are 11, 22, 33, 12, 23 and 13 in the axes of the ply. The factor R solves
    ``a R² + b R = 1`` of the first mode that fails. It is infinite where no load of this direction
    fails the ply.
    """
    if criterion not in _CRITERIA:
        raise SolverBackendError(f"Unsupported composite failure criterion: {criterion!r}.")
    values = {name: positive_float(strengths.get(name), label=f"{label} {name}") for name, label in _STRENGTHS.items()}
    along, across, shear = np.asarray(stress, dtype=float)[:, [0, 1, 3]].T
    factor = np.full(along.size, np.inf)
    for quadratic, linear in _CRITERIA[criterion](along, across, shear, values):
        # The positive root, written so that a vanishing quadratic part stays exact.
        discriminant = linear * linear + 4.0 * quadratic
        root = linear + np.sqrt(np.maximum(discriminant, 0.0))
        fails = (discriminant >= 0.0) & (root > 1e-12)
        factor = np.minimum(factor, np.where(fails, 2.0 / np.maximum(root, 1e-12), np.inf))
    return factor


def _tsai_wu(s1: np.ndarray, s2: np.ndarray, s12: np.ndarray, limit: dict[str, float]) -> list[_Mode]:
    f11, f22 = 1.0 / (limit["Xt"] * limit["Xc"]), 1.0 / (limit["Yt"] * limit["Yc"])
    # The usual estimate of the interaction, F12* = -0.5.
    f12 = -0.5 * math.sqrt(f11 * f22)
    return [(f11 * s1**2 + f22 * s2**2 + 2.0 * f12 * s1 * s2 + (s12 / limit["S12"]) ** 2,
             (1.0 / limit["Xt"] - 1.0 / limit["Xc"]) * s1 + (1.0 / limit["Yt"] - 1.0 / limit["Yc"]) * s2)]


def _tsai_hill(s1: np.ndarray, s2: np.ndarray, s12: np.ndarray, limit: dict[str, float]) -> list[_Mode]:
    x, y = np.where(s1 >= 0.0, limit["Xt"], limit["Xc"]), np.where(s2 >= 0.0, limit["Yt"], limit["Yc"])
    return [((s1 / x) ** 2 - s1 * s2 / x**2 + (s2 / y) ** 2 + (s12 / limit["S12"]) ** 2, np.zeros(s1.size))]


def _hashin(s1: np.ndarray, s2: np.ndarray, s12: np.ndarray, limit: dict[str, float]) -> list[_Mode]:
    """Fibre and matrix, each in tension or compression. The transverse shear strength is taken as S12."""
    shear, across = (s12 / limit["S12"]) ** 2, 2.0 * limit["S12"]
    return [
        (np.where(s1 >= 0.0, (s1 / limit["Xt"]) ** 2 + shear, (s1 / limit["Xc"]) ** 2), np.zeros(s1.size)),
        (np.where(s2 >= 0.0, (s2 / limit["Yt"]) ** 2, (s2 / across) ** 2) + shear,
         np.where(s2 >= 0.0, 0.0, ((limit["Yc"] / across) ** 2 - 1.0) * s2 / limit["Yc"])),
    ]


def _max_stress(s1: np.ndarray, s2: np.ndarray, s12: np.ndarray, limit: dict[str, float]) -> list[_Mode]:
    return [(np.zeros(s1.size), np.maximum.reduce([
        s1 / limit["Xt"], -s1 / limit["Xc"], s2 / limit["Yt"], -s2 / limit["Yc"], np.abs(s12) / limit["S12"]]))]


_CRITERIA = {"Tsai-Wu": _tsai_wu, "Tsai-Hill": _tsai_hill, "Hashin": _hashin, "Max Stress": _max_stress}
