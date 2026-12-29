# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Scalar measures of stress and strain tensors. The columns are xx, yy, zz, xy, yz, zx."""

from __future__ import annotations

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import cycle_peak


def _deviator_square(tensor: np.ndarray) -> np.ndarray:
    """Half the sum of the squared differences of the normal components."""
    xx, yy, zz = tensor[:, 0], tensor[:, 1], tensor[:, 2]
    return 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    return np.sqrt(_deviator_square(stress) + 3.0 * np.sum(stress[:, 3:6] ** 2, axis=1))


def cycle_peak_von_mises(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    """Largest von Mises stress over a cycle of a harmonic response."""
    # The square of the von Mises stress is a quadratic form; its product follows from the sum and difference.
    total, difference = von_mises_stress(real + imag), von_mises_stress(real - imag)
    return cycle_peak(
        von_mises_stress(real) ** 2, von_mises_stress(imag) ** 2, 0.25 * (total**2 - difference**2))


def equivalent_strain(strain: np.ndarray) -> np.ndarray:
    """Equivalent strain of tensor components, so the shear columns are half the engineering shear strain."""
    return np.sqrt(4.0 / 9.0 * _deviator_square(strain) + 4.0 / 3.0 * np.sum(strain[:, 3:6] ** 2, axis=1))
