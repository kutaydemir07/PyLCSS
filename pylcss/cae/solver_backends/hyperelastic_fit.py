# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Constants of a hyperelastic model from a tensile test."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares, lsq_linear, nnls

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.hyperelastic import MODELS_WITH_ORDER, constant_names, initial_shear_modulus

#: Models that a tensile test alone can be fitted with.
FITTED_MODELS = ("Neo-Hookean", "Mooney-Rivlin", "Yeoh", "Ogden")
_LARGEST_EXPONENT = 12.0


@dataclass(frozen=True)
class HyperelasticFit:
    """Constants that follow a tensile test, and the nominal stress that they give."""

    model: str
    order: int
    constants: tuple[float, ...]
    stress: Callable[[np.ndarray], np.ndarray]
    #: Root mean square of the difference to the measured stress (MPa)
    error: float


def fit_tensile_test(model: str, strain: Sequence[float], stress: Sequence[float], *,
                     poissons_ratio: float, order: int = 1) -> HyperelasticFit:
    """Fit a model to engineering strain and stress by least squares.

    The material is taken as incompressible, as usual for rubber. *poissons_ratio* sets D1. The stress is
    a sum of one term for each constant, and constants that would make the material unstable are not used.
    """
    stretch, measured = 1.0 + np.asarray(strain, dtype=float), np.asarray(stress, dtype=float)
    if model not in FITTED_MODELS:
        raise SolverBackendError(f"The model {model} cannot be fitted to a tensile test.")
    if np.any(stretch <= 0.0):
        raise SolverBackendError("Every strain must be larger than -1.")
    if not 0.0 <= poissons_ratio < 0.5:
        raise SolverBackendError("Poisson's ratio must be at least 0 and less than 0.5.")
    order = order if model in MODELS_WITH_ORDER else 1
    names = [name for name in constant_names(model, order) if not name.startswith("D")]
    if np.unique(stretch[stretch != 1.0]).size < len(names):
        raise SolverBackendError(f"{model} has {len(names)} constants and needs as many points with a strain.")
    if model == "Ogden":
        exponents = _ogden_exponents(stretch, measured, order)
        shears, error = nnls(_ogden_terms(stretch, exponents), measured)
        # The largest term first; a term that is not needed keeps a harmless exponent.
        terms = sorted(zip(shears, np.where(shears > 0.0, exponents, 2.0)), reverse=True)
        found = [float(value) for term in terms for value in term]
    else:
        # A Yeoh material may soften before it stiffens; every other constant is positive.
        lowest = [-np.inf if name == "C20" else 0.0 for name in names]
        result = lsq_linear(_invariant_terms(stretch, names), measured, bounds=(lowest, np.inf))
        found, error = [float(value) for value in result.x], float(np.linalg.norm(result.fun))
    named = dict(zip(names, found))
    shear = initial_shear_modulus(named)
    if not shear > 1e-6 * np.max(np.abs(measured)):
        raise SolverBackendError(f"{model} does not follow these points: the stress does not rise with the strain.")
    volumetric = [3.0 * (1.0 - 2.0 * poissons_ratio) / (shear * (1.0 + poissons_ratio))]
    volumetric += [0.0] * (len(constant_names(model, order)) - len(names) - 1)
    return HyperelasticFit(
        model, order, (*found, *volumetric), lambda strains: tensile_stress(named, 1.0 + np.asarray(strains, dtype=float)),
        error / np.sqrt(len(measured)))


def tensile_stress(named: dict[str, float], stretch: np.ndarray) -> np.ndarray:
    """Nominal stress of an incompressible material that is pulled to *stretch*, by its constants C or μ and α."""
    if "μ1" in named:
        count = sum(name.startswith("μ") for name in named)
        exponents = np.array([named[f"α{i}"] for i in range(1, count + 1)])
        return _ogden_terms(stretch, exponents) @ [named[f"μ{i}"] for i in range(1, count + 1)]
    names = [name for name in named if name.startswith("C")]
    return _invariant_terms(stretch, names) @ [named[name] for name in names]


def _invariant_terms(stretch: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """The stress of each constant C_ij of a polynomial in the invariants, for a constant of 1."""
    first, second = stretch**2 + 2.0 / stretch - 3.0, 2.0 * stretch + stretch**-2 - 3.0
    pull = 2.0 * (stretch - stretch**-2)
    columns = []
    for i, j in ((int(name[1]), int(name[2])) for name in names):
        by_first = i * first ** max(i - 1, 0) * second**j
        by_second = j * first**i * second ** max(j - 1, 0)
        columns.append(pull * (by_first + by_second / stretch))
    return np.column_stack(columns)


def _ogden_terms(stretch: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """The stress of each Ogden term for a shear modulus of 1."""
    powers = np.where(np.abs(exponents) < 1e-6, 1e-6, exponents)
    stretch = np.asarray(stretch, dtype=float)[:, None]
    return 2.0 / powers * (stretch ** (powers - 1.0) - stretch ** (-0.5 * powers - 1.0))


def _ogden_exponents(stretch: np.ndarray, stress: np.ndarray, count: int) -> np.ndarray:
    """The exponents that leave the smallest difference: the best of a grid, then refined."""
    def difference(exponents: np.ndarray) -> np.ndarray:
        terms = _ogden_terms(stretch, exponents)
        return terms @ nnls(terms, stress)[0] - stress

    grid = combinations((-8.0, -5.0, -2.0, 1.3, 2.0, 4.0, 6.0, 9.0), count)
    start = min((np.array(exponents) for exponents in grid), key=lambda tried: float(np.sum(difference(tried) ** 2)))
    return least_squares(difference, start, bounds=(-_LARGEST_EXPONENT, _LARGEST_EXPONENT)).x
