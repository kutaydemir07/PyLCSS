# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Hyperelastic models: their constants and the CalculiX card.

The strain energies and the order of the constants are those of the CalculiX manual, *HYPERELASTIC.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError

_CARDS = {
    "Neo-Hookean": "NEO HOOKE", "Mooney-Rivlin": "MOONEY-RIVLIN", "Yeoh": "YEOH", "Arruda-Boyce": "ARRUDA-BOYCE",
    "Ogden": "OGDEN", "Polynomial": "POLYNOMIAL", "Reduced Polynomial": "REDUCED POLYNOMIAL",
}
#: Models with one to three terms.
MODELS_WITH_ORDER = ("Ogden", "Polynomial", "Reduced Polynomial")


def constant_names(model: str, order: int = 1) -> tuple[str, ...]:
    """The constants of a model in the order of the CalculiX card."""
    terms = range(1, (3 if model == "Yeoh" else order if model in MODELS_WITH_ORDER else 1) + 1)
    volumetric = tuple(f"D{i}" for i in terms)
    if model == "Arruda-Boyce":
        return "μ", "λm", "D1"
    if model == "Mooney-Rivlin":
        return "C10", "C01", "D1"
    if model == "Ogden":
        return *(f"{name}{i}" for i in terms for name in "μα"), *volumetric
    if model == "Polynomial":
        return *(f"C{i - j}{j}" for i in terms for j in range(i + 1)), *volumetric
    if model in _CARDS:
        return *(f"C{i}0" for i in terms), *volumetric
    raise SolverBackendError(f"Unsupported hyperelastic model: {model!r}.")


def constants(material: dict[str, Any]) -> dict[str, float]:
    """The constants of a material by name."""
    model = str(material.get("hyperelastic_model") or "Neo-Hookean")
    names = constant_names(model, int(material.get("hyperelastic_order") or 1))
    values = [float(value) for value in material.get("hyperelastic_coeffs") or ()]
    if len(values) < len(names):
        raise SolverBackendError(f"{model}: enter the {len(names)} constants {', '.join(names)}.")
    return dict(zip(names, values))


def hyperelastic_card(material: dict[str, Any]) -> list[str]:
    model, order = str(material.get("hyperelastic_model") or "Neo-Hookean"), material.get("hyperelastic_order")
    values = [f"{value:.12g}" for value in constants(material).values()]
    terms = f", N={int(order or 1)}" if model in MODELS_WITH_ORDER else ""
    return [f"*HYPERELASTIC, {_CARDS[model]}{terms}",
            *(", ".join(values[start:start + 8]) for start in range(0, len(values), 8))]


def initial_moduli(material: dict[str, Any]) -> tuple[float, float]:
    """Young's modulus and Poisson's ratio of the unloaded material."""
    named = constants(material)
    shear = initial_shear_modulus(named)
    if not shear > 0.0:
        raise SolverBackendError("Hyperelastic: these constants give no resistance to shear in the unloaded material.")
    # Without D1 CalculiX takes 0.1 / shear modulus, a Poisson's ratio of 0.475.
    bulk = 2.0 / (named["D1"] or 0.1 / shear)
    if bulk <= 0.0:
        raise SolverBackendError("Hyperelastic: D1 must not be negative.")
    return 9.0 * bulk * shear / (3.0 * bulk + shear), (3.0 * bulk - 2.0 * shear) / (6.0 * bulk + 2.0 * shear)


def carried_over(material: dict[str, Any], model: str, order: int) -> list[float]:
    """Constants of another model that starts with the stiffness of *material*."""
    names = constant_names(model, order)
    try:
        old = constants(material)
    except (SolverBackendError, ValueError):
        old = {}
    shear = initial_shear_modulus(old)
    shear = shear if shear > 0.0 else 1.0
    if {"C10", "C01"} & set(old) and "C10" in names and ("C01" in names or not old.get("C01")):
        start = old
    else:
        start = {**{name: value for name, value in old.items() if name.startswith(("μ", "α", "D"))},
                 "C10": 0.5 * shear}
        if not any(name in old for name in names if name.startswith("μ")):
            start.update({"μ": shear, "λm": 5.0, "μ1": shear, "α1": 2.0})
    # A term without stiffness keeps an exponent that the material can have.
    return [start.get(name, 2.0 if name.startswith("α") else 0.0) for name in names]


def initial_shear_modulus(named: dict[str, float]) -> float:
    if "λm" in named:
        # Arruda and Boyce, 1993, with the locking stretch λm
        inverse = 1.0 / max(named["λm"], 1e-6) ** 2
        return named["μ"] * float(np.polynomial.polynomial.polyval(
            inverse, (1.0, 3.0 / 5.0, 99.0 / 175.0, 513.0 / 875.0, 42039.0 / 67375.0)))
    return (sum(value for name, value in named.items() if name.startswith("μ"))
            + 2.0 * (named.get("C10", 0.0) + named.get("C01", 0.0)))


__all__ = [
    "MODELS_WITH_ORDER", "carried_over", "constant_names", "constants", "hyperelastic_card", "initial_moduli",
    "initial_shear_modulus",
]
