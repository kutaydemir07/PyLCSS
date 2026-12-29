# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The elastic models of a material and their constants for CalculiX."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.hyperelastic import initial_moduli

from .settings import SettingsBlock, StudyError, require_number

ELASTICITY_MODELS = ("Isotropic", "Engineering Constants", "Orthotropic", "Lamina", "Anisotropic", "Hyperelastic")
#: Models with the material directions 1, 2 and 3.
DIRECTIONAL_ELASTICITY_MODELS = frozenset({"Engineering Constants", "Orthotropic", "Lamina", "Anisotropic"})
HYPERELASTIC_MODELS = (
    "Neo-Hookean", "Mooney-Rivlin", "Yeoh", "Ogden", "Arruda-Boyce", "Polynomial", "Reduced Polynomial")

_ENGINEERING_DEFAULTS = {
    "E1": 140000.0, "E2": 10000.0, "E3": 10000.0, "nu12": 0.3, "nu13": 0.3, "nu23": 0.4,
    "G12": 5000.0, "G13": 5000.0, "G23": 3500.0,
}
# Strains in the order 11, 22, 33, 12, 13, 23. The entries are the upper triangle, column by column;
# an orthotropic material has only those that are not zero.
_STRAINS = ("11", "22", "33", "12", "13", "23")
_TRIANGLE = [(row, column) for column in range(6) for row in range(column + 1)]
_ORTHO_PLACES = [(row, column) for row, column in _TRIANGLE if row == column or column < 3]
ANISO_STIFFNESS_KEYS = tuple(f"D{_STRAINS[row]}{_STRAINS[column]}" for row, column in _TRIANGLE)
ORTHO_STIFFNESS_KEYS = tuple(f"D{_STRAINS[row]}{_STRAINS[column]}" for row, column in _ORTHO_PLACES)


def declare_elasticity(block: SettingsBlock) -> None:
    block.create_property("elasticity_model", "Isotropic", widget_type="combo", items=ELASTICITY_MODELS)
    block.create_property("youngs_modulus", 210000.0, widget_type="float")
    block.create_property("poissons_ratio", 0.3, widget_type="float")
    # The stiffness starts as isotropic steel.
    lame, shear = 210000.0 * 0.3 / (1.3 * 0.4), 210000.0 / 2.6
    for key, (row, column) in zip(ORTHO_STIFFNESS_KEYS, _ORTHO_PLACES):
        steel = shear if row >= 3 else lame + 2.0 * shear if row == column else lame
        block.create_property(key, round(steel, 3), widget_type="float")
    block.create_property("aniso_constants", "", widget_type="text")
    for key, value in _ENGINEERING_DEFAULTS.items():
        block.create_property(key, value, widget_type="float")
    block.create_property("hyperelastic_model", "Neo-Hookean", widget_type="combo", items=HYPERELASTIC_MODELS)
    block.create_property("hyperelastic_order", 1, widget_type="int")
    block.create_property("hyperelastic_coeffs", "0.5, 0.02", widget_type="text")


def elastic_constants(block: SettingsBlock) -> dict[str, Any]:
    """The constants of the chosen model, with Young's modulus ``E`` and Poisson's ratio ``nu``.

    For every other model than the isotropic one these two are the average over all directions of the
    unloaded material. The stiffness of contacts and the choice of the elements use them.
    """
    model = str(block.get_property("elasticity_model") or "Isotropic")
    if model == "Hyperelastic":
        return _hyperelastic(block)
    if model in ("Engineering Constants", "Lamina"):
        constants = {key: require_number(block.get_property(key), f"{model}: {key}") for key in _ENGINEERING_DEFAULTS}
        stiffness = _engineering_stiffness(constants, model)
        return {**constants, **_average(stiffness)}
    if model == "Orthotropic":
        values = parse_number_list([block.get_property(key) for key in ORTHO_STIFFNESS_KEYS], model)
        return {"ortho_constants": values, **_average(_stiffness(values, _ORTHO_PLACES, model))}
    if model == "Anisotropic":
        values = parse_number_list(block.get_property("aniso_constants"), model)
        if len(values) != len(_TRIANGLE):
            raise StudyError(f"Anisotropic: enter the 21 stiffness entries {', '.join(ANISO_STIFFNESS_KEYS)} "
                             f"(MPa); {len(values)} given.")
        return {"aniso_constants": values, **_average(_stiffness(values, _TRIANGLE, model))}
    return isotropic_constants(block)


def isotropic_constants(block: SettingsBlock) -> dict[str, float]:
    modulus = require_number(block.get_property("youngs_modulus"), "Young's modulus", positive=True)
    poisson = require_number(block.get_property("poissons_ratio"), "Poisson's ratio")
    if not -1.0 < poisson < 0.5:
        raise StudyError("Poisson's ratio must be between -1 and 0.5 (exclusive).")
    return {"E": modulus, "nu": poisson}


def hyperelastic_settings(block: SettingsBlock) -> dict[str, Any]:
    """The model, its number of terms and its constants."""
    return {
        "hyperelastic_model": str(block.get_property("hyperelastic_model") or "Neo-Hookean"),
        "hyperelastic_order": max(1, min(3, int(block.get_property("hyperelastic_order") or 1))),
        "hyperelastic_coeffs": parse_number_list(block.get_property("hyperelastic_coeffs"), "Hyperelastic"),
    }


def _hyperelastic(block: SettingsBlock) -> dict[str, Any]:
    constants = hyperelastic_settings(block)
    try:
        modulus, poisson = initial_moduli(constants)
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc
    return {**constants, "E": modulus, "nu": poisson}


def _engineering_stiffness(constants: dict[str, float], model: str) -> np.ndarray:
    if model == "Lamina":  # CalculiX has no lamina. Across the fibres it is the same in all directions.
        constants["E3"], constants["nu13"] = constants["E2"], constants["nu12"]
    for key in ("E1", "E2", "E3", "G12", "G13", "G23"):
        if not constants[key] > 0.0:
            raise StudyError(f"{model}: {key} must be greater than zero.")
    e1, e2 = constants["E1"], constants["E2"]
    compliance = np.diag([1.0 / constants[key] for key in ("E1", "E2", "E3", "G12", "G13", "G23")])
    compliance[0, 1] = compliance[1, 0] = -constants["nu12"] / e1
    compliance[0, 2] = compliance[2, 0] = -constants["nu13"] / e1
    compliance[1, 2] = compliance[2, 1] = -constants["nu23"] / e2
    if float(np.linalg.eigvalsh(compliance).min()) <= 0.0:
        raise StudyError(
            f"{model}: these Poisson's ratios make the material unstable "
            "(1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 must stay above zero, "
            "with nu21 = nu12 E2/E1).")
    return np.linalg.inv(compliance)


def _stiffness(values: list[float], places: list[tuple[int, int]], model: str) -> np.ndarray:
    """The stiffness matrix. It must not let the material store negative strain energy."""
    if not np.all(np.isfinite(values)):
        raise StudyError(f"{model}: every stiffness entry must be a number.")
    matrix = np.zeros((6, 6))
    for value, (row, column) in zip(values, places):
        matrix[row, column] = matrix[column, row] = value
    smallest = float(np.linalg.eigvalsh(matrix).min())
    if smallest <= 0.0:
        raise StudyError(
            f"{model}: the stiffness matrix is not positive definite (smallest eigenvalue "
            f"{smallest:.6g} MPa), so the material could store negative strain energy. "
            "Check the entries and their order.")
    return matrix


def _average(stiffness: np.ndarray) -> dict[str, float]:
    """Voigt's average over all directions (Hill, Proc. Phys. Soc. A 65, 1952)."""
    direct, coupled = np.trace(stiffness[:3, :3]), stiffness[0, 1] + stiffness[0, 2] + stiffness[1, 2]
    bulk = (direct + 2.0 * coupled) / 9.0
    shear = (direct - coupled + 3.0 * np.trace(stiffness[3:, 3:])) / 15.0
    return {"E": float(9.0 * bulk * shear / (3.0 * bulk + shear)),
            "nu": float((3.0 * bulk - 2.0 * shear) / (6.0 * bulk + 2.0 * shear))}


def parse_number_list(raw: Any, label: str) -> list[float]:
    """Numbers of a comma, semicolon or whitespace separated text, or of a list."""
    tokens = raw.replace(";", " ").replace(",", " ").split() if isinstance(raw, str) else list(raw or ())
    try:
        return [float(token) for token in tokens]
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label}: every entry must be a number.") from exc
