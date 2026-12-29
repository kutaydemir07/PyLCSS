# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Material cards of a crash study: plasticity, strain rate and failure."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.opencourant_cards import card, curve_cards
from pylcss.cae.solver_backends.validation import (
    material_value,
    nonnegative_float,
    positive_float,
    validate_isotropic_material,
)
from pylcss.input_values import as_bool


# MPa in tonne/(mm ms²), and 1/s in 1/ms
_FROM_MPA = 1.0e-6
_FROM_PER_S = 1.0e-3


@dataclass(frozen=True, slots=True)
class CrashMaterial:
    """A material in the units of the keyword file: tonne, mm, ms."""

    density: float
    youngs_modulus: float
    poissons_ratio: float
    yield_strength: float = 0.0
    tangent_modulus: float = 0.0
    failure_strain: float = 0.0  # on the material card; 0 without one, or with another failure model
    strain_rate_c: float = 0.0
    strain_rate_p: float = 0.0
    flow_curve: tuple[tuple[float, float], ...] = ()  # plastic strain, true stress
    elastic: bool = False
    fracture_curve: tuple[tuple[float, float], ...] = ()  # stress triaxiality, failure strain (GISSMO)
    damage_exponent: float = 2.0
    principal_strain_limit: float = 0.0


def _curve(rows: Any, name: str) -> tuple[tuple[float, float], ...]:
    """Pairs with an increasing first number and a positive second one."""
    try:
        curve = tuple((float(x), float(y)) for x, y in rows)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(f"The {name} must contain pairs of numbers.") from exc
    table = np.array(curve)
    if len(curve) < 2 or not np.all(np.isfinite(table)) or np.any(np.diff(table[:, 0]) <= 0.0) or np.any(table[:, 1] <= 0.0):
        raise SolverBackendError(f"The {name} needs two or more points with increasing first values and positive second values.")
    return curve


def _flow_curve(settings: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    if settings.get("plastic_strain_curve") is None:
        return ()
    curve = _curve(zip(settings["plastic_strain_curve"], settings["flow_stress_curve_mpa"]), "flow curve")
    if curve[0][0] < 0.0 or np.any(np.diff([stress for _, stress in curve]) < 0.0):
        raise SolverBackendError("The plastic strain of the flow curve must not be negative and its stress must not decrease.")
    return tuple((strain, stress * _FROM_MPA) for strain, stress in curve)


def _failure(settings: dict[str, Any]) -> dict[str, Any]:
    """The values of the chosen failure model."""
    if not as_bool(settings.get("enable_fracture", True)):
        return {}
    model = str(settings.get("failure_model") or "Plastic strain")
    if model == "Plastic strain":
        return {"failure_strain": nonnegative_float(settings.get("failure_strain", 0.0), label="Material failure strain")}
    if model == "Principal strain":
        return {"principal_strain_limit": positive_float(settings.get("principal_strain_limit"), label="Principal strain limit")}
    if model == "Triaxiality curve (GISSMO)":
        exponent = positive_float(settings.get("damage_exponent", 2.0), label="Damage exponent")
        if exponent < 1.0:
            raise SolverBackendError("The damage exponent must be at least 1.")
        return {"fracture_curve": _curve(settings.get("fracture_curve") or [], "fracture curve"), "damage_exponent": exponent}
    raise SolverBackendError(f"Unknown failure model: {model!r}.")


def crash_material(settings: dict[str, Any]) -> CrashMaterial:
    """Check the material of a study and convert it to the units of the keyword file."""
    validate_isotropic_material(settings, validate_strain_rate=True)
    elastic = str(settings.get("material_model") or "").lower() == "elastic"
    basis = {
        "density": float(material_value(settings, "rho")),
        "youngs_modulus": float(material_value(settings, "E")) * _FROM_MPA,
        "poissons_ratio": float(material_value(settings, "nu")),
    }
    if elastic:
        return CrashMaterial(**basis, elastic=True)
    for key, name in (("yield_strength", "yield strength"), ("tangent_modulus", "tangent modulus")):
        if settings.get(key) is None:
            raise SolverBackendError(f"The impact material has no {name}. Enter it in the material.")
    return CrashMaterial(
        **basis,
        yield_strength=float(settings["yield_strength"]) * _FROM_MPA,
        tangent_modulus=float(settings["tangent_modulus"]) * _FROM_MPA,
        strain_rate_c=float(settings.get("strain_rate_c") or 0.0) * _FROM_PER_S,
        strain_rate_p=float(settings.get("strain_rate_p") or 0.0),
        flow_curve=_flow_curve(settings),
        **_failure(settings),
    )


# Curve ids of a material: 11 and 12 for the first one, 21 and 22 for the second.
def _flow_curve_id(material_id: int) -> int:
    return 1 + 10 * material_id


def _fracture_curve_id(material_id: int) -> int:
    return 2 + 10 * material_id


def _elastic_cards(material: CrashMaterial, material_id: int) -> list[str]:
    return ["*MAT_ELASTIC", "$#     mid        ro         e        pr",
            f"{material_id}, {material.density:.12g}, {material.youngs_modulus:.12g}, {material.poissons_ratio:.12g}"]


def _bilinear_cards(material: CrashMaterial, material_id: int) -> list[str]:
    """*MAT_PLASTIC_KINEMATIC with isotropic hardening (beta 1), as usual for folding.

    VP = 0 applies Cowper-Symonds to the total strain rate. VP = 1 would use the plastic strain
    rate, but the solver then leaves the yield stress almost as it is: a 10 mm block crushed at
    100 /s with C = 40 /s and p = 5 (550 MPa in theory) reaches 569 MPa with VP = 0 and 254 MPa with
    VP = 1. The total rate includes the elastic vibration, so VP = 0 is too stiff at low rates:
    468 against 370 MPa at 1 /s.
    """
    return [
        "*MAT_PLASTIC_KINEMATIC",
        "$#     mid        ro         e        pr      sigy      etan      beta",
        f"{material_id}, {material.density:.12g}, {material.youngs_modulus:.12g}, {material.poissons_ratio:.12g}, "
        f"{material.yield_strength:.12g}, {material.tangent_modulus:.12g}, 1.0",
        "$#     src       srp        fs        vp",
        f"{material.strain_rate_c:.6g}, {material.strain_rate_p:.6g}, {material.failure_strain:.6g}, 0.0",
    ]


def _flow_curve_cards(material: CrashMaterial, material_id: int) -> list[str]:
    """*MAT_PIECEWISE_LINEAR_PLASTICITY with the flow curve as a load curve.

    The solver extends the last segment, so the curve should reach the largest strain of the folds.
    With Cowper-Symonds constants it takes the yield stress from the curve, and a value on the card
    as well gives warning 1880.
    """
    curve_id = _flow_curve_id(material_id)
    yield_stress = 0.0 if material.strain_rate_c > 0.0 else material.flow_curve[0][1]
    return [
        *curve_cards(curve_id, material.flow_curve,
                     "True stress vs. equivalent plastic strain"),
        "*MAT_PIECEWISE_LINEAR_PLASTICITY",
        "$#     mid        ro         e        pr      sigy      etan      fail      tdel",
        f"{material_id}, {material.density:.12g}, {material.youngs_modulus:.12g}, {material.poissons_ratio:.12g}, "
        f"{yield_stress:.12g}, 0.0, {material.failure_strain:.6g}, 0.0",
        "$#       c         p      lcss      lcsr        vp",
        f"{material.strain_rate_c:.6g}, {material.strain_rate_p:.6g}, {curve_id}, 0, 0.0",
        "$#    eps1      eps2      eps3      eps4      eps5      eps6      eps7      eps8",
        "0, 0, 0, 0, 0, 0, 0, 0",
        "$#     es1       es2       es3       es4       es5       es6       es7       es8",
        "0, 0, 0, 0, 0, 0, 0, 0",
    ]


def _failure_cards(material: CrashMaterial, material_id: int) -> list[str]:
    if material.fracture_curve:
        # ECRIT = 0 with DCRIT = 1 adds up the damage D = (eps_p / eps_f)^n along the strain path
        # without softening; the element is deleted at D = 1. The solver would extend the end
        # segments of the curve, so a flat segment holds each end value.
        first, last = material.fracture_curve[0], material.fracture_curve[-1]
        curve_id = _fracture_curve_id(material_id)
        return [
            *curve_cards(curve_id, [(first[0] - 1.0, first[1]), *material.fracture_curve, (last[0] + 1.0, last[1])],
                         "Fracture strain vs. stress triaxiality"),
            "*MAT_ADD_DAMAGE_GISSMO",
            "$      mid               dtyp     refsz    numfip",
            card(material_id, None, 0, 0.0, 1.0),
            "$    lcsdg     ecrit    dmgexp     dcrit    fadexp    lcregd",
            card(curve_id, 0.0, material.damage_exponent, 1.0, 1.0, 0),
            "$    lcsrs      shrf     biaxf    lcdlim   midfail     hisvn",
            card(0, 0.0, 0.0, 0, 0.0, 0.0),
        ]
    if material.principal_strain_limit > 0.0:
        return [
            "*MAT_ADD_EROSION",
            "$      mid      excl    mxpres     mneps    effeps    voleps    numfip       ncs",
            card(material_id, 0, 0.0, 0.0, 0.0, 0.0, 1, 1.0),
            "$   mnpres     sigp1     sigvm     mxeps     epssh     sigth   impulse    failtm",
            card(0.0, 0.0, 0.0, material.principal_strain_limit, 0.0, 0.0, 0.0, 0.0),
        ]
    return []


def material_cards(settings: dict[str, Any], material_id: int, *, solid: bool) -> list[str]:
    """Cards of the material of one part."""
    material = crash_material(settings)
    if material.elastic:
        return _elastic_cards(material, material_id)
    if solid and material.failure_strain > 0.0 and not material.flow_curve:
        # *MAT_PLASTIC_KINEMATIC only sets the stress of a solid to zero at its failure strain and never
        # deletes the element. The same law as a flow curve of two points deletes it.
        hardening = (material.youngs_modulus * material.tangent_modulus
                     / (material.youngs_modulus - material.tangent_modulus))
        material = replace(material, flow_curve=(
            (0.0, material.yield_strength), (1.0, material.yield_strength + hardening)))
    write = _flow_curve_cards if material.flow_curve else _bilinear_cards
    return write(material, material_id) + _failure_cards(material, material_id)
