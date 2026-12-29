# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Crash materials: presets with published data, hardening laws and the material card."""

from __future__ import annotations

import math
from typing import Any

from pylcss.input_values import as_bool

from .settings import SettingsBlock, StudyError

# -- presets ------------------------------------------------------------------
# E, yield_strength and tensile_strength in MPa, rho in t/mm³, uniform_elongation (engineering) in %.
# strain_rate_c in 1/s and strain_rate_p are the constants of Cowper and Symonds; without them the
# material does not depend on the strain rate.
CRASH_MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    # Strengths: minimum values of ASTM A36. Rate: Abramowicz and Jones, Int. J. Impact Eng. 4
    # (1986) 243, for the large strains of a fold. C = 40 and p = 5 hold for the yield point only.
    "Steel (Structural A36)": {
        "E": 200000.0, "nu": 0.29, "rho": 7.85e-9,
        "hardening_law": "Tensile test",
        "yield_strength": 250.0, "tensile_strength": 400.0, "uniform_elongation": 20.0,
        "strain_rate_c": 6844.0, "strain_rate_p": 3.91,
    },
    # 1.2 mm sheet: Tarigopula et al., Int. J. Impact Eng. 32 (2006) 847, stress of 495 MPa +
    # 200 MPa (1 - exp(-76 eps)) + 233 MPa (1 - exp(-10 eps)). Rate: fit to the yield and tensile
    # strengths of DP780 at 0.001 to 1000 /s in Metals 8 (2018) 236.
    "Steel (High-Strength DP780)": {
        "E": 195000.0, "nu": 0.33, "rho": 7.85e-9,
        "hardening_law": "Flow curve",
        "yield_strength": 495.0,
        "flow_curve": [
            [0.0, 495.0], [0.005, 569.7], [0.01, 623.6], [0.02, 693.5], [0.03, 735.0],
            [0.05, 782.3], [0.075, 817.3], [0.1, 842.2], [0.15, 876.0], [0.2, 896.5],
            [0.3, 916.4], [0.5, 926.4], [1.0, 928.0],
        ],
        "strain_rate_c": 269000.0, "strain_rate_p": 5.4,
    },
    # Press-hardened 22MnB5. The tensile strength rises by 20 MPa from 0.003 to 960 /s (Bardelcik
    # et al.), so the strain rate has no effect here.
    "Steel (Ultra-High UHSS 1500)": {
        "E": 210000.0, "nu": 0.30, "rho": 7.85e-9,
        "hardening_law": "Tensile test",
        "yield_strength": 1200.0, "tensile_strength": 1500.0, "uniform_elongation": 4.0,
        "strain_rate_c": 0.0, "strain_rate_p": 0.0,
    },
    # Typical strengths. The flow stress of 5xxx and 6xxx alloys changes by less than 10 % up to
    # 1000 /s (Langseth and Hopperstad; Smerd et al., Int. J. Impact Eng. 32 (2005) 541).
    "Aluminum 6061-T6": {
        "E": 68900.0, "nu": 0.33, "rho": 2.70e-9,
        "hardening_law": "Tensile test",
        "yield_strength": 276.0, "tensile_strength": 310.0, "uniform_elongation": 8.0,
        "strain_rate_c": 0.0, "strain_rate_p": 0.0,
    },
    "Aluminum 5052-H32 (Crush)": {
        "E": 70300.0, "nu": 0.33, "rho": 2.68e-9,
        "hardening_law": "Tensile test",
        "yield_strength": 193.0, "tensile_strength": 228.0, "uniform_elongation": 8.0,
        "strain_rate_c": 0.0, "strain_rate_p": 0.0,
    },
}
IMPACT_MATERIAL_PRESETS = ("Custom", *CRASH_MATERIAL_PRESETS)
# Earlier releases had three sets of values for DP780.
RENAMED_PRESETS = {
    "DP780 Dual-Phase": "Steel (High-Strength DP780)",
    "DP780 Saturating Curve (Concept)": "Steel (High-Strength DP780)",
}

# Hardening laws, with the settings that each one reads.
HARDENING_INPUTS = {
    "Bilinear": ("yield_strength", "tangent_modulus"),
    "Tensile test": ("yield_strength", "tensile_strength", "uniform_elongation"),
    "Flow curve": ("flow_curve",),
}
HARDENING_LAWS = tuple(HARDENING_INPUTS)
FAILURE_MODELS = (
    "Plastic strain",
    "Triaxiality curve (GISSMO)",
    "Principal strain",
)
# A generic ductile sheet-metal fracture locus (failure strain against stress
# triaxiality): high in compression, falling through shear and uniaxial
# tension to its minimum near plane strain (1/sqrt 3), rising again towards
# equibiaxial tension (2/3). It is a starting shape, not material data.
DEFAULT_FRACTURE_CURVE = [
    [-0.333, 0.90],
    [0.0, 0.45],
    [0.333, 0.30],
    [0.577, 0.20],
    [0.667, 0.25],
]
# Plastic strains of a tabulated hardening law. The folds of a crushed tube reach about 1.
_CURVE_STRAINS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def add_impact_material_properties(node: SettingsBlock) -> None:
    """Declare the settings for hardening, failure and strain rate."""
    node.create_property("hardening_law", HARDENING_LAWS[0], widget_type="combo", items=HARDENING_LAWS)
    # Engineering strain at the maximum force of the tensile test (Ag of ISO 6892-1), in %.
    node.create_property("uniform_elongation", 0.0, widget_type="float")
    # Rows of [equivalent plastic strain, true stress MPa]; the first row is the yield point.
    node.create_property("flow_curve", [], widget_type="curve")
    # 0: not set. It depends on the element size, so no preset has one.
    node.create_property("failure_strain", 0.0, widget_type="float")
    # Off by default, because deleting elements needs a calibrated failure model.
    node.create_property("enable_fracture", False, widget_type="checkbox")
    node.create_property("failure_model", FAILURE_MODELS[0], widget_type="combo", items=FAILURE_MODELS)
    # Rows of [stress triaxiality, equivalent plastic strain at fracture].
    node.create_property("fracture_curve", [list(row) for row in DEFAULT_FRACTURE_CURVE], widget_type="curve")
    node.create_property("damage_exponent", 2.0, widget_type="float")
    node.create_property("principal_strain_limit", 0.30, widget_type="float")
    # Cowper-Symonds; both 0: no effect of the strain rate.
    node.create_property("strain_rate_c", 0.0, widget_type="float")
    node.create_property("strain_rate_p", 0.0, widget_type="float")


# -- curves -------------------------------------------------------------------

def _curve_rows(value: Any, *, name: str) -> tuple[list[float], list[float]]:
    """Validate a list of [x, y] rows; return (xs, ys) or raise ValueError."""
    rows = [row for row in (value or []) if row is not None]
    try:
        pairs = [(float(row[0]), float(row[1])) for row in rows]
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{name} must contain numeric pairs.") from exc
    if len(pairs) < 2:
        raise ValueError(f"{name} needs at least two points.")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in pairs):
        raise ValueError(f"{name} values must be finite.")
    xs = [x for x, _ in pairs]
    if any(right <= left for left, right in zip(xs, xs[1:])):
        raise ValueError(f"{name} abscissae must be strictly increasing.")
    return xs, [y for _, y in pairs]


def flow_curve_values(value: Any) -> tuple[list[float], list[float]]:
    """(plastic strains, true stresses MPa) of a flow curve, validated."""
    strains, stresses = _curve_rows(value, name="The flow curve")
    if strains[0] != 0.0:
        raise ValueError("The flow curve must start at zero plastic strain (the yield point).")
    if stresses[0] <= 0.0 or any(right < left for left, right in zip(stresses, stresses[1:])):
        raise ValueError("Flow stresses must be positive and must not decrease.")
    return strains, stresses


def fracture_curve_values(value: Any) -> tuple[list[float], list[float]]:
    """(triaxialities, failure strains) of a fracture locus, validated."""
    triaxialities, strains = _curve_rows(value, name="The fracture curve")
    if any(strain <= 0.0 for strain in strains):
        raise ValueError("Failure strains of the fracture curve must be positive.")
    return triaxialities, strains


def tensile_test_curve(youngs_modulus: float, yield_strength: float, tensile_strength: float,
                       uniform_elongation: float) -> tuple[list[float], list[float]]:
    """Flow curve of Voce through the yield point and the maximum force of a tensile test.

    Up to the maximum force the strain is uniform, so its true stress and strain follow from the
    engineering values. There the force has its maximum, so the slope of the true stress equals the
    true stress (Considere). Together with the yield point this fixes the three constants of
    yield + Q (1 - exp(-C eps)). The law saturates, so it does not extrapolate the hardening of the
    first percents to the strain of a fold as a tangent modulus does.
    """
    if tensile_strength <= yield_strength:
        raise ValueError("The tensile strength must be greater than the yield strength.")
    if uniform_elongation <= 0.0:
        raise ValueError("The uniform elongation must be greater than zero.")
    elongation = uniform_elongation / 100.0
    stress = tensile_strength * (1.0 + elongation)
    strain = math.log(1.0 + elongation) - stress / youngs_modulus
    slope = stress / (1.0 - stress / youngs_modulus)  # against the plastic strain
    gain = stress - yield_strength
    ratio = slope * strain / gain
    if strain <= 0.0 or not 0.0 < ratio < 1.0:
        raise ValueError(
            "The uniform elongation does not fit the yield and tensile strength. Check the values, "
            "or enter a flow curve."
        )
    low, high = 1.0e-9, 700.0
    for _ in range(100):  # x / (exp(x) - 1) falls from 1 to 0
        middle = 0.5 * (low + high)
        low, high = (middle, high) if middle / math.expm1(middle) > ratio else (low, middle)
    rate = low / strain
    q = gain / -math.expm1(-low)
    return list(_CURVE_STRAINS), [yield_strength - q * math.expm1(-rate * x) for x in _CURVE_STRAINS]


# -- material card ------------------------------------------------------------

def _numbers(node: SettingsBlock, labels: dict[str, str]) -> list[float]:
    """The values of *labels* {setting: name on screen}; each must be zero or greater."""
    values = []
    for name, label in labels.items():
        try:
            value = float(node.get_property(name) or 0.0)
        except (TypeError, ValueError) as exc:
            raise StudyError(f"{label} must be a number.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise StudyError(f"{label} must be a number of zero or more.")
        values.append(value)
    return values


def _hardening(node: SettingsBlock, youngs_modulus: float) -> dict[str, Any]:
    """Yield strength and either the tangent modulus or the flow curve."""
    law = str(node.get_property("hardening_law"))
    yield_strength, tangent, tensile, elongation = _numbers(node, {
        "yield_strength": "Yield strength", "tangent_modulus": "Tangent modulus",
        "tensile_strength": "Tensile strength", "uniform_elongation": "Uniform elongation",
    })
    if law == "Flow curve":
        strains, stresses = flow_curve_values(node.get_property("flow_curve"))
    elif yield_strength == 0.0:
        return {"yield_strength": 0.0, "tangent_modulus": 0.0}
    elif law == "Tensile test":
        strains, stresses = tensile_test_curve(youngs_modulus, yield_strength, tensile, elongation)
    elif tangent >= youngs_modulus:
        raise ValueError("Tangent modulus must be smaller than Young's modulus.")
    else:
        return {"yield_strength": yield_strength, "tangent_modulus": tangent}
    return {
        "yield_strength": stresses[0], "tangent_modulus": 0.0,
        "plastic_strain_curve": strains, "flow_stress_curve_mpa": stresses,
    }


def _failure(node: SettingsBlock) -> dict[str, Any]:
    """The failure model that deletes elements."""
    model = str(node.get_property("failure_model"))
    if model not in FAILURE_MODELS:
        raise ValueError(f"Unknown failure model {model!r}. Choose {', '.join(FAILURE_MODELS)}.")
    if model == "Plastic strain":
        if _numbers(node, {"failure_strain": "Failure strain"}) == [0.0]:
            raise ValueError("Deleting failed elements needs a failure strain.")
        return {"failure_model": model}
    if model == "Principal strain":
        limit, = _numbers(node, {"principal_strain_limit": "Principal strain limit"})
        if limit == 0.0:
            raise ValueError("The principal strain limit must be greater than zero.")
        return {"failure_model": model, "principal_strain_limit": limit}
    triaxialities, strains = fracture_curve_values(node.get_property("fracture_curve"))
    exponent, = _numbers(node, {"damage_exponent": "Damage exponent"})
    if exponent < 1.0:
        raise ValueError("The damage exponent must be at least 1.")
    return {
        "failure_model": model, "damage_exponent": exponent,
        "fracture_curve": [[x, y] for x, y in zip(triaxialities, strains)],
    }


def impact_material_payload(node: SettingsBlock, elastic: tuple[float, float, float]) -> dict[str, Any]:
    """Material card for the crash solver. ``elastic`` is (E, nu, rho) of the part's material, as
    FEA uses it. A yield strength of zero gives an elastic material.
    """
    youngs_modulus, poissons_ratio, density = elastic
    failure_strain, rate_c, rate_p = _numbers(node, {
        "failure_strain": "Failure strain", "strain_rate_c": "Cowper-Symonds C", "strain_rate_p": "Cowper-Symonds p",
    })
    if (rate_c == 0.0) != (rate_p == 0.0):
        raise StudyError("Cowper-Symonds C and p must both be positive, or both zero.")
    fracture = as_bool(node.get_property("enable_fracture"))
    try:
        hardening = _hardening(node, youngs_modulus)
        elastic_only = hardening["yield_strength"] == 0.0
        if fracture and elastic_only:
            raise ValueError("Deleting failed elements needs a yield strength greater than zero.")
        failure = _failure(node) if fracture else {"failure_model": None}
    except ValueError as exc:
        raise StudyError(str(exc)) from exc
    return {
        "E": youngs_modulus,
        "nu": poissons_ratio,
        "rho": density,
        **hardening,
        "material_model": "elastic" if elastic_only else "plastic",
        "failure_strain": 0.0 if elastic_only else failure_strain,
        "enable_fracture": fracture,
        **failure,
        "strain_rate_c": 0.0 if elastic_only else rate_c,
        "strain_rate_p": 0.0 if elastic_only else rate_p,
        "preset_name": node.get_property("preset"),
    }
