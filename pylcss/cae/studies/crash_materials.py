# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Impact material presets, material cards and traceable coupon evidence."""

import json
import math
from pathlib import Path

from pylcss.cae.crash_utils import sha256_file
from pylcss.input_values import as_bool


# ─────────────────────────────────────────────────────────────────────────────
# Crash material presets (yield strength / tangent modulus added to base data)
# ─────────────────────────────────────────────────────────────────────────────

CRASH_MATERIAL_PRESETS = {
    # These are numerical starting values for workflow examples, not certified
    # material cards. Production crash models require coupon/rate calibration
    # for the actual alloy, temper, thickness, forming history, and failure law.
    # Preset name: {E [MPa], nu, rho [t/mm³], yield [MPa], H [MPa], eps_f,
    #               strain_rate_c [1/s], strain_rate_p}
    # Cowper-Symonds rate hardening: σ_y(ε̇) = σ_y0 · (1 + (ε̇/C)^(1/p)).
    # Defaults are the classical mild-steel/aluminum values from Jones (1989);
    "Custom": {
        "E": 210000.0,
        "nu": 0.30,
        "rho": 7.85e-9,
        "yield_strength": 250.0,
        "tangent_modulus": 2100.0,
        "failure_strain": 0.20,
        "strain_rate_c": 0.0,
        "strain_rate_p": 0.0,
    },
    "Steel (Structural A36)": {
        "E": 200000.0,
        "nu": 0.29,
        "rho": 7.85e-9,
        "yield_strength": 250.0,
        "tangent_modulus": 2000.0,
        "failure_strain": 0.20,
        "strain_rate_c": 40.0,
        "strain_rate_p": 5.0,
    },
    "Steel (High-Strength DP780)": {
        "E": 210000.0,
        "nu": 0.30,
        "rho": 7.85e-9,
        "yield_strength": 480.0,
        "tangent_modulus": 3000.0,
        "failure_strain": 0.15,
        "strain_rate_c": 200.0,
        "strain_rate_p": 5.0,
    },
    # Alternative DP780 concept card.
    "DP780 Dual-Phase": {
        "E": 210000.0,
        "nu": 0.28,
        "rho": 7.83e-9,
        "yield_strength": 560.0,
        "tangent_modulus": 1800.0,
        "failure_strain": 0.22,
        "strain_rate_c": 200.0,
        "strain_rate_p": 5.0,
    },
    "DP780 Saturating Curve (Concept)": {
        "E": 210000.0,
        "nu": 0.28,
        "rho": 7.83e-9,
        "yield_strength": 560.0,
        "tangent_modulus": 1800.0,
        "failure_strain": 0.22,
        "strain_rate_c": 0.0,
        "strain_rate_p": 0.0,
        # Concept-screening true-flow curve. It avoids extrapolating the
        # initial bilinear tangent through the very large local strains of a
        # folded shell. Replace it with lot/thickness/rate coupon data before
        # using the result for a safety decision.
        "plastic_strain_curve": [0.0, 0.02, 0.05, 0.10, 0.15, 0.22, 0.50, 25.0],
        "flow_stress_curve_mpa": [
            560.0,
            650.0,
            720.0,
            800.0,
            860.0,
            920.0,
            970.0,
            1000.0,
        ],
    },
    "Steel (Ultra-High UHSS 1500)": {
        "E": 210000.0,
        "nu": 0.30,
        "rho": 7.85e-9,
        "yield_strength": 1200.0,
        "tangent_modulus": 4000.0,
        "failure_strain": 0.08,
        "strain_rate_c": 800.0,
        "strain_rate_p": 5.0,
    },
    "Aluminum 6061-T6": {
        "E": 68900.0,
        "nu": 0.33,
        "rho": 2.70e-9,
        "yield_strength": 276.0,
        "tangent_modulus": 690.0,
        "failure_strain": 0.12,
        "strain_rate_c": 6500.0,
        "strain_rate_p": 4.0,
    },
    "Aluminum 5052-H32 (Crush)": {
        "E": 70300.0,
        "nu": 0.33,
        "rho": 2.68e-9,
        "yield_strength": 193.0,
        "tangent_modulus": 500.0,
        "failure_strain": 0.14,
        "strain_rate_c": 6500.0,
        "strain_rate_p": 4.0,
    },
}


def validate_material_dossier(
    report_path,
    *,
    expected_lot_id,
    configured_rate_min,
    configured_rate_max,
    rate_model_required,
    failure_model_required,
):
    """Validate a traceable JSON sidecar and its referenced coupon report."""
    source = Path(report_path) if report_path else None
    result = {
        "status": "fail",
        "reason": "A traceable JSON material validation dossier is required.",
        "validation_report_path": str(source) if source else "",
    }
    if source is None or not source.is_file():
        result["reason"] = "The material validation dossier file does not exist."
        return result
    result["validation_report_path"] = str(source.resolve())
    result["validation_report_sha256"] = sha256_file(source)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        result["reason"] = f"The material validation dossier is not valid JSON: {exc}"
        return result

    if not isinstance(payload, dict):
        result["reason"] = "The material validation dossier must be a JSON object."
        return result

    required = {
        "material_id",
        "test_standard",
        "lot_id",
        "thickness_mm",
        "rate_range_per_s",
        "temperature_c",
        "curve_source",
        "true_stress_plastic_strain_verified",
        "strain_rate_model_verified",
        "failure_model_verified",
        "coupon_report",
        "approved_by",
        "approval_date",
        "status",
    }
    missing = sorted(required - set(payload))
    if missing:
        result["reason"] = "Material dossier fields missing: " + ", ".join(missing)
        return result

    placeholders = {"", "required", "replace_with_test_id", "none", "null"}

    def meaningful(name):
        return str(payload.get(name, "")).strip().lower() not in placeholders

    try:
        rate_range = [float(value) for value in payload["rate_range_per_s"]]
        thickness = float(payload["thickness_mm"])
        temperature = float(payload["temperature_c"])
    except (TypeError, ValueError):
        result["reason"] = (
            "Material thickness, temperature, and rate range must be numeric."
        )
        return result
    if len(rate_range) != 2 or not all(math.isfinite(value) for value in rate_range):
        result["reason"] = "rate_range_per_s must contain two finite values."
        return result

    coupon_value = str(payload.get("coupon_report") or "").strip()
    coupon_path = Path(coupon_value).expanduser()
    if not coupon_path.is_absolute():
        coupon_path = source.parent / coupon_path
    evidence = {
        "declared_pass": (str(payload.get("status")).strip().lower() == "pass"),
        "identity_complete": all(
            meaningful(name)
            for name in (
                "material_id",
                "test_standard",
                "curve_source",
                "approved_by",
                "approval_date",
            )
        ),
        "lot_matches": (
            str(payload.get("lot_id")).strip() == str(expected_lot_id).strip()
        ),
        "physical_conditions_valid": (
            math.isfinite(thickness) and thickness > 0.0 and math.isfinite(temperature)
        ),
        "rate_range_covers_model": (
            rate_range[0] >= 0.0
            and rate_range[1] > rate_range[0]
            and rate_range[0] <= float(configured_rate_min)
            and rate_range[1] >= float(configured_rate_max)
        ),
        "true_curve_verified": (
            payload.get("true_stress_plastic_strain_verified") is True
        ),
        "rate_model_verified": (
            not rate_model_required or payload.get("strain_rate_model_verified") is True
        ),
        "failure_model_verified": (
            not failure_model_required or payload.get("failure_model_verified") is True
        ),
        "coupon_report_exists": coupon_path.is_file(),
    }
    result.update(
        {
            "material_id": payload.get("material_id"),
            "material_lot_id": payload.get("lot_id"),
            "test_standard": payload.get("test_standard"),
            "validated_rate_range_per_s": rate_range,
            "temperature_c": temperature,
            "thickness_mm": thickness,
            "coupon_report_path": (
                str(coupon_path.resolve()) if coupon_path.is_file() else coupon_value
            ),
            "coupon_report_sha256": (sha256_file(coupon_path)),
            "approved_by": payload.get("approved_by"),
            "approval_date": payload.get("approval_date"),
            "evidence": evidence,
        }
    )
    failed = [name for name, passed in evidence.items() if not passed]
    if failed:
        result["reason"] = "Material dossier evidence failed: " + ", ".join(failed)
        return result
    result["status"] = "pass"
    result["reason"] = "Traceable material-lot validation evidence verified."
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Impact material card
# ─────────────────────────────────────────────────────────────────────────────
# The impact material is part of the shared Material node rather than a node of
# its own: a part has one material, and splitting it in two meant the static and
# the impact study could silently disagree about the same steel. The property
# set and the payload below are unchanged; only where they are edited moved.

IMPACT_MATERIAL_PRESETS = tuple(CRASH_MATERIAL_PRESETS.keys())

HARDENING_LAWS = ("Bilinear", "Flow curve")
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


def preset_flow_curve(preset):
    """The preset's tabulated flow curve as [plastic strain, true stress MPa] rows."""
    values = CRASH_MATERIAL_PRESETS.get(preset) or {}
    strains = values.get("plastic_strain_curve")
    stresses = values.get("flow_stress_curve_mpa")
    if not strains or not stresses:
        return []
    return [[float(strain), float(stress)] for strain, stress in zip(strains, stresses)]


def _curve_rows(value, *, name):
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


def flow_curve_values(value):
    """(plastic strains, true stresses MPa) of a flow curve, validated."""
    strains, stresses = _curve_rows(value, name="The flow curve")
    if strains[0] != 0.0:
        raise ValueError("The flow curve must start at zero plastic strain (the yield point).")
    if stresses[0] <= 0.0 or any(right < left for left, right in zip(stresses, stresses[1:])):
        raise ValueError("Flow stresses must be positive and must not decrease.")
    return strains, stresses


def fracture_curve_values(value):
    """(triaxialities, failure strains) of a fracture locus, validated."""
    triaxialities, strains = _curve_rows(value, name="The fracture curve")
    if any(strain <= 0.0 for strain in strains):
        raise ValueError("Failure strains of the fracture curve must be positive.")
    return triaxialities, strains


def add_impact_material_properties(node) -> None:
    """Declare the plasticity, strain-rate and traceability settings."""
    node.create_property("hardening_law", HARDENING_LAWS[0], widget_type="combo", items=HARDENING_LAWS)
    # Rows of [equivalent plastic strain, true stress MPa]; the first row is the yield point.
    node.create_property("flow_curve", [], widget_type="curve")
    node.create_property("failure_strain", 0.20, widget_type="float")
    # Element deletion is unsafe without a calibrated failure model, so it
    # is deliberately opt-in.
    node.create_property("enable_fracture", False, widget_type="checkbox")
    node.create_property("failure_model", FAILURE_MODELS[0], widget_type="combo", items=FAILURE_MODELS)
    # Rows of [stress triaxiality, equivalent plastic strain at fracture].
    node.create_property("fracture_curve", [list(row) for row in DEFAULT_FRACTURE_CURVE], widget_type="curve")
    node.create_property("damage_exponent", 2.0, widget_type="float")
    node.create_property("principal_strain_limit", 0.30, widget_type="float")
    node.create_property("strain_rate_sensitive", True, widget_type="checkbox")
    node.create_property("strain_rate_c", 0.0, widget_type="float")
    node.create_property("strain_rate_p", 0.0, widget_type="float")
    # Traceability is deliberately separate from the material preset. Preset
    # values are engineering starting points, not a certification that the
    # exact sheet lot/thickness/rate range has been characterised.
    node.create_property(
        "validation_status",
        "Unvalidated",
        widget_type="combo",
        items=["Unvalidated", "Validated for this lot and rate range"],
    )
    node.create_property("material_lot_id", "", widget_type="text")
    node.create_property("validation_report_path", "", widget_type="file")
    node.create_property("validated_rate_min_per_s", 0.0, widget_type="float")
    node.create_property("validated_rate_max_per_s", 0.0, widget_type="float")


def impact_material_payload(node, *, elastic=None):
    """Build the impact material card from *node*'s properties.

    ``elastic`` carries the already-resolved (E, nu, rho) from the shared
    Material node. Impact presets supply example plasticity and flow curves;
    custom cards use explicit plasticity and rate fields. Both study types
    share the resolved elastic constants. Zero yield selects an elastic deck.
    """
    node.clear_error()
    preset = node.get_property("preset")
    if preset != "Custom" and preset in CRASH_MATERIAL_PRESETS:
        p = CRASH_MATERIAL_PRESETS[preset]
        E = p["E"]
        nu = p["nu"]
        rho = p["rho"]
        sy = p["yield_strength"]
        H = p["tangent_modulus"]
        ef = p["failure_strain"]
        if as_bool(node.get_property("strain_rate_sensitive")):
            src = float(p.get("strain_rate_c", 0.0) or 0.0)
            srp = float(p.get("strain_rate_p", 0.0) or 0.0)
        else:
            src = 0.0
            srp = 0.0
        plastic_strain_curve = p.get("plastic_strain_curve")
        flow_stress_curve_mpa = p.get("flow_stress_curve_mpa")
    else:
        try:
            # Elastic constants come from whatever the shared Material node
            # resolved -- its own preset or its custom fields -- so an impact
            # study and a static study on the same node cannot disagree about
            # E, nu or rho. Only plasticity is read from the impact fields.
            if elastic is not None:
                E, nu, rho = (float(value) for value in elastic)
            else:
                E = float(node.get_property("youngs_modulus"))
                nu = float(node.get_property("poissons_ratio"))
                rho = float(node.get_property("density"))
            sy = float(node.get_property("yield_strength"))
            H = float(node.get_property("tangent_modulus"))
            ef = float(node.get_property("failure_strain"))
        except (TypeError, ValueError):
            node.set_error("Impact material properties must be numeric.")
            return None
        if as_bool(node.get_property("strain_rate_sensitive")):
            try:
                src = float(node.get_property("strain_rate_c") or 0.0)
                srp = float(node.get_property("strain_rate_p") or 0.0)
            except (TypeError, ValueError):
                node.set_error("Strain-rate constants must be numeric.")
                return None
        else:
            src = 0.0
            srp = 0.0
        plastic_strain_curve = None
        flow_stress_curve_mpa = None
        if str(node.get_property("hardening_law") or "") == "Flow curve":
            try:
                plastic_strain_curve, flow_stress_curve_mpa = flow_curve_values(
                    node.get_property("flow_curve")
                )
            except ValueError as exc:
                node.set_error(str(exc))
                return None
            # The curve owns the yield point; a bilinear slope is not used.
            sy = flow_stress_curve_mpa[0]
            H = 0.0

    if elastic is not None:
        E, nu, rho = (float(value) for value in elastic)

    values = (E, nu, rho, sy, H, ef, src, srp)
    if not all(math.isfinite(float(value)) for value in values):
        node.set_error("Impact material properties must be finite numbers.")
        return None
    if E <= 0.0:
        node.set_error("Young's modulus must be greater than zero.")
        return None
    if not (-1.0 < nu < 0.5):
        node.set_error("Poisson's ratio must be between -1 and 0.5 (exclusive).")
        return None
    if rho <= 0.0:
        node.set_error("Density must be greater than zero.")
        return None
    if sy < 0.0:
        node.set_error("Yield strength cannot be negative.")
        return None
    if H < 0.0 or H >= E:
        node.set_error(
            "Tangent modulus must be non-negative and smaller than Young's modulus."
        )
        return None
    fracture_enabled = as_bool(node.get_property("enable_fracture"))
    failure_model = str(node.get_property("failure_model") or FAILURE_MODELS[0])
    if failure_model not in FAILURE_MODELS:
        failure_model = FAILURE_MODELS[0]
    failure = {}
    if fracture_enabled and sy == 0.0:
        node.set_error("Element deletion requires a positive yield strength.")
        return None
    if fracture_enabled and failure_model == "Plastic strain" and ef <= 0.0:
        node.set_error(
            "Failure strain must be greater than zero when fracture is enabled."
        )
        return None
    if fracture_enabled and failure_model == "Triaxiality curve (GISSMO)":
        try:
            triaxialities, strains = fracture_curve_values(node.get_property("fracture_curve"))
        except ValueError as exc:
            node.set_error(str(exc))
            return None
        try:
            exponent = float(node.get_property("damage_exponent"))
        except (TypeError, ValueError):
            node.set_error("The damage exponent must be numeric.")
            return None
        if not math.isfinite(exponent) or exponent < 1.0:
            node.set_error("The damage exponent must be at least 1.")
            return None
        failure = {
            "fracture_curve": [[x, y] for x, y in zip(triaxialities, strains)],
            "damage_exponent": exponent,
        }
    if fracture_enabled and failure_model == "Principal strain":
        try:
            limit = float(node.get_property("principal_strain_limit"))
        except (TypeError, ValueError):
            node.set_error("The principal strain limit must be numeric.")
            return None
        if not math.isfinite(limit) or limit <= 0.0:
            node.set_error("The principal strain limit must be greater than zero.")
            return None
        failure = {"principal_strain_limit": limit}
    if src < 0.0 or srp < 0.0:
        node.set_error("Strain-rate constants cannot be negative.")
        return None
    if (src == 0.0) != (srp == 0.0):
        node.set_error("Cowper-Symonds C and P must both be positive, or both zero.")
        return None
    if sy == 0.0:
        H = ef = src = srp = 0.0
        plastic_strain_curve = flow_stress_curve_mpa = None

    validation_label = str(node.get_property("validation_status") or "Unvalidated")
    lot_id = str(node.get_property("material_lot_id") or "").strip()
    report_value = str(node.get_property("validation_report_path") or "").strip()
    report_path = Path(report_value).expanduser() if report_value else None
    project_dir = getattr(node, "_project_dir", None)
    if report_path is not None and not report_path.is_absolute() and project_dir:
        report_path = Path(project_dir) / report_path
    try:
        rate_min = float(node.get_property("validated_rate_min_per_s") or 0.0)
        rate_max = float(node.get_property("validated_rate_max_per_s") or 0.0)
    except (TypeError, ValueError):
        rate_min = rate_max = 0.0
    validation_requested = validation_label.lower().startswith("validated")
    validation_inputs_complete = bool(
        validation_requested and lot_id and rate_min >= 0.0 and rate_max > rate_min
    )
    if validation_inputs_complete:
        validation = validate_material_dossier(
            report_path,
            expected_lot_id=lot_id,
            configured_rate_min=rate_min,
            configured_rate_max=rate_max,
            rate_model_required=src > 0.0 and srp > 0.0,
            failure_model_required=fracture_enabled,
        )
        validation["declared_status"] = validation_label
    elif validation_requested:
        validation = {
            "status": "fail",
            "declared_status": validation_label,
            "material_lot_id": lot_id,
            "validation_report_path": report_value,
            "validated_rate_range_per_s": [rate_min, rate_max],
            "reason": (
                "Select validated status, enter the matching material lot, "
                "a positive covered rate range, and a traceable JSON dossier."
            ),
        }
    else:
        validation = {
            "status": "unverified",
            "declared_status": validation_label,
            "material_lot_id": lot_id,
            "validation_report_path": report_value,
            "validated_rate_range_per_s": [rate_min, rate_max],
            "reason": (
                "The material card is suitable for concept screening only. "
                "No traceable coupon, lot, thickness, and strain-rate dossier "
                "was declared."
            ),
        }

    result = {
        "E": E,
        "nu": nu,
        "rho": rho,
        "yield_strength": sy,
        "tangent_modulus": H,
        "failure_strain": ef,
        "enable_fracture": fracture_enabled,
        "failure_model": failure_model if fracture_enabled else None,
        **failure,
        "material_model": "elastic" if sy == 0.0 else "plastic",
        # Cowper-Symonds (consumed by the OpenCourant deck writer; 0 = off).
        "strain_rate_c": src,
        "strain_rate_p": srp,
        "preset_name": preset,
        "validation": validation,
    }
    if plastic_strain_curve is not None:
        result["plastic_strain_curve"] = list(plastic_strain_curve)
        result["flow_stress_curve_mpa"] = list(flow_stress_curve_mpa)
    return result
