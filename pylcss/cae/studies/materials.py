# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Part materials: elastic constants, optional plasticity, impact card."""

from __future__ import annotations

import math
from typing import Any

from .crash_materials import (
    CRASH_MATERIAL_PRESETS,
    IMPACT_MATERIAL_PRESETS,
    add_impact_material_properties,
    impact_material_payload,
    preset_flow_curve,
)
from .fem_helpers import MATERIAL_DATABASE
from .settings import SettingsBlock, StudyError

MATERIAL_PRESETS = tuple(
    dict.fromkeys(list(MATERIAL_DATABASE.keys()) + list(IMPACT_MATERIAL_PRESETS))
)
# Settings a preset owns; editing one of them switches the material to Custom.
PRESET_OWNED_PROPERTIES = frozenset(
    {
        "youngs_modulus",
        "poissons_ratio",
        "density",
        "yield_strength",
        "tangent_modulus",
        "failure_strain",
        "strain_rate_c",
        "strain_rate_p",
        "hardening_law",
        "flow_curve",
    }
)


_PRESET_KEY_MAP: dict[str, str] = {
    "youngs_modulus": "E",
    "poissons_ratio": "nu",
    "density": "rho",
    "yield_strength": "yield_strength",
    "tangent_modulus": "tangent_modulus",
    "failure_strain": "failure_strain",
    "strain_rate_c": "strain_rate_c",
    "strain_rate_p": "strain_rate_p",
}
_PRESET_OPTIONAL_FIELDS = (
    "yield_strength",
    "tangent_modulus",
    "failure_strain",
    "strain_rate_c",
    "strain_rate_p",
)


def _preset_values(preset: Any) -> dict[str, Any]:
    if not preset or preset == "Custom":
        return {}
    return CRASH_MATERIAL_PRESETS.get(preset, MATERIAL_DATABASE.get(preset, {}))


def _same_number(first: Any, second: Any) -> bool:
    try:
        a = float(first)
        b = float(second)
    except (TypeError, ValueError):
        return first == second
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-18)


# FEA material law: linear elastic, bilinear, or multi-linear tabular hardening.
FEA_PLASTICITY_MODELS = (
    "Linear Elastic",
    "Bilinear Isotropic Hardening",
    "Tabular Plasticity",
)
FEA_ELASTICITY_MODELS = (
    "Isotropic",
    "Engineering Constants",
    "Orthotropic",
    "Lamina",
    "Anisotropic",
    "Hyperelastic",
)
FEA_HYPERELASTIC_MODELS = (
    "Neo-Hookean",
    "Mooney-Rivlin",
    "Yeoh",
    "Ogden",
    "Arruda-Boyce",
    "Polynomial",
    "Reduced Polynomial",
)
FEA_HARDENING_LAWS = ("Isotropic", "Kinematic", "Combined")
# Basis of the FEA safety factor: yield for ductile metals; tensile/compressive
# strengths for brittle materials; ply criteria for orthotropic/composite laminates.
FAILURE_CRITERIA = (
    "Von Mises (Ductile)",
    "Maximum Principal Stress (Brittle)",
    "Mohr-Coulomb (Brittle)",
    "Tsai-Wu (Composite)",
    "Tsai-Hill (Composite)",
    "Hashin (Composite)",
    "Max Stress (Composite)",
)


class MaterialSettings(SettingsBlock):
    """Material of one part. Units: MPa, tonne/mm^3."""

    KIND = "material"
    TITLE = "Material"

    def declare(self) -> None:
        self.create_property("preset", "Steel (Structural)", widget_type="combo", items=MATERIAL_PRESETS)
        self.create_property("elasticity_model", "Isotropic", widget_type="combo", items=FEA_ELASTICITY_MODELS)
        self.create_property("youngs_modulus", 210000.0, widget_type="float")
        self.create_property("poissons_ratio", 0.3, widget_type="float")
        self.create_property("density", 7.85e-9, widget_type="float")
        # Engineering Constants / Orthotropic / Lamina moduli
        self.create_property("E1", 140000.0, widget_type="float")
        self.create_property("E2", 10000.0, widget_type="float")
        self.create_property("E3", 10000.0, widget_type="float")
        self.create_property("nu12", 0.3, widget_type="float")
        self.create_property("nu13", 0.3, widget_type="float")
        self.create_property("nu23", 0.4, widget_type="float")
        self.create_property("G12", 5000.0, widget_type="float")
        self.create_property("G13", 5000.0, widget_type="float")
        self.create_property("G23", 3500.0, widget_type="float")
        # Optional temperature-dependent elastic table [(E, nu, T), ...]
        self.create_property("elastic_table", [], widget_type="curve")
        # Hyperelastic parameters
        self.create_property("hyperelastic_model", "Neo-Hookean", widget_type="combo", items=FEA_HYPERELASTIC_MODELS)
        self.create_property("hyperelastic_order", 1, widget_type="int")
        self.create_property("hyperelastic_coeffs", "0.5, 0.02", widget_type="text")
        # Yield & Plasticity
        self.create_property("yield_strength", 0.0, widget_type="float")
        self.create_property("tangent_modulus", 0.0, widget_type="float")
        self.create_property("plasticity", "Linear Elastic", widget_type="combo", items=FEA_PLASTICITY_MODELS)
        self.create_property("plastic_hardening", "Isotropic", widget_type="combo", items=FEA_HARDENING_LAWS)
        self.create_property("plastic_table", [], widget_type="curve")
        # Thermal properties (mm-N-s-C-mW consistent: k in mW/(mm*K) or W/(m*K), cp in mJ/(tonne*K))
        self.create_property("thermal_expansion", 0.0, widget_type="float")
        self.create_property("expansion_zero_temp", 20.0, widget_type="float")
        self.create_property("thermal_conductivity", 0.0, widget_type="float")
        self.create_property("specific_heat", 0.0, widget_type="float")
        # Rayleigh Damping
        self.create_property("damping_alpha", 0.0, widget_type="float")
        self.create_property("damping_beta", 0.0, widget_type="float")
        # Material Orientation (linked to named CoordinateSystem or custom)
        self.create_property("orientation_csys", "", widget_type="text")
        # Failure criteria & strengths
        self.create_property("failure_criterion", FAILURE_CRITERIA[0], widget_type="combo", items=FAILURE_CRITERIA)
        self.create_property("tensile_strength", 0.0, widget_type="float")
        self.create_property("compressive_strength", 0.0, widget_type="float")
        # Composite ply allowable strengths
        self.create_property("comp_xt", 1500.0, widget_type="float")
        self.create_property("comp_xc", 1200.0, widget_type="float")
        self.create_property("comp_yt", 50.0, widget_type="float")
        self.create_property("comp_yc", 200.0, widget_type="float")
        self.create_property("comp_s12", 70.0, widget_type="float")
        add_impact_material_properties(self)

    def update(self, values: dict[str, Any]) -> list[str]:
        """Apply ``preset`` first so explicit property overrides are preserved."""
        if "preset" in values:
            ordered = {"preset": values["preset"]}
            for name, value in values.items():
                if name != "preset":
                    ordered[name] = value
            return super().update(ordered)
        return super().update(values)

    def set_property(self, name: str, value: Any, push_undo: bool = True) -> None:
        super().set_property(name, value, push_undo=push_undo)
        if name == "preset" and value != "Custom":
            values = _preset_values(value)
            for field, key in (("youngs_modulus", "E"), ("poissons_ratio", "nu"), ("density", "rho")):
                if key in values:
                    super().set_property(field, float(values[key]))
            for field in _PRESET_OPTIONAL_FIELDS:
                if field in values:
                    super().set_property(field, float(values[field]))
                elif self.has_property(field):
                    super().set_property(field, self._specs[field].default)
            if self.has_property("flow_curve"):
                curve = preset_flow_curve(value)
                super().set_property("flow_curve", curve)
                super().set_property("hardening_law", "Flow curve" if curve else "Bilinear")
            return
        if name in ("flow_curve", "hardening_law"):
            preset = self.get_property("preset")
            curve = preset_flow_curve(preset)
            expected = curve if name == "flow_curve" else ("Flow curve" if curve else "Bilinear")
            if preset != "Custom" and value != expected:
                super().set_property("preset", "Custom")
            return
        if name in PRESET_OWNED_PROPERTIES:
            preset = self.get_property("preset")
            values = _preset_values(preset)
            key = _PRESET_KEY_MAP.get(name, name)
            if key in values and not _same_number(value, values[key]):
                super().set_property("preset", "Custom")

    def elastic_constants(self) -> tuple[float, float, float]:
        try:
            E = float(self.get_property("youngs_modulus"))
            nu = float(self.get_property("poissons_ratio"))
            rho = float(self.get_property("density"))
        except (TypeError, ValueError) as exc:
            raise StudyError("Material properties must be numeric.") from exc
        if not all(math.isfinite(value) for value in (E, nu, rho)):
            raise StudyError("Material properties must be finite numbers.")
        if E <= 0.0:
            raise StudyError("Young's modulus must be greater than zero.")
        if not (-1.0 < nu < 0.5):
            raise StudyError("Poisson's ratio must be between -1 and 0.5 (exclusive).")
        if rho <= 0.0:
            raise StudyError("Density must be greater than zero.")
        return E, nu, rho

    def structural_payload(self) -> dict[str, Any]:
        """Material dictionary for CalculiX and topology optimization."""
        elast_model = str(self.get_property("elasticity_model") or "Isotropic").strip()
        E, nu, rho = self.elastic_constants()
        try:
            sigma_y = float(self.get_property("yield_strength") or 0.0)
            Et = float(self.get_property("tangent_modulus") or 0.0)
        except (TypeError, ValueError) as exc:
            raise StudyError("Yield strength and tangent modulus must be numeric.") from exc
        if sigma_y < 0.0 or Et < 0.0:
            raise StudyError("Yield strength and tangent modulus cannot be negative.")
        if sigma_y > 0.0 and Et >= E:
            raise StudyError("Tangent modulus must be smaller than Young's modulus.")
        plast_mode = str(self.get_property("plasticity") or "Linear Elastic")
        plastic_table = list(self.get_property("plastic_table") or [])
        plastic = plast_mode in {"Bilinear Isotropic Hardening", "Tabular Plasticity"}
        if plast_mode == "Bilinear Isotropic Hardening" and sigma_y <= 0.0:
            raise StudyError("Bilinear isotropic hardening needs a yield strength greater than zero.")
        if plast_mode == "Tabular Plasticity" and not plastic_table:
            raise StudyError("Tabular plasticity needs at least one (stress, plastic strain) point.")
        payload: dict[str, Any] = {
            "name": str(self.get_property("preset") or "Custom"),
            "elasticity_model": elast_model,
            "E": E,
            "nu": nu,
            "rho": rho,
            "plastic": plastic,
            "plastic_hardening": str(self.get_property("plastic_hardening") or "Isotropic"),
        }
        if plast_mode == "Tabular Plasticity":
            payload["plastic_table"] = plastic_table
        if sigma_y > 0.0:
            payload["yield_strength"] = sigma_y
            payload["tangent_modulus"] = Et
        if elast_model in {"Engineering Constants", "Lamina"}:
            for key in ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13", "G23"):
                payload[key] = float(self.get_property(key))
        elif elast_model == "Hyperelastic":
            raw_c = self.get_property("hyperelastic_coeffs")
            if isinstance(raw_c, str):
                coeffs = [float(tok.strip()) for tok in raw_c.split(",") if tok.strip()]
            else:
                coeffs = [float(v) for v in (raw_c or ())]
            payload["hyperelastic_model"] = str(self.get_property("hyperelastic_model") or "Neo-Hookean")
            payload["hyperelastic_order"] = int(self.get_property("hyperelastic_order") or 1)
            payload["hyperelastic_coeffs"] = coeffs
        elastic_table = list(self.get_property("elastic_table") or [])
        if elastic_table:
            payload["elastic_table"] = elastic_table
        for tkey in ("thermal_expansion", "thermal_conductivity", "specific_heat", "damping_alpha", "damping_beta"):
            val = float(self.get_property(tkey) or 0.0)
            if val != 0.0:
                payload[tkey] = val
        if payload.get("thermal_expansion"):
            payload["expansion_zero_temp"] = float(self.get_property("expansion_zero_temp") or 20.0)
        csys_name = str(self.get_property("orientation_csys") or "").strip()
        if csys_name:
            payload["orientation_csys"] = csys_name
        criterion = str(self.get_property("failure_criterion") or FAILURE_CRITERIA[0])
        if criterion.endswith("(Brittle)"):
            try:
                tensile = float(self.get_property("tensile_strength") or 0.0)
                compressive = float(self.get_property("compressive_strength") or 0.0)
            except (TypeError, ValueError) as exc:
                raise StudyError("Tensile and compressive strength must be numeric.") from exc
            if tensile <= 0.0:
                raise StudyError(f"{criterion} needs a tensile strength greater than zero.")
            if criterion.startswith("Mohr") and compressive <= 0.0:
                raise StudyError("Mohr-Coulomb needs a compressive strength greater than zero.")
            payload["failure_criterion"] = criterion
            payload["tensile_strength"] = tensile
            if compressive > 0.0:
                payload["compressive_strength"] = compressive
        elif criterion.endswith("(Composite)"):
            payload["failure_criterion"] = criterion
            payload["composite_strengths"] = {
                "Xt": float(self.get_property("comp_xt") or 1500.0),
                "Xc": float(self.get_property("comp_xc") or 1200.0),
                "Yt": float(self.get_property("comp_yt") or 50.0),
                "Yc": float(self.get_property("comp_yc") or 200.0),
                "S12": float(self.get_property("comp_s12") or 70.0),
            }
        return payload

    def impact_payload(self) -> dict[str, Any]:
        """Material card for the OpenCourant explicit solver."""
        payload = impact_material_payload(self, elastic=self.elastic_constants())
        if payload is None:
            raise StudyError(self.get_error() or "Invalid impact material.")
        return payload
