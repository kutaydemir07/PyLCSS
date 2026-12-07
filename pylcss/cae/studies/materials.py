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


# FEA material law: linear elastic, or yield with a bilinear hardening slope.
FEA_PLASTICITY_MODELS = ("Linear Elastic", "Bilinear Isotropic Hardening")


class MaterialSettings(SettingsBlock):
    """Material of one part. Units: MPa, tonne/mm^3."""

    KIND = "material"
    TITLE = "Material"

    def declare(self) -> None:
        self.create_property("preset", "Steel (Structural)", widget_type="combo", items=MATERIAL_PRESETS)
        self.create_property("youngs_modulus", 210000.0, widget_type="float")
        self.create_property("poissons_ratio", 0.3, widget_type="float")
        self.create_property("density", 7.85e-9, widget_type="float")
        # Yield is an allowable in a linear study. It becomes a bilinear
        # hardening law with FEA plasticity on, and always in an impact study.
        self.create_property("yield_strength", 0.0, widget_type="float")
        self.create_property("tangent_modulus", 0.0, widget_type="float")
        self.create_property("plasticity", "Linear Elastic", widget_type="combo", items=FEA_PLASTICITY_MODELS)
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
            self._dropped_flow_curve_preset: str | None = None
            values = _preset_values(value)
            for field, key in (("youngs_modulus", "E"), ("poissons_ratio", "nu"), ("density", "rho")):
                if key in values:
                    super().set_property(field, float(values[key]))
            for field in _PRESET_OPTIONAL_FIELDS:
                if field in values:
                    super().set_property(field, float(values[field]))
                elif self.has_property(field):
                    super().set_property(field, self._specs[field].default)
            return
        if name in PRESET_OWNED_PROPERTIES:
            preset = self.get_property("preset")
            values = _preset_values(preset)
            key = _PRESET_KEY_MAP.get(name, name)
            if key in values and not _same_number(value, values[key]):
                if values.get("plastic_strain_curve"):
                    self._dropped_flow_curve_preset = str(preset)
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
        plastic = str(self.get_property("plasticity") or "") == "Bilinear Isotropic Hardening"
        if plastic and sigma_y <= 0.0:
            raise StudyError("Bilinear isotropic hardening needs a yield strength greater than zero.")
        payload = {"name": str(self.get_property("preset") or "Custom"), "E": E, "nu": nu, "rho": rho,
                   "plastic": plastic}
        if sigma_y > 0.0:
            payload["yield_strength"] = sigma_y
            payload["tangent_modulus"] = Et
        return payload

    def impact_payload(self) -> dict[str, Any]:
        """Material card for the OpenCourant explicit solver."""
        payload = impact_material_payload(self, elastic=self.elastic_constants())
        if payload is None:
            raise StudyError(self.get_error() or "Invalid impact material.")
        dropped = getattr(self, "_dropped_flow_curve_preset", None)
        if dropped and self.get_property("preset") == "Custom":
            payload["_dropped_flow_curve_preset"] = dropped
        return payload
