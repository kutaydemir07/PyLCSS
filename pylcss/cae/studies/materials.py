# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Part materials: elastic constants, optional plasticity, impact card."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from pylcss.input_values import as_bool

from .crash_materials import (
    CRASH_MATERIAL_PRESETS,
    HARDENING_INPUTS,
    IMPACT_MATERIAL_PRESETS,
    RENAMED_PRESETS,
    add_impact_material_properties,
    impact_material_payload,
)
from .elasticity import DIRECTIONAL_ELASTICITY_MODELS, declare_elasticity, elastic_constants, isotropic_constants
from .fem_helpers import MATERIAL_DATABASE
from .settings import SettingsBlock, StudyError, require_number
from .value_labels import MATERIAL_LABELS

MATERIAL_PRESETS = tuple(
    dict.fromkeys(list(MATERIAL_DATABASE.keys()) + list(IMPACT_MATERIAL_PRESETS))
)
# Settings a preset owns, with their names in the preset; editing one of them switches the material
# to Custom.
_PRESET_KEYS = {
    "youngs_modulus": "E",
    "poissons_ratio": "nu",
    "density": "rho",
    "yield_strength": "yield_strength",
    "thermal_expansion": "alpha",
    "thermal_conductivity": "k",
    "specific_heat": "cp",
    "tensile_strength": "tensile_strength",
    "uniform_elongation": "uniform_elongation",
    "tangent_modulus": "tangent_modulus",
    "hardening_law": "hardening_law",
    "flow_curve": "flow_curve",
    "strain_rate_c": "strain_rate_c",
    "strain_rate_p": "strain_rate_p",
}
_THERMAL_VALUES = ("thermal_expansion", "thermal_conductivity", "specific_heat")
PRESET_OWNED_PROPERTIES = frozenset(_PRESET_KEYS)


def _preset_values(preset: Any) -> dict[str, Any]:
    if not preset or preset == "Custom":
        return {}
    return {**MATERIAL_DATABASE.get(preset, {}), **CRASH_MATERIAL_PRESETS.get(preset, {})}


def _same_value(first: Any, second: Any) -> bool:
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
# Temperature tables of the material, rows of (temperature °C, value).
TEMPERATURE_TABLE_KEYS = (
    "youngs_modulus_table",
    "poissons_ratio_table",
    "expansion_table",
    "conductivity_table",
    "specific_heat_table",
    "density_table",
)

# Temperature tables of the directional expansion and conductivity along the
# material axes, rows of (temperature °C, value 1, value 2, value 3).
DIRECTIONAL_TEMPERATURE_TABLE_KEYS = (
    "expansion_ortho_table",
    "conductivity_ortho_table",
)


def temperature_table(raw: Any, label: str, *, positive: bool) -> list[list[float]]:
    """CalculiX rows (value, temperature) of a (temperature, value) table, by temperature."""
    rows: list[tuple[float, float]] = []
    for row in raw or []:
        try:
            temp, value = float(row[0]), float(row[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise StudyError(f"{label} table: every row needs a temperature and a value.") from exc
        if not (math.isfinite(temp) and math.isfinite(value)):
            raise StudyError(f"{label} table: every entry must be a finite number.")
        if positive and value <= 0.0:
            raise StudyError(f"{label} table: every value must be greater than zero.")
        rows.append((temp, value))
    rows.sort()
    for (t0, _), (t1, _) in zip(rows, rows[1:]):
        if t1 <= t0:
            raise StudyError(f"{label} table: temperature {t0:g} °C appears twice.")
    return [[value, temp] for temp, value in rows]


def directional_temperature_table(raw: Any, label: str, *, positive: bool) -> list[list[float]]:
    """CalculiX rows (v1, v2, v3, temperature) of a (temperature, v1, v2, v3) table."""
    rows: list[tuple[float, float, float, float]] = []
    for row in raw or []:
        try:
            temp, *values = (float(row[column]) for column in range(4))
        except (TypeError, ValueError, IndexError) as exc:
            raise StudyError(f"{label} table: every row needs a temperature and three values.") from exc
        if not all(math.isfinite(v) for v in (temp, *values)):
            raise StudyError(f"{label} table: every entry must be a finite number.")
        if positive and min(values) <= 0.0:
            raise StudyError(f"{label} table: every value must be greater than zero.")
        rows.append((temp, *values))
    rows.sort()
    for first, second in zip(rows, rows[1:]):
        if second[0] <= first[0]:
            raise StudyError(f"{label} table: temperature {first[0]:g} °C appears twice.")
    return [[*values, temp] for temp, *values in rows]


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
        declare_elasticity(self)
        self.create_property("density", 7.85e-9, widget_type="float")
        # Optional temperature-dependent elastic table [(E, nu, T), ...]
        self.create_property("elastic_table", [], widget_type="curve")
        # Yield & Plasticity
        self.create_property("yield_strength", 0.0, widget_type="float")
        self.create_property("tangent_modulus", 0.0, widget_type="float")
        self.create_property("plasticity", "Linear Elastic", widget_type="combo", items=FEA_PLASTICITY_MODELS)
        self.create_property("plastic_hardening", "Isotropic", widget_type="combo", items=FEA_HARDENING_LAWS)
        self.create_property("plastic_table", [], widget_type="curve")
        # Thermal properties (mm-N-s-C-mW consistent: k in mW/(mm*K) or W/(m*K), cp in mJ/(tonne*K))
        steel = MATERIAL_DATABASE["Steel (Structural)"]
        self.create_property("thermal_expansion", steel["alpha"], widget_type="float")
        self.create_property("expansion_zero_temp", 20.0, widget_type="float")
        self.create_property("thermal_conductivity", steel["k"], widget_type="float")
        self.create_property("specific_heat", steel["cp"], widget_type="float")
        # Directional expansion and conductivity along the material axes 1, 2, 3
        # of an orthotropic, anisotropic or lamina material; they replace the
        # single values above.
        self.create_property("directional_thermal", False, widget_type="bool")
        for axis in "123":
            self.create_property(f"thermal_expansion_{axis}", 0.0, widget_type="float")
            self.create_property(f"thermal_conductivity_{axis}", 0.0, widget_type="float")
        # Temperature-dependent values, rows of (temperature °C, value) in the
        # units of the fields above, density in kg/m³ as the form shows it; a
        # table replaces the constant. CalculiX interpolates linearly and
        # holds the end values outside the table.
        for key in TEMPERATURE_TABLE_KEYS + DIRECTIONAL_TEMPERATURE_TABLE_KEYS:
            self.create_property(key, [], widget_type="curve")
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
            if values["preset"] == "Custom":
                # Files without a thermal value mean none; those of the presets came later.
                ordered.update(dict.fromkeys(_THERMAL_VALUES, 0.0))
            for name, value in values.items():
                if name != "preset":
                    ordered[name] = value
            return super().update(ordered)
        return super().update(values)

    def set_property(self, name: str, value: Any, push_undo: bool = True) -> None:
        super().set_property(name, value, push_undo=push_undo)
        values = _preset_values(value if name == "preset" else self.get_property("preset"))
        if name == "elasticity_model" and value != "Isotropic":
            super().set_property("preset", "Custom")
        elif name == "preset" and value != "Custom":
            super().set_property("elasticity_model", "Isotropic")
            for owned, key in _PRESET_KEYS.items():
                if key in values:
                    super().set_property(owned, copy.deepcopy(values[key]))
                elif owned in _THERMAL_VALUES:
                    super().set_property(owned, 0.0)
                elif key not in {"E", "nu", "rho"}:
                    super().set_property(owned, copy.deepcopy(self._specs[owned].default))
        elif _PRESET_KEYS.get(name) in values and not _same_value(value, values[_PRESET_KEYS[name]]):
            super().set_property("preset", "Custom")

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.get_property("preset") == "Custom":
            data["settings"].update({name: self.get_property(name) for name in _THERMAL_VALUES})
        if self.get_property("enable_fracture"):
            # An older file without this entry means 0.20.
            data["settings"]["failure_strain"] = self.get_property("failure_strain")
        return data

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Carry over the settings of an older file; returns what changed, for the user."""
        notes = []
        fracture = as_bool(saved.get("enable_fracture"))
        name = str(saved.get("preset") or "")
        preset = RENAMED_PRESETS.get(name, name)
        isotropic = saved.get("elasticity_model", "Isotropic") == "Isotropic"
        values = (CRASH_MATERIAL_PRESETS.get(preset) or {}) if isotropic else {}
        if values and (preset != name or any(
            key in values and owned in saved and not _same_value(saved[owned], values[key])
            for owned, key in _PRESET_KEYS.items()
        )):
            self.set_property("preset", preset)
            self.set_property("tangent_modulus", saved.get("tangent_modulus") or 0.0)  # FEA reads it
            if not fracture:
                self.set_property("failure_strain", 0.0)
            notes.append(
                f"{MATERIAL_LABELS.get(preset, preset)} now has published test data. A new run gives other results."
            )
        if fracture and "failure_strain" not in saved:
            self.set_property("failure_strain", 0.20)  # the default of older releases
        if saved.get("strain_rate_sensitive") is False:
            self.set_property("strain_rate_c", 0.0)
            self.set_property("strain_rate_p", 0.0)
        lot = str(saved.get("material_lot_id") or "").strip()
        report = str(saved.get("validation_report_path") or "").strip()
        if lot or report:
            entries = ", ".join(entry for entry in (lot and f"lot {lot}", report) if entry)
            notes.append(f"The material no longer stores a test report. The file held: {entries}.")
        return notes

    def has_thermal(self, quantity: str) -> bool:
        """Whether the material has an *expansion*, a *conductivity* or a *specific_heat*."""
        constant = quantity if quantity == "specific_heat" else f"thermal_{quantity}"
        if self.directional_thermal() and quantity != "specific_heat":
            return bool(self.get_property(f"{quantity}_ortho_table")) or any(
                self.get_property(f"{constant}_{axis}") for axis in "123")
        return bool(self.get_property(f"{quantity}_table") or self.get_property(constant))

    def depends_on_temperature(self) -> bool:
        return any(self.get_property(name) for name in (
            "elastic_table", *TEMPERATURE_TABLE_KEYS, *DIRECTIONAL_TEMPERATURE_TABLE_KEYS))

    def density(self) -> float:
        return require_number(self.get_property("density"), "Density", positive=True)

    def directional_thermal(self) -> bool:
        """Expansion and conductivity given per material axis (orthotropic)."""
        model = str(self.get_property("elasticity_model") or "Isotropic")
        return bool(self.get_property("directional_thermal")) and model in DIRECTIONAL_ELASTICITY_MODELS

    def structural_payload(self) -> dict[str, Any]:
        """Material dictionary for CalculiX and topology optimization."""
        elast_model = str(self.get_property("elasticity_model") or "Isotropic").strip()
        elastic = elastic_constants(self)
        E, nu, rho = elastic["E"], elastic["nu"], self.density()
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
        plastic = plast_mode != "Linear Elastic" and elast_model != "Hyperelastic"
        if plast_mode == "Bilinear Isotropic Hardening" and sigma_y <= 0.0:
            raise StudyError("Bilinear isotropic hardening needs a yield strength greater than zero.")
        if plast_mode == "Tabular Plasticity" and not plastic_table:
            raise StudyError("Tabular plasticity needs at least one (stress, plastic strain) point.")
        payload: dict[str, Any] = {
            "name": str(self.get_property("preset") or "Custom"),
            "elasticity_model": elast_model,
            **elastic,
            "rho": rho,
            "plastic": plastic,
            "plastic_hardening": str(self.get_property("plastic_hardening") or "Isotropic"),
        }
        if plast_mode == "Tabular Plasticity":
            payload["plastic_table"] = plastic_table
        if sigma_y > 0.0:
            payload["yield_strength"] = sigma_y
            payload["tangent_modulus"] = Et
        elastic_table = list(self.get_property("elastic_table") or [])
        modulus_rows = temperature_table(self.get_property("youngs_modulus_table"), "Young's modulus", positive=True)
        poisson_rows = temperature_table(self.get_property("poissons_ratio_table"), "Poisson's ratio", positive=False)
        if any(not -1.0 < value < 0.5 for value, _temp in poisson_rows):
            raise StudyError("Poisson's ratio table: every value must lie between -1 and 0.5.")
        if (modulus_rows or poisson_rows) and elast_model == "Isotropic" and not elastic_table:
            # *ELASTIC rows (E, nu, T) at every temperature of either table.
            # CalculiX interpolates each column linearly and holds the end
            # values, as np.interp does, so the merged rows give the same E(T)
            # and nu(T) as the two tables.
            temps = sorted({temp for _value, temp in modulus_rows} | {temp for _value, temp in poisson_rows})

            def at(rows: list[list[float]], constant: float) -> np.ndarray:
                if not rows:
                    return np.full(len(temps), constant)
                return np.interp(temps, [t for _v, t in rows], [v for v, _t in rows])

            elastic_table = [
                [float(e_value), float(nu_value), float(temp)]
                for e_value, nu_value, temp in zip(at(modulus_rows, E), at(poisson_rows, nu), temps)
            ]
            if sigma_y > 0.0 and Et >= min(row[0] for row in elastic_table):
                raise StudyError("Tangent modulus must be smaller than Young's modulus at every temperature.")
        if elastic_table:
            payload["elastic_table"] = elastic_table
        for tkey in ("thermal_expansion", "thermal_conductivity", "specific_heat"):
            val = float(self.get_property(tkey) or 0.0)
            if val != 0.0:
                payload[tkey] = val
        for key, label, positive in (
            ("expansion_table", "Thermal expansion", False),
            ("conductivity_table", "Thermal conductivity", True),
            ("specific_heat_table", "Specific heat", True),
            ("density_table", "Density", True),
        ):
            rows = temperature_table(self.get_property(key), label, positive=positive)
            if rows and key == "density_table":  # entered in kg/m³ like the density field
                rows = [[value * 1e-12, temp] for value, temp in rows]
            if rows:
                payload[key] = rows
        if self.directional_thermal():
            if payload.get("expansion_table") or payload.get("conductivity_table"):
                raise StudyError(
                    "Directional thermal values and a temperature table of expansion or "
                    "conductivity cannot be combined; clear one of them."
                )
            try:
                alphas = [float(self.get_property(f"thermal_expansion_{axis}") or 0.0) for axis in "123"]
                conductivities = [float(self.get_property(f"thermal_conductivity_{axis}") or 0.0) for axis in "123"]
            except (TypeError, ValueError) as exc:
                raise StudyError("Directional thermal values must be numeric.") from exc
            if not all(math.isfinite(v) for v in alphas + conductivities):
                raise StudyError("Directional thermal values must be finite.")
            payload.pop("thermal_expansion", None)
            payload.pop("thermal_conductivity", None)
            expansion_rows = directional_temperature_table(
                self.get_property("expansion_ortho_table"), "Directional thermal expansion", positive=False,
            )
            conductivity_rows = directional_temperature_table(
                self.get_property("conductivity_ortho_table"), "Directional thermal conductivity", positive=True,
            )
            # A table replaces the constants, as for a single value.
            if expansion_rows:
                payload["expansion_table"] = expansion_rows
                payload["thermal_expansion_ortho"] = True
            elif any(alphas):
                payload["thermal_expansion"] = alphas
            if conductivity_rows:
                payload["conductivity_table"] = conductivity_rows
                payload["conductivity_ortho"] = True
            elif any(conductivities):
                if min(conductivities) <= 0.0:
                    raise StudyError("Directional conductivity: k1, k2 and k3 must all be greater than zero.")
                payload["thermal_conductivity"] = conductivities
        if payload.get("thermal_expansion") or payload.get("expansion_table"):
            payload["expansion_zero_temp"] = float(self.get_property("expansion_zero_temp"))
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
                name: require_number(self.get_property(f"comp_{name.lower()}"), f"Composite strength {name}", positive=True)
                for name in ("Xt", "Xc", "Yt", "Yc", "S12")
            }
        return payload

    def reads_in_crash(self, name: str) -> bool:
        """Return whether the hardening law of a crash study reads this setting, or it is not about hardening."""
        hardening = {setting for settings in HARDENING_INPUTS.values() for setting in settings}
        return name not in hardening or name in HARDENING_INPUTS[str(self.get_property("hardening_law"))]

    def impact_payload(self) -> dict[str, Any]:
        """Material card for the OpenCourant explicit solver."""
        elastic = isotropic_constants(self)
        return impact_material_payload(self, (elastic["E"], elastic["nu"], self.density()))
