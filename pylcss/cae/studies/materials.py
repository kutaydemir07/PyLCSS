# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Part materials: elastic constants, optional plasticity, impact card."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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
# Stiffness entries of *ELASTIC, TYPE=ORTHO in CalculiX order. The defaults
# are isotropic steel (E 210 GPa, nu 0.3): lambda + 2 mu, lambda and mu.
ORTHO_STIFFNESS_KEYS = (
    "D1111", "D1122", "D2222", "D1133", "D2233", "D3333", "D1212", "D1313", "D2323",
)
_STEEL_LAMBDA = 210000.0 * 0.3 / (1.3 * 0.4)
_STEEL_MU = 210000.0 / 2.6
ORTHO_STIFFNESS_DEFAULTS = (
    _STEEL_LAMBDA + 2 * _STEEL_MU, _STEEL_LAMBDA, _STEEL_LAMBDA + 2 * _STEEL_MU,
    _STEEL_LAMBDA, _STEEL_LAMBDA, _STEEL_LAMBDA + 2 * _STEEL_MU, _STEEL_MU, _STEEL_MU, _STEEL_MU,
)
# The 21 entries of *ELASTIC, TYPE=ANISO: the upper triangle of the 6x6
# stiffness matrix column by column, in the strain order 11, 22, 33, 12, 13, 23.
ANISO_STIFFNESS_KEYS = (
    "D1111", "D1122", "D2222", "D1133", "D2233", "D3333",
    "D1112", "D2212", "D3312", "D1212",
    "D1113", "D2213", "D3313", "D1213", "D1313",
    "D1123", "D2223", "D3323", "D1223", "D1323", "D2323",
)


def ortho_stiffness_matrix(values: list[float]) -> np.ndarray:
    """6x6 stiffness (strain order 11, 22, 33, 12, 13, 23) of the 9 ORTHO entries."""
    d1111, d1122, d2222, d1133, d2233, d3333, d1212, d1313, d2323 = values
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = [[d1111, d1122, d1133], [d1122, d2222, d2233], [d1133, d2233, d3333]]
    matrix[3, 3], matrix[4, 4], matrix[5, 5] = d1212, d1313, d2323
    return matrix


def aniso_stiffness_matrix(values: list[float]) -> np.ndarray:
    """6x6 stiffness of the 21 ANISO entries (upper triangle, column by column)."""
    matrix = np.zeros((6, 6))
    index = 0
    for column in range(6):
        for row in range(column + 1):
            matrix[row, column] = matrix[column, row] = values[index]
            index += 1
    return matrix


def require_positive_definite(matrix: np.ndarray, label: str) -> None:
    """A stiffness that is not positive definite lets strain energy go negative."""
    if not np.all(np.isfinite(matrix)):
        raise StudyError(f"{label}: every stiffness entry must be a number.")
    smallest = float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).min())
    if smallest <= 0.0:
        raise StudyError(
            f"{label}: the stiffness matrix is not positive definite (smallest eigenvalue "
            f"{smallest:.6g} MPa), so the material could store negative strain energy. "
            "Check the entries and their order."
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


def parse_number_list(raw: Any, label: str) -> list[float]:
    """Numbers of a comma, semicolon or whitespace separated text, or of a list."""
    if isinstance(raw, str):
        tokens = [tok for tok in raw.replace(";", ",").replace("\n", ",").replace(" ", ",").split(",") if tok.strip()]
    else:
        tokens = list(raw or ())
    try:
        return [float(tok) for tok in tokens]
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label}: every entry must be a number.") from exc


# Elasticity models with material axes 1, 2, 3 (set by the orientation CSYS).
DIRECTIONAL_ELASTICITY_MODELS = frozenset({"Engineering Constants", "Orthotropic", "Lamina", "Anisotropic"})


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
        # Orthotropic: the 9 stiffness entries D_ijkl of *ELASTIC, TYPE=ORTHO (MPa)
        for key, default in zip(ORTHO_STIFFNESS_KEYS, ORTHO_STIFFNESS_DEFAULTS):
            self.create_property(key, round(default, 3), widget_type="float")
        # Anisotropic: the 21 entries of *ELASTIC, TYPE=ANISO (MPa), in CalculiX order
        self.create_property("aniso_constants", "", widget_type="text")
        # Engineering Constants / Lamina moduli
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

    def directional_thermal(self) -> bool:
        """Expansion and conductivity given per material axis (orthotropic)."""
        model = str(self.get_property("elasticity_model") or "Isotropic")
        return bool(self.get_property("directional_thermal")) and model in DIRECTIONAL_ELASTICITY_MODELS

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
            if elast_model == "Lamina":  # CalculiX takes E3 = E2 and nu13 = nu12 for a lamina
                payload["E3"], payload["nu13"] = payload["E2"], payload["nu12"]
            for key in ("E1", "E2", "E3", "G12", "G13", "G23"):
                if not payload[key] > 0.0:
                    raise StudyError(f"{elast_model}: {key} must be greater than zero.")
            e1, e2, e3 = payload["E1"], payload["E2"], payload["E3"]
            compliance = np.diag([1 / e1, 1 / e2, 1 / e3, 1 / payload["G12"], 1 / payload["G13"], 1 / payload["G23"]])
            compliance[0, 1] = compliance[1, 0] = -payload["nu12"] / e1
            compliance[0, 2] = compliance[2, 0] = -payload["nu13"] / e1
            compliance[1, 2] = compliance[2, 1] = -payload["nu23"] / e2
            if float(np.linalg.eigvalsh(compliance).min()) <= 0.0:
                raise StudyError(
                    f"{elast_model}: these Poisson's ratios make the material unstable "
                    "(1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 must stay above zero, "
                    "with nu21 = nu12 E2/E1)."
                )
        elif elast_model == "Orthotropic":
            values = parse_number_list([self.get_property(key) for key in ORTHO_STIFFNESS_KEYS], "Orthotropic")
            require_positive_definite(ortho_stiffness_matrix(values), "Orthotropic")
            payload["ortho_constants"] = values
        elif elast_model == "Anisotropic":
            values = parse_number_list(self.get_property("aniso_constants"), "Anisotropic")
            if len(values) != 21:
                raise StudyError(
                    f"Anisotropic: enter the 21 stiffness entries {', '.join(ANISO_STIFFNESS_KEYS)} "
                    f"(MPa); {len(values)} given."
                )
            require_positive_definite(aniso_stiffness_matrix(values), "Anisotropic")
            payload["aniso_constants"] = values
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
        for tkey in ("thermal_expansion", "thermal_conductivity", "specific_heat", "damping_alpha", "damping_beta"):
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
