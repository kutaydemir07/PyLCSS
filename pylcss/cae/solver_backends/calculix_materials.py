# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX material cards and orientations."""

from __future__ import annotations

from typing import Any

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.hyperelastic import hyperelastic_card
from pylcss.cae.solver_backends.validation import (
    finite_float,
    material_value,
    nonnegative_float,
    positive_float,
)


def _fmt_row(values: list[float]) -> str:
    return ", ".join(f"{float(v):.12g}" for v in values)


def _emit_continuation_rows(values: list[float], per_line: int = 8) -> list[str]:
    lines: list[str] = []
    for idx in range(0, len(values), per_line):
        lines.append(_fmt_row(values[idx : idx + per_line]))
    return lines


def emit_orientation_card(
    orientation: dict[str, Any],
    name: str,
) -> list[str]:
    """Return ``*ORIENTATION`` (RECTANGULAR or CYLINDRICAL)."""
    system = str(orientation.get("system") or "RECTANGULAR").strip().upper()
    if system not in {"RECTANGULAR", "CYLINDRICAL"}:
        raise SolverBackendError(f"Unsupported *ORIENTATION system: {system!r}.")
    p1 = [float(v) for v in orientation.get("axis_a", orientation.get("point_a", (1.0, 0.0, 0.0)))[:3]]
    p2 = [float(v) for v in orientation.get("axis_b", orientation.get("point_b", (0.0, 1.0, 0.0)))[:3]]
    if len(p1) != 3 or len(p2) != 3:
        raise SolverBackendError(f"Orientation {name!r} requires two 3D vectors/points.")
    lines = [
        f"*ORIENTATION, NAME={name}, SYSTEM={system}",
        _fmt_row(p1 + p2),
    ]
    rot_angle = float(orientation.get("rotation_angle_deg") or 0.0)
    rot_axis = int(orientation.get("rotation_axis") or 3)
    if abs(rot_angle) > 1e-12:
        if rot_axis not in (1, 2, 3):
            raise SolverBackendError("Orientation rotation axis must be 1, 2, or 3.")
        lines.append(f"{rot_axis}, {rot_angle:.12g}")
    return lines


def _constant(material: dict[str, Any], key: str) -> float:
    """One required constant of a directional elasticity model."""
    if material.get(key) is None:
        raise SolverBackendError(f"{material.get('elasticity_model')} elasticity needs {key}. Enter it in the material.")
    return finite_float(material[key], label=key)


def _emit_elastic_cards(material: dict[str, Any]) -> list[str]:
    model = str(material.get("elasticity_model") or "Isotropic").strip()
    temp_rows = material.get("elastic_table")

    if model == "Hyperelastic":
        return hyperelastic_card(material)

    if model == "Engineering Constants":
        lines = ["*ELASTIC, TYPE=ENGINEERING CONSTANTS"]
        rows = temp_rows or [
            [
                _constant(material, key)
                for key in ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13", "G23")
            ]
        ]
        for row in rows:
            vals = [float(v) for v in row]
            if len(vals) < 9:
                raise SolverBackendError(
                    "Engineering Constants elasticity requires 9 constants "
                    "(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23[, T])."
                )
            lines.append(_fmt_row(vals[:8]))
            lines.append(_fmt_row(vals[8:]))
        return lines

    if model == "Orthotropic":
        lines = ["*ELASTIC, TYPE=ORTHO"]
        rows = temp_rows or [material.get("ortho_constants") or []]
        for row in rows:
            vals = [float(v) for v in row]
            if len(vals) < 9:
                raise SolverBackendError("Orthotropic elasticity requires 9 stiffness entries D_ijkl.")
            lines.append(_fmt_row(vals[:8]))
            lines.append(_fmt_row(vals[8:]))
        return lines

    if model == "Lamina":
        # CalculiX maps plane-stress lamina onto ENGINEERING CONSTANTS with transverse properties.
        lines = ["*ELASTIC, TYPE=ENGINEERING CONSTANTS"]
        e1, e2, g12, g13, g23 = (
            positive_float(_constant(material, key), label=f"Lamina {key}") for key in ("E1", "E2", "G12", "G13", "G23"))
        nu12, nu23 = _constant(material, "nu12"), _constant(material, "nu23")
        vals = [e1, e2, e2, nu12, nu12, nu23, g12, g13, g23]
        lines.append(_fmt_row(vals[:8]))
        lines.append(_fmt_row(vals[8:]))
        return lines

    if model == "Anisotropic":
        lines = ["*ELASTIC, TYPE=ANISO"]
        rows = temp_rows or [material.get("aniso_constants") or []]
        for row in rows:
            vals = [float(v) for v in row]
            if len(vals) < 21:
                raise SolverBackendError("Anisotropic elasticity requires 21 stiffness entries.")
            lines.extend(_emit_continuation_rows(vals, per_line=8))
        return lines

    # Default: Isotropic (optionally temperature-dependent)
    lines = ["*ELASTIC"]
    if temp_rows:
        for row in temp_rows:
            vals = [float(v) for v in row]
            if len(vals) < 2:
                raise SolverBackendError("Isotropic elastic table row must have (E, nu[, T]).")
            positive_float(vals[0], label="Young's modulus")
            lines.append(_fmt_row(vals))
    else:
        e = positive_float(material_value(material, "E"), label="Material Young's modulus")
        nu = finite_float(material_value(material, "nu"), label="Poisson's ratio")
        if not (-1.0 < nu < 0.5):
            raise SolverBackendError("Poisson's ratio must satisfy -1 < nu < 0.5.")
        lines.append(f"{e:.12g}, {nu:.12g}")
    return lines


def _emit_plastic_cards(material: dict[str, Any]) -> list[str]:
    hardening = str(material.get("plastic_hardening") or "ISOTROPIC").strip().upper()
    if hardening not in {"ISOTROPIC", "KINEMATIC", "COMBINED"}:
        raise SolverBackendError(f"Unsupported plastic hardening law: {hardening!r}.")
    hdr = f"*PLASTIC, HARDENING={hardening}"
    table = material.get("plastic_table") or material.get("flow_curve")
    if table:
        lines = [hdr]
        parsed: list[tuple[float, float, float | None]] = []
        for row in table:
            if len(row) < 2:
                continue
            # PyLCSS flow_curve stores (plastic_strain, stress); CalculiX expects (stress, plastic_strain[, temp]).
            if material.get("plastic_table"):
                stress_v, strain_v = float(row[0]), float(row[1])
                temp_v = float(row[2]) if len(row) >= 3 and row[2] is not None else None
            else:
                strain_v, stress_v = float(row[0]), float(row[1])
                temp_v = float(row[2]) if len(row) >= 3 and row[2] is not None else None
            positive_float(stress_v, label="Plastic flow stress")
            nonnegative_float(strain_v, label="Equivalent plastic strain")
            parsed.append((stress_v, strain_v, temp_v))
        if not parsed:
            raise SolverBackendError("Tabular plasticity table cannot be empty.")
        # Group by temperature (or None), keeping ascending plastic strain order
        for s_val, e_val, t_val in parsed:
            if t_val is not None:
                lines.append(f"{s_val:.12g}, {e_val:.12g}, {t_val:.12g}")
            else:
                lines.append(f"{s_val:.12g}, {e_val:.12g}")
        return lines

    # Bilinear hardening from the yield strength and tangent modulus
    e = positive_float(material_value(material, "E"), label="Material Young's modulus")
    sigma_y = positive_float(
        material.get("yield_strength", material.get("yield_stress", 0.0)),
        label="Material yield strength",
    )
    e_t = nonnegative_float(material.get("tangent_modulus", 0.0), label="Material tangent modulus")
    if e_t >= e:
        raise SolverBackendError("Tangent modulus must be smaller than Young's modulus.")
    lines = [hdr, f"{sigma_y:.12g}, 0.0"]
    if e_t > 0.0:
        h_mod = (e * e_t) / (e - e_t)
        eps_ref = 10.0
        lines.append(f"{sigma_y + h_mod * eps_ref:.12g}, {eps_ref:.12g}")
    return lines


def _emit_thermal_cards(material: dict[str, Any]) -> list[str]:
    lines: list[str] = []

    # Thermal expansion (*EXPANSION)
    exp_table = material.get("expansion_table")
    alpha = material.get("thermal_expansion")
    t_zero = material.get("expansion_zero_temp")
    zero_suffix = f", ZERO={float(t_zero):.12g}" if t_zero is not None else ""
    if exp_table:
        is_ortho = len(exp_table[0]) >= 3 and bool(material.get("thermal_expansion_ortho"))
        type_kw = ", TYPE=ORTHO" if is_ortho else ""
        lines.append(f"*EXPANSION{type_kw}{zero_suffix}")
        for row in exp_table:
            lines.append(_fmt_row([float(v) for v in row]))
    elif isinstance(alpha, (list, tuple)) and any(float(v) != 0.0 for v in alpha):
        # alpha1, alpha2, alpha3 along the material directions
        lines.append(f"*EXPANSION, TYPE=ORTHO{zero_suffix}")
        lines.append(_fmt_row([float(v) for v in alpha[:3]]))
    elif alpha is not None and not isinstance(alpha, (list, tuple)) and float(alpha) != 0.0:
        lines.append(f"*EXPANSION{zero_suffix}")
        lines.append(f"{float(alpha):.12g}")

    # Thermal conductivity (*CONDUCTIVITY)
    cond_table = material.get("conductivity_table")
    k_val = material.get("thermal_conductivity")
    if cond_table:
        is_ortho = bool(material.get("conductivity_ortho"))
        lines.append("*CONDUCTIVITY, TYPE=ORTHO" if is_ortho else "*CONDUCTIVITY")
        for row in cond_table:
            lines.append(_fmt_row([float(v) for v in row]))
    elif k_val is not None and (isinstance(k_val, (list, tuple)) or float(k_val) > 0.0):
        if isinstance(k_val, (list, tuple)):
            lines.append("*CONDUCTIVITY, TYPE=ORTHO")
            lines.append(_fmt_row([float(v) for v in k_val[:3]]))
        else:
            lines.append("*CONDUCTIVITY")
            lines.append(f"{float(k_val):.12g}")

    # Specific heat (*SPECIFIC HEAT)
    cp_table = material.get("specific_heat_table")
    cp_val = material.get("specific_heat")
    if cp_table:
        lines.append("*SPECIFIC HEAT")
        for row in cp_table:
            lines.append(_fmt_row([float(v) for v in row]))
    elif cp_val is not None and float(cp_val) > 0.0:
        lines.append("*SPECIFIC HEAT")
        lines.append(f"{float(cp_val):.12g}")

    return lines


def emit_material_cards(
    material: dict[str, Any],
    *,
    material_name: str = "MAT1",
    element_set: str = "EALL",
    include_plasticity: bool = False,
    include_solid_section: bool = True,
    orientation_name: str | None = None,
    section_thickness: float | None = None,
) -> list[str]:
    """Return the material cards, with orientation and section if wanted."""
    lines: list[str] = []

    mat_orient = material.get("orientation")
    resolved_orient = orientation_name
    if mat_orient and isinstance(mat_orient, dict):
        resolved_orient = resolved_orient or f"OR_{material_name}"[:72]
        lines.extend(emit_orientation_card(mat_orient, resolved_orient))

    lines.append(f"*MATERIAL, NAME={material_name}")
    lines.extend(_emit_elastic_cards(material))

    # Density, constant or as rows of (density, temperature)
    rho = material_value(material, "rho")
    rho_table = material.get("density_table")
    if rho_table:
        lines.append("*DENSITY")
        for row in rho_table:
            vals = [float(v) for v in row]
            positive_float(vals[0], label="Density")
            lines.append(_fmt_row(vals[:2]))
    elif rho is not None and float(rho) > 0.0:
        lines.extend(["*DENSITY", f"{float(rho):.12g}"])

    # Plasticity (skip when hyperelastic)
    if include_plasticity and str(material.get("elasticity_model") or "Isotropic") != "Hyperelastic":
        lines.extend(_emit_plastic_cards(material))

    # Thermal properties
    lines.extend(_emit_thermal_cards(material))

    if include_solid_section:
        hdr = f"*SOLID SECTION, ELSET={element_set}, MATERIAL={material_name}"
        if resolved_orient:
            hdr += f", ORIENTATION={resolved_orient}"
        lines.append(hdr)
        if section_thickness is not None and float(section_thickness) > 0.0:
            lines.append(f"{float(section_thickness):.12g}")
    return lines
