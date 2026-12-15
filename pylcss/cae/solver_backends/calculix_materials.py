# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Comprehensive CalculiX material cards, hyperelastic test fitting, orientations, and failure criteria."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.validation import (
    finite_float,
    nonnegative_float,
    positive_float,
)


ELASTICITY_MODELS = (
    "Isotropic",
    "Engineering Constants",
    "Orthotropic",
    "Lamina",
    "Anisotropic",
    "Hyperelastic",
)

HYPERELASTIC_MODELS = (
    "Neo-Hookean",
    "Mooney-Rivlin",
    "Yeoh",
    "Ogden",
    "Arruda-Boyce",
    "Polynomial",
    "Reduced Polynomial",
)

PLASTIC_HARDENING_LAWS = (
    "Isotropic",
    "Kinematic",
    "Combined",
)

COMPOSITE_FAILURE_CRITERIA = (
    "Tsai-Wu",
    "Tsai-Hill",
    "Hashin",
    "Max Stress",
    "Max Strain",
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
    """Emit a CalculiX ``*ORIENTATION`` block (RECTANGULAR or CYLINDRICAL)."""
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


def _emit_elastic_cards(material: dict[str, Any]) -> list[str]:
    model = str(material.get("elasticity_model") or "Isotropic").strip()
    temp_rows = material.get("elastic_table")

    if model == "Hyperelastic":
        return _emit_hyperelastic_cards(material)

    if model == "Engineering Constants":
        lines = ["*ELASTIC, TYPE=ENGINEERING CONSTANTS"]
        rows = temp_rows or [
            [
                float(material.get("E1", material.get("E", 210000.0))),
                float(material.get("E2", material.get("E", 210000.0))),
                float(material.get("E3", material.get("E", 210000.0))),
                float(material.get("nu12", material.get("nu", 0.3))),
                float(material.get("nu13", material.get("nu", 0.3))),
                float(material.get("nu23", material.get("nu", 0.3))),
                float(material.get("G12", float(material.get("E", 210000.0)) / 2.6)),
                float(material.get("G13", float(material.get("E", 210000.0)) / 2.6)),
                float(material.get("G23", float(material.get("E", 210000.0)) / 2.6)),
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
        e1 = positive_float(material.get("E1", material.get("E", 140000.0)), label="Lamina E1")
        e2 = positive_float(material.get("E2", 10000.0), label="Lamina E2")
        nu12 = finite_float(material.get("nu12", 0.3), label="Lamina nu12")
        g12 = positive_float(material.get("G12", 5000.0), label="Lamina G12")
        g13 = positive_float(material.get("G13", g12), label="Lamina G13")
        g23 = positive_float(material.get("G23", 0.5 * g12), label="Lamina G23")
        nu23 = finite_float(material.get("nu23", nu12), label="Lamina nu23")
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
        e = positive_float(material.get("E", 210000.0), label="Material Young's modulus")
        nu = finite_float(material.get("nu", material.get("poissons_ratio", 0.3)), label="Poisson's ratio")
        if not (-1.0 < nu < 0.5):
            raise SolverBackendError("Poisson's ratio must satisfy -1 < nu < 0.5.")
        lines.append(f"{e:.12g}, {nu:.12g}")
    return lines


def _emit_hyperelastic_cards(material: dict[str, Any]) -> list[str]:
    hmodel = str(material.get("hyperelastic_model") or "Neo-Hookean").strip()
    coeffs = [float(v) for v in (material.get("hyperelastic_coeffs") or ())]
    temp = material.get("hyperelastic_temperature")

    kw_map = {
        "Neo-Hookean": ("NEO HOOKE", 2),
        "Mooney-Rivlin": ("MOONEY-RIVLIN", 3),
        "Yeoh": ("YEOH", 6),
        "Arruda-Boyce": ("ARRUDA-BOYCE", 3),
    }
    if hmodel in kw_map:
        kw, min_len = kw_map[hmodel]
        if len(coeffs) < min_len:
            raise SolverBackendError(f"{hmodel} hyperelasticity requires {min_len} coefficients.")
        row = list(coeffs[:min_len])
        if temp is not None:
            row.append(float(temp))
        return [f"*HYPERELASTIC, {kw}", *_emit_continuation_rows(row, per_line=8)]

    order = max(1, min(3, int(material.get("hyperelastic_order") or 1)))
    if hmodel == "Ogden":
        need = 3 * order
        if len(coeffs) < need:
            raise SolverBackendError(f"Ogden (N={order}) requires {need} coefficients (mu_i, alpha_i, D_i).")
        row = list(coeffs[:need])
        if temp is not None:
            row.append(float(temp))
        return [f"*HYPERELASTIC, OGDEN, N={order}", *_emit_continuation_rows(row, per_line=8)]

    if hmodel == "Polynomial":
        # N=1: C10, C01, D1 (3); N=2: C10, C01, C20, C11, C02, D1, D2 (7)
        need = {1: 3, 2: 7, 3: 12}[order]
        if len(coeffs) < need:
            raise SolverBackendError(f"Polynomial (N={order}) requires {need} coefficients.")
        row = list(coeffs[:need])
        if temp is not None:
            row.append(float(temp))
        return [f"*HYPERELASTIC, POLYNOMIAL, N={order}", *_emit_continuation_rows(row, per_line=8)]

    if hmodel == "Reduced Polynomial":
        need = 2 * order
        if len(coeffs) < need:
            raise SolverBackendError(f"Reduced Polynomial (N={order}) requires {need} coefficients.")
        row = list(coeffs[:need])
        if temp is not None:
            row.append(float(temp))
        return [
            f"*HYPERELASTIC, REDUCED POLYNOMIAL, N={order}",
            *_emit_continuation_rows(row, per_line=8),
        ]

    raise SolverBackendError(f"Unsupported hyperelastic model: {hmodel!r}.")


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

    # Bilinear fallback (backward compatible with existing PyLCSS studies)
    e = positive_float(material.get("E", 210000.0), label="Material Young's modulus")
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
    """Generate complete CalculiX material & optional section/orientation blocks."""
    lines: list[str] = []

    mat_orient = material.get("orientation")
    resolved_orient = orientation_name
    if mat_orient and isinstance(mat_orient, dict):
        resolved_orient = resolved_orient or f"OR_{material_name}"[:72]
        lines.extend(emit_orientation_card(mat_orient, resolved_orient))

    lines.append(f"*MATERIAL, NAME={material_name}")
    lines.extend(_emit_elastic_cards(material))

    # Density, constant or as rows of (density, temperature)
    rho = material.get("rho", material.get("density", 7.85e-9))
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

    # Rayleigh damping (*DAMPING)
    alpha_d = float(material.get("damping_alpha") or 0.0)
    beta_d = float(material.get("damping_beta") or 0.0)
    if alpha_d > 0.0 or beta_d > 0.0:
        lines.append(f"*DAMPING, ALPHA={alpha_d:.12g}, BETA={beta_d:.12g}")

    if include_solid_section:
        hdr = f"*SOLID SECTION, ELSET={element_set}, MATERIAL={material_name}"
        if resolved_orient:
            hdr += f", ORIENTATION={resolved_orient}"
        lines.append(hdr)
        if section_thickness is not None and float(section_thickness) > 0.0:
            lines.append(f"{float(section_thickness):.12g}")
    return lines


# ---------------------------------------------------------------------------
# Hyperelastic Test-Data Curve Fitting (Clean-Room Least Squares)
# ---------------------------------------------------------------------------

def _uniaxial_nominal_stress(model: str, params: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Incompressible nominal uniaxial engineering stress P(lambda)."""
    inv_lam2 = 1.0 / np.maximum(lam * lam, 1e-12)
    i1 = lam * lam + 2.0 / np.maximum(lam, 1e-12)
    if model == "Neo-Hookean":
        c10 = params[0]
        return 2.0 * c10 * (lam - inv_lam2)
    if model == "Mooney-Rivlin":
        c10, c01 = params[0], params[1]
        return 2.0 * (c10 + c01 / np.maximum(lam, 1e-12)) * (lam - inv_lam2)
    if model == "Yeoh":
        c10, c20, c30 = params[0], params[1], params[2]
        dw_di1 = c10 + 2.0 * c20 * (i1 - 3.0) + 3.0 * c30 * (i1 - 3.0) ** 2
        return 2.0 * dw_di1 * (lam - inv_lam2)
    if model == "Ogden":
        n_terms = len(params) // 2
        out = np.zeros_like(lam, dtype=float)
        for k in range(n_terms):
            mu_k, alpha_k = params[2 * k], params[2 * k + 1]
            if abs(alpha_k) < 1e-9:
                continue
            out += (2.0 * mu_k / alpha_k) * (
                np.power(lam, alpha_k - 1.0) - np.power(lam, -0.5 * alpha_k - 1.0)
            )
        return out
    raise SolverBackendError(f"Curve fitting unsupported for hyperelastic model {model!r}.")


def fit_hyperelastic_test_data(
    model: str,
    uniaxial_strain_stress: list[tuple[float, float]],
    *,
    poissons_ratio: float = 0.495,
    ogden_order: int = 1,
) -> dict[str, Any]:
    """Fit hyperelastic parameters from uniaxial engineering (strain, stress) pairs.

    Returns ``{"model", "coeffs", "rms_error", "d1"}`` formatted directly for
    CalculiX ``*HYPERELASTIC``.
    """
    from scipy.optimize import least_squares

    pts = np.asarray(uniaxial_strain_stress, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or pts.shape[0] < 2:
        raise SolverBackendError("Provide at least two (engineering_strain, nominal_stress) pairs.")
    lam = 1.0 + pts[:, 0]
    stress = pts[:, 1]
    if np.any(lam <= 0.05):
        raise SolverBackendError("Stretch ratio (1 + engineering_strain) must remain positive.")

    nu = float(poissons_ratio)
    if not (0.0 <= nu < 0.5):
        raise SolverBackendError("Poisson's ratio for compressibility D1 must satisfy 0 <= nu < 0.5.")

    def _d1_from_mu0(mu0: float) -> float:
        mu0 = max(float(mu0), 1e-9)
        k0 = 2.0 * mu0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
        return 2.0 / max(k0, 1e-12)

    if model == "Neo-Hookean":
        x0 = np.array([max(float(np.abs(stress).max()) / 6.0, 0.1)])
        res = least_squares(lambda p: _uniaxial_nominal_stress(model, p, lam) - stress, x0, bounds=(1e-9, np.inf))
        c10 = float(res.x[0])
        d1 = _d1_from_mu0(2.0 * c10)
        coeffs = [c10, d1]
    elif model == "Mooney-Rivlin":
        x0 = np.array([max(float(np.abs(stress).max()) / 8.0, 0.1), 0.01])
        res = least_squares(lambda p: _uniaxial_nominal_stress(model, p, lam) - stress, x0)
        c10, c01 = float(res.x[0]), float(res.x[1])
        d1 = _d1_from_mu0(2.0 * (c10 + c01))
        coeffs = [c10, c01, d1]
    elif model == "Yeoh":
        x0 = np.array([max(float(np.abs(stress).max()) / 6.0, 0.1), 0.0, 0.0])
        res = least_squares(lambda p: _uniaxial_nominal_stress(model, p, lam) - stress, x0)
        c10, c20, c30 = (float(v) for v in res.x)
        d1 = _d1_from_mu0(2.0 * c10)
        coeffs = [c10, c20, c30, d1, 0.0, 0.0]
    elif model == "Ogden":
        n = max(1, min(3, int(ogden_order)))
        x0 = np.array([0.5 if i % 2 == 0 else (2.0 + i) for i in range(2 * n)], dtype=float)
        res = least_squares(lambda p: _uniaxial_nominal_stress(model, p, lam) - stress, x0)
        mu0 = sum(float(res.x[2 * k]) for k in range(n))
        d1 = _d1_from_mu0(mu0)
        coeffs = []
        for k in range(n):
            coeffs.extend([float(res.x[2 * k]), float(res.x[2 * k + 1])])
        coeffs.extend([d1 if k == 0 else 0.0 for k in range(n)])
    else:
        raise SolverBackendError(f"Unsupported curve-fitting model: {model!r}.")

    pred = _uniaxial_nominal_stress(model, res.x, lam)
    rms = float(np.sqrt(np.mean((pred - stress) ** 2)))
    return {
        "model": model,
        "coeffs": coeffs,
        "rms_error": rms,
        "d1": d1,
    }


# ---------------------------------------------------------------------------
# Composite Laminate Failure Criteria
# ---------------------------------------------------------------------------

def composite_failure_index(
    stress_tensor: np.ndarray,
    strengths: dict[str, float],
    criterion: str = "Tsai-Wu",
    *,
    strain_tensor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nodal composite Failure Index (FI) and Reserve Factor (RF = 1/FI).

    ``stress_tensor`` has columns ``[S11, S22, S33, S12, S23, S13]`` in the
    material/ply coordinate system. ``strengths`` keys:
    ``Xt`` (longitudinal tensile), ``Xc`` (longitudinal compressive, positive),
    ``Yt`` (transverse tensile), ``Yc`` (transverse compressive, positive),
    ``S12`` (in-plane shear), optional ``S23`` / ``F12_star`` (default -0.5).
    """
    st = np.asarray(stress_tensor, dtype=float)
    if st.ndim != 2 or st.shape[1] < 6:
        raise SolverBackendError("Composite failure evaluation requires a (N, 6) stress tensor.")
    s1 = st[:, 0]
    s2 = st[:, 1]
    t12 = st[:, 3]

    xt = positive_float(strengths.get("Xt", strengths.get("comp_xt", 1500.0)), label="Longitudinal tensile strength Xt")
    xc = positive_float(strengths.get("Xc", strengths.get("comp_xc", 1200.0)), label="Longitudinal compressive strength Xc")
    yt = positive_float(strengths.get("Yt", strengths.get("comp_yt", 50.0)), label="Transverse tensile strength Yt")
    yc = positive_float(strengths.get("Yc", strengths.get("comp_yc", 200.0)), label="Transverse compressive strength Yc")
    s12 = positive_float(strengths.get("S12", strengths.get("comp_s12", 70.0)), label="In-plane shear strength S12")
    s23 = float(strengths.get("S23") or strengths.get("comp_s23") or s12)

    crit = str(criterion or "Tsai-Wu").strip()
    if crit == "Tsai-Wu":
        f1 = 1.0 / xt - 1.0 / xc
        f2 = 1.0 / yt - 1.0 / yc
        f11 = 1.0 / (xt * xc)
        f22 = 1.0 / (yt * yc)
        f66 = 1.0 / (s12 * s12)
        f12_star = float(strengths.get("F12_star", -0.5))
        f12 = f12_star * math.sqrt(f11 * f22)
        fi = (
            f1 * s1
            + f2 * s2
            + f11 * s1 * s1
            + f22 * s2 * s2
            + 2.0 * f12 * s1 * s2
            + f66 * t12 * t12
        )
        fi = np.maximum(fi, 0.0)
    elif crit == "Tsai-Hill":
        x = np.where(s1 >= 0.0, xt, xc)
        y = np.where(s2 >= 0.0, yt, yc)
        fi = (s1 / x) ** 2 - (s1 * s2) / (x * x) + (s2 / y) ** 2 + (t12 / s12) ** 2
        fi = np.maximum(fi, 0.0)
    elif crit == "Hashin":
        # 4 modes: fiber tension, fiber compression, matrix tension, matrix compression
        ft = np.where(s1 >= 0.0, (s1 / xt) ** 2 + (t12 / s12) ** 2, 0.0)
        fc = np.where(s1 < 0.0, (-s1 / xc) ** 2, 0.0)
        mt = np.where(s2 >= 0.0, (s2 / yt) ** 2 + (t12 / s12) ** 2, 0.0)
        mc = np.where(
            s2 < 0.0,
            (s2 / (2.0 * s23)) ** 2
            + ((yc / (2.0 * s23)) ** 2 - 1.0) * (s2 / yc)
            + (t12 / s12) ** 2,
            0.0,
        )
        fi = np.maximum.reduce([ft, fc, mt, mc, np.zeros_like(s1)])
    elif crit == "Max Stress":
        r1 = np.where(s1 >= 0.0, s1 / xt, -s1 / xc)
        r2 = np.where(s2 >= 0.0, s2 / yt, -s2 / yc)
        r12 = np.abs(t12) / s12
        fi = np.maximum.reduce([r1, r2, r12, np.zeros_like(s1)])
    elif crit == "Max Strain":
        if strain_tensor is None:
            raise SolverBackendError("Max Strain composite criterion requires strain_tensor.")
        sn = np.asarray(strain_tensor, dtype=float)
        e1t = positive_float(strengths.get("e1t", 0.01), label="Allowable tensile strain e1t")
        e1c = positive_float(strengths.get("e1c", 0.008), label="Allowable compressive strain e1c")
        e2t = positive_float(strengths.get("e2t", 0.005), label="Allowable transverse tensile strain e2t")
        e2c = positive_float(strengths.get("e2c", 0.015), label="Allowable transverse compressive strain e2c")
        g12_lim = positive_float(strengths.get("g12", 0.015), label="Allowable shear strain g12")
        r1 = np.where(sn[:, 0] >= 0.0, sn[:, 0] / e1t, -sn[:, 0] / e1c)
        r2 = np.where(sn[:, 1] >= 0.0, sn[:, 1] / e2t, -sn[:, 1] / e2c)
        r12 = np.abs(2.0 * sn[:, 3]) / g12_lim
        fi = np.maximum.reduce([r1, r2, r12, np.zeros_like(r1)])
    else:
        raise SolverBackendError(f"Unsupported composite failure criterion: {crit!r}.")

    rf = np.where(fi > 1e-12, np.clip(1.0 / np.maximum(fi, 1e-12), 0.01, 100.0), 100.0)
    return fi, rf
