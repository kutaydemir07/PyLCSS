# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Post-processing of FEA results: increments, principal stresses and harmonic phase."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import displacement_amplitude
from pylcss.cae.solver_backends.stress_error import add_stress_error


# ---------------------------------------------------------------------------
# Increments and envelopes
# ---------------------------------------------------------------------------

# Increment field -> result field.
INCREMENT_FIELDS = {
    "displacement": "displacement_xyz",
    "displacement_imag": "displacement_imag",
    "stress": "stress_tensor",
    "stress_imag": "stress_imag",
    "von_mises": "stress",
    "strain": "strain_tensor",
    "equiv_strain": "equiv_strain",
    "peeq": "plastic_strain",
    "ener": "ener_nodal",
    "nodal_force": "nodal_force",
    "temperature": "temperature",
    "heat_flux": "heat_flux",
    "heat_flux_mag": "heat_flux_mag",
    "reaction_heat_flux": "reaction_heat_flux",
    "beam_forces": "beam_forces",
}


def _increment_safety_factor(result: dict[str, Any], index: int) -> np.ndarray | None:
    """Safety factor field of increment *index* of a result without one per increment."""
    strength = float(result.get("yield_strength") or 0.0)
    basis = str(result.get("safety_factor_basis") or "Von Mises (Ductile)")
    stress = result.get("stress")
    if basis == "Von Mises (Ductile)" and strength > 0.0 and stress is not None:
        return np.clip(strength / np.maximum(stress, 1e-12), 0.01, 100.0)
    # Other criteria were evaluated by the solver for the last increment only.
    return result["final_safety_factor"] if index == len(result["increments"]) - 1 else None


def activate_result_increment(
    result: dict[str, Any], increment_index: int, *, estimate_error: bool = True,
) -> dict[str, Any]:
    """Return a shallow copy of *result* with nodal fields switched to ``increments[increment_index]``.

    Peak values that carry their increment (``peak_increments``) cover the
    whole analysis and stay; otherwise they become those of this increment.
    The error estimate takes most of the time; without *estimate_error* it is left out.
    """
    incs = result.get("increments") or []
    if not incs:
        return dict(result)
    idx = max(0, min(int(increment_index), len(incs) - 1))
    snap = incs[idx]
    out = dict(result)
    mesh = out.get("mesh")
    n_pts = int(np.asarray(mesh.p).shape[1]) if (mesh is not None and hasattr(mesh, "p")) else None

    def _slice(arr: Any) -> Any:
        if not isinstance(arr, np.ndarray) or n_pts is None or arr.shape[0] <= n_pts:
            return arr
        return arr[:n_pts]

    for source, target in INCREMENT_FIELDS.items():
        if source in snap:
            out[target] = _slice(np.asarray(snap[source], dtype=float))
        elif any(source in other for other in incs):
            out[target] = None  # not a field of this increment
    out["stress_error_pct"] = out["peak_stress_error_pct"] = None
    if estimate_error:
        add_stress_error(out)
    contact = snap.get("contact_fields") or {}
    for name in {name for other in incs for name in other.get("contact_fields") or {}}:
        out[name] = _slice(contact.get(name))

    size = None
    if "displacement" in snap:
        disp, imag = out["displacement_xyz"], snap.get("displacement_imag")
        if disp.size:
            size = displacement_amplitude(disp, imag if imag is None else _slice(imag))
        out["displacement"] = disp.ravel()
        if imag is not None and disp.size:
            # Show the instant of the cycle at which the largest displacement occurs;
            # displacement_xyz keeps the real part, in phase with the load.
            out["harmonic_phase_deg"] = peak_phase_deg(disp[np.argmax(size)], _slice(imag)[np.argmax(size)])
            out["displacement"] = evaluate_harmonic_phase(disp, _slice(imag), out["harmonic_phase_deg"]).ravel()
    elif any("displacement" in other for other in incs):
        out["displacement"] = None
    if "peak_increments" not in result:
        for key, values in (("peak_displacement", size), ("peak_stress_nodal", out.get("stress"))):
            if values is not None:
                out[key] = float(np.max(values)) if values.size else 0.0
        for key, name, reduce in (
            ("min_temperature", "temperature", np.min), ("max_temperature", "temperature", np.max),
            ("peak_heat_flux", "heat_flux_mag", np.max), ("peak_plastic_strain", "plastic_strain", np.max),
        ):
            values = out.get(name)
            if isinstance(values, np.ndarray) and values.size:
                out[key] = float(reduce(values))
    if any("safety_factor" in other for other in incs):
        out["safety_factor"] = _slice(snap.get("safety_factor"))
    elif result.get("safety_factor") is not None or "final_safety_factor" in result:
        out.setdefault("final_safety_factor", result.get("safety_factor"))
        out["safety_factor"] = _increment_safety_factor(out, idx)
    if "support_reactions" in snap:
        # Reactions of this increment; its force balance only where it ends a step.
        for key in ("support_reactions", "reaction_force", "reaction_moment", "applied_force", "equilibrium_error_pct"):
            out[key] = snap.get(key)
        error = snap.get("equilibrium_error_pct")
        out["equilibrium_balanced"] = None if error is None else bool(error < 1.0)
    for key in ("bolt_forces", "heat_flows"):
        if key in snap:
            out[key] = snap[key]
    out["active_increment"] = idx
    out["active_step"] = int(snap.get("step", 1))
    out["active_time"] = float(snap.get("time", 0.0))
    return out


# ---------------------------------------------------------------------------
# Principal stresses
# ---------------------------------------------------------------------------

def principal_stresses(stress_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(sigma_1, sigma_2, sigma_3)``, descending, of ``(N, 6)`` tensors as xx, yy, zz, xy, yz, zx.

    O. K. Smith, "Eigenvalues of a symmetric 3 x 3 matrix", Commun. ACM 4 (1961).
    """
    t = np.asarray(stress_tensor, dtype=float)
    if t.ndim != 2 or t.shape[1] < 6 or t.shape[0] == 0:
        empty = np.zeros(0, dtype=float)
        return empty, empty, empty
    mean = t[:, :3].sum(axis=1) / 3.0
    x, y, z = t[:, 0] - mean, t[:, 1] - mean, t[:, 2] - mean
    xy, yz, zx = t[:, 3], t[:, 4], t[:, 5]
    radius = np.sqrt((x * x + y * y + z * z + 2.0 * (xy * xy + yz * yz + zx * zx)) / 6.0)
    determinant = x * (y * z - yz * yz) - xy * (xy * z - yz * zx) + zx * (xy * yz - y * zx)
    cubed = 2.0 * radius ** 3
    cosine = np.divide(determinant, cubed, out=np.zeros_like(cubed), where=cubed > 0.0)
    angle = np.arccos(np.clip(cosine, -1.0, 1.0)) / 3.0
    largest = mean + 2.0 * radius * np.cos(angle)
    smallest = mean + 2.0 * radius * np.cos(angle + 2.0 * np.pi / 3.0)
    return largest, 3.0 * mean - largest - smallest, smallest


# ---------------------------------------------------------------------------
# Harmonic results (*STEADY STATE DYNAMICS)
# ---------------------------------------------------------------------------

def harmonic_magnitude_and_phase(
    real_part: np.ndarray,
    imag_part: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(amplitude, phase_deg)`` from the real and imaginary parts."""
    re = np.asarray(real_part, dtype=float)
    im = np.asarray(imag_part, dtype=float)
    amp = np.hypot(re, im)
    phase_deg = np.degrees(np.arctan2(im, re))
    return amp, phase_deg


def peak_phase_deg(real_vector: np.ndarray, imag_vector: np.ndarray) -> float:
    """Phase (0 to 180 degrees) at which ``Re cos(phi) - Im sin(phi)`` is longest."""
    difference = 0.5 * float(np.dot(real_vector, real_vector) - np.dot(imag_vector, imag_vector))
    return math.degrees(0.5 * math.atan2(-float(np.dot(real_vector, imag_vector)), difference)) % 180.0


def evaluate_harmonic_phase(
    real_part: np.ndarray,
    imag_part: np.ndarray,
    phase_deg: float,
) -> np.ndarray:
    """Return the field ``Re * cos(phi) - Im * sin(phi)`` at the phase ``phase_deg``."""
    phi = math.radians(float(phase_deg))
    return np.asarray(real_part, dtype=float) * math.cos(phi) - np.asarray(imag_part, dtype=float) * math.sin(phi)


__all__ = [
    "INCREMENT_FIELDS",
    "activate_result_increment",
    "evaluate_harmonic_phase",
    "harmonic_magnitude_and_phase",
    "peak_phase_deg",
    "principal_stresses",
]
