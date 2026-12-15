# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Advanced FEA post-processing: increment switching, derived fields & histories, CSYS stress rotation, harmonic phase sweep, and 3D symmetry/pattern/explode transforms."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_constraints import rotate_symmetric_tensor_to_csys
from pylcss.cae.solver_backends.calculix_loads import evaluate_spatial_expression


# ---------------------------------------------------------------------------
# Multi-Increment Activation & Envelopes
# ---------------------------------------------------------------------------

def activate_result_increment(result: dict[str, Any], increment_index: int) -> dict[str, Any]:
    """Return a shallow copy of *result* with nodal fields switched to ``increments[increment_index]``."""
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

    if "displacement" in snap:
        d = _slice(np.asarray(snap["displacement"], dtype=float))
        out["displacement_xyz"] = d
        out["displacement"] = d.ravel()
        out["peak_displacement"] = float(np.max(np.linalg.norm(d, axis=1))) if d.size else 0.0
    if "displacement_imag" in snap:
        out["displacement_imag"] = _slice(np.asarray(snap["displacement_imag"], dtype=float))
    if "stress" in snap:
        out["stress_tensor"] = _slice(np.asarray(snap["stress"], dtype=float))
    if "stress_imag" in snap:
        out["stress_imag"] = _slice(np.asarray(snap["stress_imag"], dtype=float))
    if "von_mises" in snap:
        vm = _slice(np.asarray(snap["von_mises"], dtype=float))
        out["stress"] = vm
        out["peak_stress_nodal"] = float(np.max(vm)) if vm.size else 0.0
    if "strain" in snap:
        out["strain_tensor"] = _slice(np.asarray(snap["strain"], dtype=float))
    if "equiv_strain" in snap:
        out["equiv_strain"] = _slice(np.asarray(snap["equiv_strain"], dtype=float))
    if "peeq" in snap:
        out["plastic_strain"] = _slice(np.asarray(snap["peeq"], dtype=float))
    if "temperature" in snap:
        t = _slice(np.asarray(snap["temperature"], dtype=float))
        out["temperature"] = t
        out["min_temperature"] = float(np.min(t)) if t.size else None
        out["max_temperature"] = float(np.max(t)) if t.size else None
    if "heat_flux" in snap:
        out["heat_flux"] = _slice(np.asarray(snap["heat_flux"], dtype=float))
    if "heat_flux_mag" in snap:
        hf = _slice(np.asarray(snap["heat_flux_mag"], dtype=float))
        out["heat_flux_mag"] = hf
        out["peak_heat_flux"] = float(np.max(hf)) if hf.size else None
    if "reaction_heat_flux" in snap:
        out["reaction_heat_flux"] = _slice(np.asarray(snap["reaction_heat_flux"], dtype=float))
    if "contact_fields" in snap and isinstance(snap["contact_fields"], dict):
        for k, v in snap["contact_fields"].items():
            out[k] = _slice(v)
    if "support_reactions" in snap:
        # Reactions of this increment; its force balance only where it ends a step.
        for key in ("support_reactions", "reaction_force", "reaction_moment", "applied_force", "equilibrium_error_pct"):
            out[key] = snap.get(key)
        error = snap.get("equilibrium_error_pct")
        out["equilibrium_balanced"] = None if error is None else bool(error < 1.0)
    out["active_increment"] = idx
    out["active_step"] = int(snap.get("step", 1))
    out["active_time"] = float(snap.get("time", 0.0))
    return out


def compute_increment_envelope(
    result: dict[str, Any],
    field_key: str = "von_mises",
    *,
    mode: str = "max",
) -> np.ndarray:
    """Compute nodal Min / Max / AbsMax / Range envelope across all stored increments."""
    incs = result.get("increments") or []
    arrays: list[np.ndarray] = []
    for snap in incs:
        val = snap.get(field_key)
        if val is None and field_key == "displacement_mag" and "displacement" in snap:
            val = np.linalg.norm(np.asarray(snap["displacement"], dtype=float), axis=1)
        if val is not None:
            arrays.append(np.asarray(val, dtype=float))
    if not arrays:
        return np.zeros(0, dtype=float)
    n_min = min(a.shape[0] for a in arrays)
    stacked = np.stack([a[:n_min] for a in arrays], axis=0)
    m = str(mode or "max").strip().lower()
    if m == "min":
        return np.min(stacked, axis=0)
    if m == "absmax":
        idx = np.argmax(np.abs(stacked), axis=0)
        return np.take_along_axis(stacked, idx[None, ...], axis=0)[0]
    if m == "range":
        return np.max(stacked, axis=0) - np.min(stacked, axis=0)
    return np.max(stacked, axis=0)


# ---------------------------------------------------------------------------
# Principal Stresses, Coordinate-System Tensor Transform, & Derived Fields
# ---------------------------------------------------------------------------

def principal_stresses(stress_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(sigma_1, sigma_2, sigma_3)`` sorted descending for ``(N, 6)`` Voigt tensors."""
    t = np.asarray(stress_tensor, dtype=float)
    if t.ndim != 2 or t.shape[1] < 6 or t.shape[0] == 0:
        empty = np.zeros(0, dtype=float)
        return empty, empty, empty
    mats = np.zeros((t.shape[0], 3, 3), dtype=float)
    mats[:, 0, 0], mats[:, 1, 1], mats[:, 2, 2] = t[:, 0], t[:, 1], t[:, 2]
    mats[:, 0, 1] = mats[:, 1, 0] = t[:, 3]
    mats[:, 1, 2] = mats[:, 2, 1] = t[:, 4]
    mats[:, 2, 0] = mats[:, 0, 2] = t[:, 5]
    eigs = np.linalg.eigvalsh(mats)  # ascending [s3, s2, s1]
    return eigs[:, 2], eigs[:, 1], eigs[:, 0]


def transform_result_stress_to_csys(
    result: dict[str, Any],
    csys: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Rotate the result's stress tensor into a Rectangular or Cylindrical ``csys``.

    For Cylindrical CSYS, returns radial (``SR``), hoop (``STHETA``), axial (``SZ``),
    and shear (``SRT``, ``STZ``, ``SZR``) arrays. For Rectangular CSYS, returns
    ``S11, S22, S33, S12, S23, S31``.
    """
    st = result.get("stress_tensor")
    if st is None or np.asarray(st).size == 0:
        return {}
    mesh = result.get("mesh")
    coords = np.asarray(mesh.p, dtype=float).T if (mesh is not None and hasattr(mesh, "p")) else result.get("nodes")
    if coords is not None:
        coords = np.asarray(coords, dtype=float)[: len(st)]
    rot = rotate_symmetric_tensor_to_csys(np.asarray(st, dtype=float), csys, coords)
    ctype = str(csys.get("type") or csys.get("kind") or "Rectangular").strip().lower()
    if ctype.startswith("cyl"):
        return {
            "SR": rot[:, 0],
            "STHETA": rot[:, 1],
            "SZ": rot[:, 2],
            "SRT": rot[:, 3],
            "STZ": rot[:, 4],
            "SZR": rot[:, 5],
            "tensor": rot,
        }
    return {
        "S11": rot[:, 0],
        "S22": rot[:, 1],
        "S33": rot[:, 2],
        "S12": rot[:, 3],
        "S23": rot[:, 4],
        "S31": rot[:, 5],
        "tensor": rot,
    }


def extract_shell_layer_stress(
    result: dict[str, Any],
    layer: str = "top",
) -> np.ndarray:
    """Extract top, mid, or bottom surface Von Mises stress for shell results.

    When CalculiX ran with ``OUTPUT=3D`` (3 nodes through thickness per original shell node),
    extracts the exact bottom/mid/top expanded fiber stress; otherwise returns nodal stress.
    """
    vm = np.asarray(result.get("stress") or [], dtype=float)
    st_layers = result.get("shell_layer_stress")
    key = str(layer or "top").strip().lower()
    if isinstance(st_layers, dict) and key in st_layers:
        return np.asarray(st_layers[key], dtype=float)
    raw_vm = result.get("frd_von_mises_3d")
    mesh = result.get("mesh")
    n_shell = int(np.asarray(mesh.p).shape[1]) if (mesh is not None and hasattr(mesh, "p")) else 0
    if isinstance(raw_vm, np.ndarray) and n_shell > 0 and raw_vm.size >= 3 * n_shell:
        # CalculiX expands shell nodes in blocks [mid, bottom, top] or [bottom, mid, top]
        offset = {"bottom": 0, "mid": n_shell, "top": 2 * n_shell}.get(key, 2 * n_shell)
        return raw_vm[offset : offset + n_shell].copy()
    return vm.copy()


def compute_derived_field(
    result: dict[str, Any],
    expression: str,
    *,
    csys: dict[str, Any] | None = None,
    min_limit: float | None = None,
    max_limit: float | None = None,
    limit_mode: str = "clip",
) -> np.ndarray:
    """Evaluate a safe math expression over any nodal FEA result fields and coordinates.

    Available variables:
    - Stress: ``VM, SXX, SYY, SZZ, SXY, SYZ, SZX, S1, S2, S3, TRESCA, HYDRO``
      (plus ``SR, STHETA, SZ`` when cylindrical ``csys`` is supplied)
    - Strain: ``EXX, EYY, EZZ, EXY, EYZ, EZX, EEQ, PEEQ``
    - Displacement: ``UX, UY, UZ, UMAG``
    - Thermal / Contact / Other: ``TEMP, HFLX, HFLY, HFLZ, HFLMAG, CPRESS, CSHEAR, CSLIP, ENER, SF``
    - Coordinates: ``x, y, z, r, theta``
    """
    mesh = result.get("mesh")
    if mesh is not None and hasattr(mesh, "p"):
        coords = np.asarray(mesh.p, dtype=float).T
    elif result.get("nodes") is not None:
        coords = np.asarray(result["nodes"], dtype=float)
    else:
        raise ValueError("Result contains no mesh coordinates for derived field evaluation.")

    n = len(coords)
    zeros = np.zeros(n, dtype=float)

    def _arr1(key: str) -> np.ndarray:
        v = result.get(key)
        if v is None:
            return zeros
        a = np.asarray(v, dtype=float).reshape(-1)
        return a[:n] if a.size >= n else zeros

    def _arr2(key: str, cols: int) -> np.ndarray:
        v = result.get(key)
        if v is None:
            return np.zeros((n, cols), dtype=float)
        a = np.asarray(v, dtype=float)
        if a.ndim == 1 and a.size == n * cols:
            a = a.reshape(n, cols)
        return a[:n, :cols] if (a.ndim == 2 and a.shape[0] >= n and a.shape[1] >= cols) else np.zeros((n, cols), dtype=float)

    st = _arr2("stress_tensor", 6)
    sn = _arr2("strain_tensor", 6)
    disp = _arr2("displacement_xyz", 3) if result.get("displacement_xyz") is not None else _arr2("displacement", 3)
    hfl = _arr2("heat_flux", 3)
    s1, s2, s3 = principal_stresses(st) if np.any(st) else (zeros, zeros, zeros)

    env: dict[str, np.ndarray] = {
        "VM": _arr1("stress"),
        "SXX": st[:, 0], "SYY": st[:, 1], "SZZ": st[:, 2],
        "SXY": st[:, 3], "SYZ": st[:, 4], "SZX": st[:, 5],
        "S1": s1, "S2": s2, "S3": s3,
        "TRESCA": s1 - s3,
        "HYDRO": (st[:, 0] + st[:, 1] + st[:, 2]) / 3.0,
        "EXX": sn[:, 0], "EYY": sn[:, 1], "EZZ": sn[:, 2],
        "EXY": sn[:, 3], "EYZ": sn[:, 4], "EZX": sn[:, 5],
        "EEQ": _arr1("equiv_strain"),
        "PEEQ": _arr1("plastic_strain"),
        "UX": disp[:, 0], "UY": disp[:, 1], "UZ": disp[:, 2],
        "UMAG": np.linalg.norm(disp, axis=1),
        "TEMP": _arr1("temperature"),
        "HFLX": hfl[:, 0], "HFLY": hfl[:, 1], "HFLZ": hfl[:, 2],
        "HFLMAG": _arr1("heat_flux_mag"),
        "CPRESS": _arr1("contact_pressure_mpa"),
        "CSHEAR": _arr1("contact_shear_mpa"),
        "CSLIP": _arr1("contact_slip_mm"),
        "ENER": _arr1("ener_nodal"),
        "SF": _arr1("safety_factor"),
    }
    if csys is not None and np.any(st):
        rot = transform_result_stress_to_csys(result, csys)
        for k, v in rot.items():
            if k != "tensor":
                env[k] = v

    values = evaluate_spatial_expression(expression, coords, extra_vars=env)
    return filter_field_values(values, min_val=min_limit, max_val=max_limit, mode=limit_mode)


def filter_field_values(
    values: np.ndarray,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    mode: str = "clip",
) -> np.ndarray:
    """Clip or NaN-mask nodal field values outside ``[min_val, max_val]``."""
    arr = np.asarray(values, dtype=float).copy()
    if min_val is None and max_val is None:
        return arr
    if str(mode or "clip").strip().lower() == "mask":
        if min_val is not None:
            arr[arr < float(min_val)] = np.nan
        if max_val is not None:
            arr[arr > float(max_val)] = np.nan
        return arr
    lo = float(min_val) if min_val is not None else -np.inf
    hi = float(max_val) if max_val is not None else +np.inf
    return np.clip(arr, lo, hi)


# ---------------------------------------------------------------------------
# Complex Harmonic Phase Sweep (*STEADY STATE DYNAMICS)
# ---------------------------------------------------------------------------

def harmonic_magnitude_and_phase(
    real_part: np.ndarray,
    imag_part: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(amplitude, phase_deg)`` from complex harmonic Real and Imaginary arrays."""
    re = np.asarray(real_part, dtype=float)
    im = np.asarray(imag_part, dtype=float)
    amp = np.hypot(re, im)
    phase_deg = np.degrees(np.arctan2(im, re))
    return amp, phase_deg


def evaluate_harmonic_phase(
    real_part: np.ndarray,
    imag_part: np.ndarray,
    phase_deg: float,
) -> np.ndarray:
    """Evaluate instantaneous harmonic field ``Re * cos(phi) - Im * sin(phi)`` at phase ``phase_deg``."""
    phi = math.radians(float(phase_deg))
    return np.asarray(real_part, dtype=float) * math.cos(phi) - np.asarray(imag_part, dtype=float) * math.sin(phi)


# ---------------------------------------------------------------------------
# Derived History Outputs (Field-to-History, Integration, Curve Math)
# ---------------------------------------------------------------------------

def extract_history_from_field(
    result: dict[str, Any],
    field_key: str = "von_mises",
    *,
    node_indices_0based: np.ndarray | list[int] | None = None,
    reducer: str = "max",
) -> dict[str, Any]:
    """Build a time/frequency history curve from any field across all increments."""
    incs = result.get("increments") or []
    times: list[float] = []
    values: list[float] = []
    sel = np.asarray(node_indices_0based, dtype=int).reshape(-1) if node_indices_0based is not None else None
    red = str(reducer or "max").strip().lower()

    for snap in incs:
        arr = snap.get(field_key)
        if arr is None and field_key == "displacement_mag" and "displacement" in snap:
            arr = np.linalg.norm(np.asarray(snap["displacement"], dtype=float), axis=1)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.ndim > 1:
            a = np.linalg.norm(a, axis=1)
        if sel is not None and sel.size:
            valid = sel[(sel >= 0) & (sel < len(a))]
            a = a[valid]
        if a.size == 0:
            continue
        times.append(float(snap.get("time", len(times))))
        if red == "min":
            values.append(float(np.min(a)))
        elif red == "mean":
            values.append(float(np.mean(a)))
        elif red == "sum":
            values.append(float(np.sum(a)))
        elif red == "rms":
            values.append(float(np.sqrt(np.mean(a**2))))
        else:
            values.append(float(np.max(a)))
    return {"field": field_key, "reducer": red, "times": times, "values": values}


def combine_histories(
    h1: dict[str, Any],
    h2: dict[str, Any] | None = None,
    *,
    op: str = "add",
    scale: float = 1.0,
) -> dict[str, Any]:
    """Perform curve math on 1 or 2 history curves (``add, sub, mul, div, scale, derivative, integral``)."""
    t1 = np.asarray(h1.get("times") or [], dtype=float)
    v1 = np.asarray(h1.get("values") or [], dtype=float)
    op_l = str(op or "add").strip().lower()

    if op_l == "scale":
        return {"times": t1.tolist(), "values": (v1 * float(scale)).tolist(), "op": op_l}
    if op_l == "derivative":
        dv = np.gradient(v1, t1) if len(t1) >= 2 else np.zeros_like(v1)
        return {"times": t1.tolist(), "values": dv.tolist(), "op": op_l}
    if op_l == "integral":
        if len(t1) < 2:
            return {"times": t1.tolist(), "values": np.zeros_like(v1).tolist(), "op": op_l}
        dt = np.diff(t1)
        avg = 0.5 * (v1[:-1] + v1[1:])
        cum = np.concatenate(([0.0], np.cumsum(dt * avg)))
        return {"times": t1.tolist(), "values": cum.tolist(), "op": op_l}

    if h2 is None:
        return {"times": t1.tolist(), "values": v1.tolist(), "op": op_l}
    t2 = np.asarray(h2.get("times") or [], dtype=float)
    v2 = np.asarray(h2.get("values") or [], dtype=float)
    v2_interp = np.interp(t1, t2, v2) if (len(t2) >= 2 and not np.array_equal(t1, t2)) else v2[: len(t1)]
    if op_l == "sub":
        out = v1 - v2_interp
    elif op_l == "mul":
        out = v1 * v2_interp
    elif op_l == "div":
        out = np.where(np.abs(v2_interp) > 1e-30, v1 / v2_interp, 0.0)
    else:
        out = v1 + v2_interp
    return {"times": t1.tolist(), "values": out.tolist(), "op": op_l}


# ---------------------------------------------------------------------------
# 3D Post-Processing Visual Transforms (Mirror, Linear/Circular Pattern, Explode)
# ---------------------------------------------------------------------------

def mirror_mesh_and_fields(
    points: np.ndarray,
    faces: np.ndarray,
    scalars: np.ndarray | None = None,
    *,
    plane_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    plane_normal: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Mirror a surface mesh + scalar field across a symmetry plane and return combined original + mirror."""
    pts = np.asarray(points, dtype=float)
    f = np.asarray(faces, dtype=int)
    o = np.asarray(plane_origin, dtype=float).reshape(3)
    n = np.asarray(plane_normal, dtype=float).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-30)

    signed = (pts - o[None, :]) @ n
    mirrored_pts = pts - 2.0 * signed[:, None] * n[None, :]
    # Flip winding of mirrored faces so outward normals remain outward
    mirrored_f = f[:, ::-1] + len(pts)

    comb_pts = np.vstack((pts, mirrored_pts))
    comb_f = np.vstack((f, mirrored_f))
    comb_s = np.concatenate((scalars, scalars)) if scalars is not None else None
    return comb_pts, comb_f, comb_s


def linear_pattern_mesh_and_fields(
    points: np.ndarray,
    faces: np.ndarray,
    scalars: np.ndarray | None = None,
    *,
    count: int = 2,
    step_xyz: tuple[float, float, float] = (10.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Repeat a mesh + scalar field *count* times along *step_xyz*."""
    pts = np.asarray(points, dtype=float)
    f = np.asarray(faces, dtype=int)
    step = np.asarray(step_xyz, dtype=float).reshape(3)
    k = max(1, int(count))

    pts_list = [pts + i * step[None, :] for i in range(k)]
    f_list = [f + i * len(pts) for i in range(k)]
    s_out = np.tile(scalars, k) if scalars is not None else None
    return np.vstack(pts_list), np.vstack(f_list), s_out


def circular_pattern_mesh_and_fields(
    points: np.ndarray,
    faces: np.ndarray,
    scalars: np.ndarray | None = None,
    *,
    count: int = 4,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    total_angle_deg: float = 360.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Expand a cyclic-symmetry sector into *count* rotated copies around *(origin, axis)*."""
    from scipy.spatial.transform import Rotation

    pts = np.asarray(points, dtype=float)
    f = np.asarray(faces, dtype=int)
    o = np.asarray(origin, dtype=float).reshape(3)
    ax = np.asarray(axis, dtype=float).reshape(3)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-30)
    k = max(1, int(count))
    step_deg = float(total_angle_deg) / float(k)

    pts_list: list[np.ndarray] = []
    f_list: list[np.ndarray] = []
    rel = pts - o[None, :]
    for i in range(k):
        rot = Rotation.from_rotvec(math.radians(i * step_deg) * ax).as_matrix()
        pts_list.append(rel @ rot.T + o[None, :])
        f_list.append(f + i * len(pts))
    s_out = np.tile(scalars, k) if scalars is not None else None
    return np.vstack(pts_list), np.vstack(f_list), s_out


def explode_assembly_mesh(
    part_points_list: list[np.ndarray],
    factor: float = 0.5,
) -> list[np.ndarray]:
    """Offset each assembly part's points radially away from the global assembly centroid."""
    if not part_points_list or abs(float(factor)) <= 1e-12:
        return [np.asarray(p, dtype=float).copy() for p in part_points_list]
    all_pts = np.vstack([np.asarray(p, dtype=float) for p in part_points_list])
    global_c = all_pts.mean(axis=0)
    out: list[np.ndarray] = []
    for pts in part_points_list:
        arr = np.asarray(pts, dtype=float)
        part_c = arr.mean(axis=0)
        shift = float(factor) * (part_c - global_c)
        out.append(arr + shift[None, :])
    return out


__all__ = [
    "activate_result_increment",
    "circular_pattern_mesh_and_fields",
    "combine_histories",
    "compute_derived_field",
    "compute_increment_envelope",
    "evaluate_harmonic_phase",
    "explode_assembly_mesh",
    "extract_history_from_field",
    "extract_shell_layer_stress",
    "filter_field_values",
    "harmonic_magnitude_and_phase",
    "linear_pattern_mesh_and_fields",
    "mirror_mesh_and_fields",
    "principal_stresses",
    "transform_result_stress_to_csys",
]
