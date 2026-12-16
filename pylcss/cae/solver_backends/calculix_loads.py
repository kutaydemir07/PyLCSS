# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX amplitudes, bolt pre-tension, hydrostatic/variable/mapped loads, thermal loads/BCs, and initial fields."""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import id_lines


# ---------------------------------------------------------------------------
# Safe Spatial Expression Evaluator for Variable / Equation Loads & BCs
# ---------------------------------------------------------------------------

_SAFE_FUNCS: dict[str, Any] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "where": np.where,
    "clip": np.clip,
    "pi": math.pi,
    "e": math.e,
}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: np.power(a, b),
    ast.Mod: lambda a, b: a % b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def evaluate_spatial_expression(
    expression: str,
    coords: np.ndarray,
    extra_vars: dict[str, float | np.ndarray] | None = None,
) -> np.ndarray:
    """Safely evaluate a mathematical expression ``f(x, y, z[, r, theta])`` over ``coords (N, 3)``."""
    pts = np.asarray(coords, dtype=float).reshape(-1, 3)
    n = pts.shape[0]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    env: dict[str, Any] = {
        **_SAFE_FUNCS,
        "x": x, "y": y, "z": z,
        "X": x, "Y": y, "Z": z,
        "r": r, "R": r, "theta": theta,
    }
    if extra_vars:
        env.update(extra_vars)

    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
    except SyntaxError as exc:
        raise SolverBackendError(f"Invalid spatial expression {expression!r}: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise SolverBackendError(f"Unknown symbol {node.id!r} in spatial expression.")
            return env[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            lv, rv = _eval(node.left), _eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                return lv < rv
            if isinstance(op, ast.LtE):
                return lv <= rv
            if isinstance(op, ast.Gt):
                return lv > rv
            if isinstance(op, ast.GtE):
                return lv >= rv
            if isinstance(op, ast.Eq):
                return lv == rv
            if isinstance(op, ast.NotEq):
                return lv != rv
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if not callable(fn):
                raise SolverBackendError(f"Disallowed function {node.func.id!r} in spatial expression.")
            args = [_eval(a) for a in node.args]
            return fn(*args)
        raise SolverBackendError(f"Unsupported syntax in spatial expression: {ast.dump(node)}")

    result = _eval(tree)
    arr = np.broadcast_to(np.asarray(result, dtype=float), (n,)).copy()
    if not np.all(np.isfinite(arr)):
        raise SolverBackendError(f"Spatial expression {expression!r} produced non-finite values.")
    return arr


# ---------------------------------------------------------------------------
# Time Amplitudes (*AMPLITUDE)
# ---------------------------------------------------------------------------

def emit_amplitude_card(
    name: str,
    points: list[tuple[float, float]],
    *,
    time_type: str = "STEP TIME",
) -> list[str]:
    """Emit CalculiX ``*AMPLITUDE`` from ``[(time, value), ...]`` pairs."""
    if len(points) < 2:
        raise SolverBackendError(f"Amplitude {name!r} requires at least two (time, value) points.")
    tt = str(time_type or "STEP TIME").strip().upper()
    if tt not in {"STEP TIME", "TOTAL TIME"}:
        raise SolverBackendError(f"Unsupported amplitude time type: {time_type!r}.")
    hdr = f"*AMPLITUDE, NAME={name}"
    if tt == "TOTAL TIME":
        hdr += ", TIME=TOTAL TIME"
    lines = [hdr]
    flat: list[str] = []
    for t_val, a_val in points:
        flat.append(f"{float(t_val):.12g}, {float(a_val):.12g}")
    # CalculiX allows up to 4 (time, amp) pairs per data line
    for idx in range(0, len(flat), 4):
        lines.append(", ".join(flat[idx : idx + 4]))
    return lines


# ---------------------------------------------------------------------------
# Bolt Pre-Tension (*PRE-TENSION SECTION)
# ---------------------------------------------------------------------------

def emit_pretension_section(
    *,
    surface_name: str,
    pretension_node_id: int,
    normal: tuple[float, float, float] | None = None,
) -> list[str]:
    """Emit CalculiX ``*PRE-TENSION SECTION`` model-level cards."""
    lines = [
        "*NODE",
        f"{int(pretension_node_id)}, 0.0, 0.0, 0.0",
        f"*PRE-TENSION SECTION, SURFACE={surface_name}, NODE={int(pretension_node_id)}",
    ]
    if normal is not None:
        vec = np.asarray(normal, dtype=float).reshape(3)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-30)
        lines.append(f"{vec[0]:.12g}, {vec[1]:.12g}, {vec[2]:.12g}")
    return lines


def emit_pretension_step_load(
    pretension_node_id: int,
    *,
    mode: str = "Force",
    value: float = 1000.0,
    lock_fixed: bool = False,
    amplitude: str | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(boundary_lines, cload_lines)`` for a bolt pre-tension step or subsequent lock step."""
    nid = int(pretension_node_id)
    if lock_fixed:
        return [f"*BOUNDARY, FIXED", f"{nid}, 1, 1"], []
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    if str(mode or "Force").strip().lower() == "displacement":
        return [f"*BOUNDARY{amp_kw}", f"{nid}, 1, 1, {float(value):.12g}"], []
    return [], [f"*CLOAD{amp_kw}", f"{nid}, 1, {float(value):.12g}"]


# ---------------------------------------------------------------------------
# Hydrostatic, Spatially Variable, and Mapped (CSV) Pressures & Tractions
# ---------------------------------------------------------------------------

def hydrostatic_face_pressures(
    face_centroids: np.ndarray,
    *,
    fluid_density: float,
    gravity_vector: tuple[float, float, float],
    free_surface_point: tuple[float, float, float],
    surface_pressure: float = 0.0,
    clamp_positive: bool = True,
) -> np.ndarray:
    """Compute hydrostatic pressure ``p(x) = p0 + rho * g · (x - x0)`` at face centroids.

    In mm-N-tonne-MPa-s units: water density ``rho = 1e-9 tonne/mm^3``,
    ``g = (0, -9810, 0) mm/s^2`` -> depth 1000 mm gives ``p = 0.00981 MPa``.
    """
    pts = np.asarray(face_centroids, dtype=float).reshape(-1, 3)
    x0 = np.asarray(free_surface_point, dtype=float).reshape(3)
    gvec = np.asarray(gravity_vector, dtype=float).reshape(3)
    p = float(surface_pressure) + float(fluid_density) * ((pts - x0[None, :]) @ gvec)
    if clamp_positive:
        p = np.maximum(p, 0.0)
    return p


def map_csv_field_to_points(
    source_points: np.ndarray,
    source_values: np.ndarray,
    target_points: np.ndarray,
    *,
    k_neighbors: int = 4,
    power: float = 2.0,
) -> np.ndarray:
    """Interpolate scalar or vector field values from imported points onto target coordinates via IDW."""
    from scipy.spatial import cKDTree

    src_p = np.asarray(source_points, dtype=float).reshape(-1, 3)
    src_v = np.asarray(source_values, dtype=float)
    tgt_p = np.asarray(target_points, dtype=float).reshape(-1, 3)
    if src_p.shape[0] == 0:
        raise SolverBackendError("Mapped field source contains no points.")
    k = min(max(1, int(k_neighbors)), src_p.shape[0])
    tree = cKDTree(src_p)
    dists, idxs = tree.query(tgt_p, k=k)
    if k == 1:
        return src_v[idxs].copy()
    dists = np.asarray(dists, dtype=float)
    idxs = np.asarray(idxs, dtype=int)
    exact = dists[:, 0] <= 1e-12
    weights = 1.0 / np.power(np.maximum(dists, 1e-12), float(power))
    weights /= np.sum(weights, axis=1, keepdims=True)
    if src_v.ndim == 1:
        out = np.sum(weights * src_v[idxs], axis=1)
        out[exact] = src_v[idxs[exact, 0]]
    else:
        out = np.einsum("ij,ijk->ik", weights, src_v[idxs])
        out[exact] = src_v[idxs[exact, 0]]
    return out


def load_mapped_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a CSV file of ``x, y, z, val1[, val2, val3]`` (skipping optional header row)."""
    rows: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        for row in reader:
            cleaned = [tok.strip() for tok in row if tok.strip()]
            if len(cleaned) < 4:
                continue
            try:
                rows.append([float(v) for v in cleaned])
            except ValueError:
                continue
    if not rows:
        raise SolverBackendError(f"No numeric (x, y, z, value) rows found in {path}.")
    arr = np.asarray(rows, dtype=float)
    pts = arr[:, :3]
    vals = arr[:, 3] if arr.shape[1] == 4 else arr[:, 3:]
    return pts, vals


def emit_per_face_dload_pressures(
    faces: list[tuple[int, int]],
    pressures: np.ndarray,
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit CalculiX ``*DLOAD`` lines with element-specific pressure values (hydrostatic/variable/mapped)."""
    if not faces:
        return []
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    lines = [f"*DLOAD{amp_kw}"]
    for (el_id, face_id), p_val in zip(faces, np.asarray(pressures, dtype=float).tolist()):
        if abs(p_val) > 1e-15:
            lines.append(f"{int(el_id)}, P{int(face_id)}, {p_val:.12g}")
    return lines if len(lines) > 1 else []


def emit_body_force_dload(
    elset: str,
    force_density_xyz: tuple[float, float, float],
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit CalculiX volumetric body force ``*DLOAD`` (``BX``, ``BY``, ``BZ``)."""
    bx, by, bz = (float(v) for v in force_density_xyz[:3])
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    lines = [f"*DLOAD{amp_kw}"]
    for label, val in (("BX", bx), ("BY", by), ("BZ", bz)):
        if abs(val) > 1e-16:
            lines.append(f"{elset}, {label}, {val:.12g}")
    return lines if len(lines) > 1 else []


# ---------------------------------------------------------------------------
# Thermal BCs, Loads & Physical Constants + Initial Conditions
# ---------------------------------------------------------------------------

def emit_physical_constants(
    *,
    absolute_zero: float = -273.15,
    stefan_boltzmann: float = 5.670374419e-11,
) -> list[str]:
    """Emit ``*PHYSICAL CONSTANTS`` (default Stefan-Boltzmann in mW/(mm^2*K^4) for mm-N-s-C-mW)."""
    return [
        f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO={float(absolute_zero):.12g}, "
        f"STEFAN BOLTZMANN={float(stefan_boltzmann):.12g}"
    ]


def emit_initial_temperature(nset: str, temperature: float) -> list[str]:
    return ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"{nset}, {float(temperature):.12g}"]


def with_initial_temperature(deck: str, temperature: float | None) -> str:
    """Give every node of a written deck the initial *temperature* (°C).

    The card goes right before the first ``*STEP``, after any initial
    temperature a load wrote for its own nodes, so the whole model starts at
    *temperature*: a Body Temperature load then strains from it.
    """
    if temperature is None:
        return deck
    lines = deck.split("\n")
    node_ids: list[int] = []
    in_nodes = False
    first_step = None
    for index, line in enumerate(lines):
        text = line.strip()
        if text.startswith("*") and not text.startswith("**"):
            keyword = text.split(",", 1)[0].strip().upper()
            in_nodes = keyword == "*NODE"
            if keyword == "*STEP":
                first_step = index
                break
            continue
        if in_nodes and text:
            try:
                node_ids.append(int(text.split(",", 1)[0]))
            except ValueError:
                pass
    if first_step is None or not node_ids:
        return deck
    card = [
        "*NSET, NSET=PYLCSS_INITIAL_T",
        *id_lines(sorted(set(node_ids))),
        *emit_initial_temperature("PYLCSS_INITIAL_T", float(temperature)),
    ]
    return "\n".join(lines[:first_step] + card + lines[first_step:])


def emit_initial_velocity(
    node_ids_1based: np.ndarray,
    coords: np.ndarray,
    *,
    translational: tuple[float, float, float] = (0.0, 0.0, 0.0),
    angular: tuple[float, float, float] = (0.0, 0.0, 0.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[str]:
    """Emit ``*INITIAL CONDITIONS, TYPE=VELOCITY`` (supports translational + rigid angular spin)."""
    v0 = np.asarray(translational, dtype=float).reshape(3)
    omega = np.asarray(angular, dtype=float).reshape(3)
    o = np.asarray(origin, dtype=float).reshape(3)
    pts = np.asarray(coords, dtype=float).reshape(-1, 3)
    vels = v0[None, :] + np.cross(omega[None, :], pts - o[None, :])
    lines = ["*INITIAL CONDITIONS, TYPE=VELOCITY"]
    for nid, vec in zip(np.asarray(node_ids_1based, dtype=int).tolist(), vels):
        for dof in range(3):
            if abs(float(vec[dof])) > 1e-16:
                lines.append(f"{nid}, {dof + 1}, {float(vec[dof]):.12g}")
    return lines if len(lines) > 1 else []


def emit_temperature_bc(
    nset: str,
    temperature: float,
    *,
    amplitude: str | None = None,
) -> list[str]:
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    return [f"*BOUNDARY{amp_kw}", f"{nset}, 11, 11, {float(temperature):.12g}"]


def emit_body_temperature_load(
    nset: str,
    temperature: float,
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit ``*TEMPERATURE`` load for thermal expansion in mechanical static/dynamic steps."""
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    return [f"*TEMPERATURE{amp_kw}", f"{nset}, {float(temperature):.12g}"]


def emit_cflux(
    node_ids_1based: np.ndarray,
    total_heat_flow: float,
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit concentrated nodal heat flux ``*CFLUX`` distributed over nodes."""
    nodes = np.asarray(node_ids_1based, dtype=int).reshape(-1)
    if nodes.size == 0:
        raise SolverBackendError("Concentrated heat flux matched no nodes.")
    per_node = float(total_heat_flow) / float(nodes.size)
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    lines = [f"*CFLUX{amp_kw}"]
    for nid in nodes.tolist():
        lines.append(f"{nid}, 11, {per_node:.12g}")
    return lines


def emit_dflux(
    target: str | list[tuple[int, int]],
    flux_value: float,
    *,
    body_heat: bool = False,
    amplitude: str | None = None,
) -> list[str]:
    """Emit surface heat flux (``S<face>`` per element face) or volumetric body heat (``BF``) via ``*DFLUX``."""
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    if body_heat or isinstance(target, str):
        code = "BF" if body_heat else "S"
        return [f"*DFLUX{amp_kw}", f"{target}, {code}, {float(flux_value):.12g}"]
    lines = [f"*DFLUX{amp_kw}"]
    for eid, fid in target:
        lines.append(f"{int(eid)}, S{int(fid)}, {float(flux_value):.12g}")
    return lines if len(lines) > 1 else []


def emit_convection_film(
    target: str | list[tuple[int, int]],
    sink_temperature: float,
    film_coefficient: float,
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit convective heat transfer ``*FILM`` (per element face ``F<face>`` for CalculiX)."""
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    if isinstance(target, str):
        return [
            f"*FILM{amp_kw}",
            f"{target}, F, {float(sink_temperature):.12g}, {float(film_coefficient):.12g}",
        ]
    lines = [f"*FILM{amp_kw}"]
    for eid, fid in target:
        lines.append(
            f"{int(eid)}, F{int(fid)}, {float(sink_temperature):.12g}, {float(film_coefficient):.12g}"
        )
    return lines if len(lines) > 1 else []


def emit_radiation(
    target: str | list[tuple[int, int]],
    ambient_temperature: float,
    emissivity: float,
    *,
    amplitude: str | None = None,
) -> list[str]:
    """Emit surface thermal radiation ``*RADIATE`` (per element face ``R<face>`` for CalculiX)."""
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    if isinstance(target, str):
        return [
            f"*RADIATE{amp_kw}",
            f"{target}, R, {float(ambient_temperature):.12g}, {float(emissivity):.12g}",
        ]
    lines = [f"*RADIATE{amp_kw}"]
    for eid, fid in target:
        lines.append(
            f"{int(eid)}, R{int(fid)}, {float(ambient_temperature):.12g}, {float(emissivity):.12g}"
        )
    return lines if len(lines) > 1 else []


__all__ = [
    "emit_amplitude_card",
    "emit_body_force_dload",
    "emit_body_temperature_load",
    "emit_cflux",
    "emit_convection_film",
    "emit_dflux",
    "emit_initial_temperature",
    "with_initial_temperature",
    "emit_initial_velocity",
    "emit_per_face_dload_pressures",
    "emit_physical_constants",
    "emit_pretension_section",
    "emit_pretension_step_load",
    "emit_radiation",
    "emit_temperature_bc",
    "evaluate_spatial_expression",
    "hydrostatic_face_pressures",
    "load_mapped_csv",
    "map_csv_field_to_points",
]
