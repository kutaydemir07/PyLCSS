# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Loads of the CalculiX input file: amplitudes, pressures that vary in space, heat and temperatures."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError


# ---------------------------------------------------------------------------
# Amplitudes over time (*AMPLITUDE)
# ---------------------------------------------------------------------------

def amplitude_card(name: str, points: Sequence[Sequence[float]]) -> list[str]:
    """``*AMPLITUDE`` of ``(time, factor)`` points; the time counts from the start of a step."""
    pairs = [f"{time:.12g}, {factor:.12g}" for time, factor in points]
    return [f"*AMPLITUDE, NAME={name}", *(", ".join(pairs[start:start + 4]) for start in range(0, len(pairs), 4))]


# ---------------------------------------------------------------------------
# Hydrostatic pressure, and pressure from an expression or a CSV file
# ---------------------------------------------------------------------------

def hydrostatic_pressures(
    points: np.ndarray, *, fluid_density: float, gravity: np.ndarray, free_surface_point: tuple[float, float, float],
) -> np.ndarray:
    """Pressure ``rho g · (x - x0)`` of a fluid at *points*; it is zero above the free surface."""
    depth = np.asarray(points, dtype=float) - np.asarray(free_surface_point, dtype=float)
    return np.maximum(fluid_density * (depth @ gravity), 0.0)


def map_csv_field_to_points(
    source_points: np.ndarray,
    source_values: np.ndarray,
    target_points: np.ndarray,
    *,
    k_neighbors: int = 4,
    power: float = 2.0,
) -> np.ndarray:
    """Interpolate imported values at other coordinates by inverse distance weighting."""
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
    """Read a CSV file of ``x, y, z, val1[, val2, val3]`` with an optional header line.

    Every other line has to hold numbers in the same columns; a line that does
    not would leave a hole in the field.
    """
    source = Path(path)
    if not source.is_file():
        raise SolverBackendError(f"Mapped field file not found: {source}")
    rows: list[list[float]] = []
    header_seen = False
    with source.open("r", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.reader(fh)
        for row in reader:
            cells = [token.strip() for token in row]
            while cells and not cells[-1]:
                cells.pop()
            if not cells or cells[0].startswith("#"):
                continue
            try:
                values = [float(token) for token in cells]
            except ValueError:
                if not rows and not header_seen:
                    header_seen = True
                    continue
                raise SolverBackendError(
                    f"{source.name}, line {reader.line_num}: {', '.join(cells)!r} is not a row of numbers. "
                    "Use x, y, z, value with a decimal point."
                ) from None
            if len(values) < 4 or not all(math.isfinite(value) for value in values):
                raise SolverBackendError(
                    f"{source.name}, line {reader.line_num}: a row needs x, y, z and at least one finite value.")
            if rows and len(values) != len(rows[0]):
                raise SolverBackendError(
                    f"{source.name}, line {reader.line_num} has {len(values)} columns; the lines above have {len(rows[0])}.")
            rows.append(values)
    if not rows:
        raise SolverBackendError(f"No numeric (x, y, z, value) rows found in {source}.")
    arr = np.asarray(rows, dtype=float)
    pts = arr[:, :3]
    vals = arr[:, 3] if arr.shape[1] == 4 else arr[:, 3:]
    return pts, vals


def _amplitude(name: str | None) -> str:
    return f", AMPLITUDE={name}" if name else ""


def emit_per_face_dload_pressures(
    faces: list[tuple[int, int]], pressures: np.ndarray, *, amplitude: str | None = None,
) -> list[str]:
    """Return ``*DLOAD`` lines with one pressure per element face."""
    rows = [f"{element}, P{face}, {pressure:.12g}"
            for (element, face), pressure in zip(faces, np.asarray(pressures, dtype=float).tolist())
            if abs(pressure) > 1e-15]
    return [f"*DLOAD{_amplitude(amplitude)}", *rows] if rows else []


def emit_body_force_dload(
    elset: str, density: tuple[float, float, float], *, amplitude: str | None = None,
) -> list[str]:
    """Return the ``*DLOAD`` lines of a force per volume."""
    rows = [f"{elset}, {label}, {value:.12g}" for label, value in zip(("BX", "BY", "BZ"), density) if abs(value) > 1e-16]
    return [f"*DLOAD{_amplitude(amplitude)}", *rows] if rows else []


# ---------------------------------------------------------------------------
# Heat and temperatures
# ---------------------------------------------------------------------------

def emit_temperature_bc(nset: str, temperature: float, *, amplitude: str | None = None) -> list[str]:
    return [f"*BOUNDARY{_amplitude(amplitude)}", f"{nset}, 11, 11, {temperature:.12g}"]


def emit_body_temperature_load(nset: str, temperature: float, *, amplitude: str | None = None) -> list[str]:
    """Return the ``*TEMPERATURE`` load that causes thermal expansion."""
    return [f"*TEMPERATURE{_amplitude(amplitude)}", f"{nset}, {temperature:.12g}"]


def emit_cflux(node_shares: dict[int, float], heat_flow: float, *, amplitude: str | None = None) -> list[str]:
    """The ``*CFLUX`` lines of a total heat flow; *node_shares* maps node numbers to their part of it."""
    return [f"*CFLUX{_amplitude(amplitude)}"] + [
        f"{node}, 11, {heat_flow * share:.12g}" for node, share in node_shares.items() if share]


def emit_heat_generation(elset: str, density: float, *, amplitude: str | None = None) -> list[str]:
    return [f"*DFLUX{_amplitude(amplitude)}", f"{elset}, BF, {density:.12g}"]


def emit_heat_flux(faces: list[tuple[int, int]], flux: float, *, amplitude: str | None = None) -> list[str]:
    return [f"*DFLUX{_amplitude(amplitude)}", *(f"{element}, S{face}, {flux:.12g}" for element, face in faces)]


def emit_convection(
    faces: list[tuple[int, int]], sink_temperature: float, film_coefficient: float, *, amplitude: str | None = None,
) -> list[str]:
    return [f"*FILM{_amplitude(amplitude)}", *(
        f"{element}, F{face}, {sink_temperature:.12g}, {film_coefficient:.12g}" for element, face in faces)]


def emit_radiation(
    faces: list[tuple[int, int]], ambient_temperature: float, emissivity: float, *, amplitude: str | None = None,
) -> list[str]:
    return [f"*RADIATE{_amplitude(amplitude)}", *(
        f"{element}, R{face}, {ambient_temperature:.12g}, {emissivity:.12g}" for element, face in faces)]
