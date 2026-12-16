# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Spatial coordinate transforms, smooth SDF booleans, and field-driven grading.

Provides:
- Polynomial C1 smooth-union / smooth-intersection SDF blending (``smooth_max``, ``smooth_min``)
- Gradient-normalized TPMS fields ``f / |grad f|``: approximately uniform wall
  thickness across saddles and necks (first-order distance, not an exact SDF)
- Anisotropic cell pitches ``(Lx, Ly, Lz)``, Euler rotations, phase offsets
- Cartesian, Cylindrical (periodic across the seam), and Spherical coordinate systems
- Phase-integrated cell-size grading along a cell axis (continuous cells, no seams)
- Two-family hybrid TPMS sigmoid blending
- Field-driven relative density grading (linear, radial, surface distance,
  attractor points, sandboxed formulas, and external scalar point clouds)
- Extruded 2-D prismatic cells (hexagonal honeycomb, re-entrant auxetic
  honeycomb, triangular isogrid, square grid) with calibrated wall sizing.
"""
from __future__ import annotations

import ast
import math
from typing import Any, Callable

import numpy as np


# ── Smooth SDF Booleans (positive-inside convention matching geometry_lattice) ─


def smooth_max(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """C1 polynomial smooth union for positive-inside signed distance fields.

    When ``radius <= 0``, reduces exactly to ``np.maximum(a, b)``. Where an
    operand is infinite (an empty region field is ``-inf``) the polynomial is
    undefined (``inf * 0``); there the plain maximum is the correct union.
    """
    k = float(radius)
    if k <= 1e-12:
        return np.maximum(a, b)
    with np.errstate(invalid="ignore", over="ignore"):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        blended = b * h + a * (1.0 - h) + k * h * (1.0 - h)
    return np.where(np.isfinite(blended), blended, np.maximum(a, b))


def smooth_min(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """C1 polynomial smooth intersection for positive-inside signed distance fields.

    When ``radius <= 0``, reduces exactly to ``np.minimum(a, b)``.
    """
    k = float(radius)
    if k <= 1e-12:
        return np.minimum(a, b)
    return -smooth_max(-a, -b, k)


def gradient_normalized_tpms_sdf(
    implicit_field: np.ndarray,
    spacing: tuple[float, float, float] | np.ndarray,
    *,
    eps_floor: float = 1e-4,
) -> np.ndarray:
    """Convert raw Fourier TPMS level-set ``f`` to an approximate Euclidean SDF ``f / |grad f|``.

    Using central differences in physical coordinates yields nearly uniform
    physical wall thickness across saddles and narrow necks (critical for
    Neovius, I-WP, F-RD, and Lidinoid surfaces) and places the field in the
    same length units (mm) as CAD/skin/solid SDFs for smooth fillet blending.
    """
    f = np.asarray(implicit_field, dtype=np.float32)
    sp = tuple(max(float(s), 1e-9) for s in spacing)
    # Handle singleton axes gracefully (e.g., 2D preview slices)
    grad_sq = np.zeros_like(f, dtype=np.float32)
    for axis, h in enumerate(sp):
        if f.shape[axis] >= 2:
            g = np.gradient(f, h, axis=axis)
            grad_sq += g * g
    grad_mag = np.sqrt(grad_sq)
    # Clamp gradient floor using median gradient so stationary saddle points
    # never produce singular spikes.
    nonzero = grad_mag[grad_mag > 1e-12]
    scale_floor = max(float(np.median(nonzero)) * 0.15 if nonzero.size else 1.0, float(eps_floor))
    return (f / np.maximum(grad_mag, scale_floor)).astype(np.float32)


# ── Coordinate Systems, Anisotropic Pitch & Continuous Phase Integration ──────


def rotation_matrix_xyz(rot_deg: tuple[float, float, float]) -> np.ndarray:
    """Return 3x3 intrinsic XYZ Euler rotation matrix for angles in degrees."""
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return mz @ my @ mx


def integrated_linear_phase(
    coord: np.ndarray,
    lo: float,
    hi: float,
    pitch_start: float,
    pitch_end: float,
) -> np.ndarray:
    """Compute continuous cell coordinate ``u(x) = integral_{lo}^{x} ds / L(s)``.

    For linear pitch grading ``L(s) = L0 + (L1 - L0) * (s - lo) / (hi - lo)``,
    the exact closed-form integral is logarithmic, ensuring zero phase jumps,
    no doubled walls, and smooth continuous cell-size transition across the part.
    """
    p0 = max(float(pitch_start), 1e-9)
    p1 = max(float(pitch_end), 1e-9)
    span = max(float(hi - lo), 1e-9)
    s = np.asarray(coord, dtype=float) - float(lo)
    if abs(p1 - p0) <= 1e-9 * max(p0, p1):
        return s / p0
    slope = (p1 - p0) / span
    local_pitch = np.maximum(p0 + slope * s, min(p0, p1) * 0.25)
    return np.log(local_pitch / p0) / slope


CELL_SIZE_GRADING_MODES: tuple[str, ...] = (
    "Uniform", "Linear X", "Linear Y", "Linear Z", "Radial", "Formula", "Field File",
)
#: Cell-size modes whose size is a 3-D field, solved as a least-squares phase.
FIELD_CELL_SIZE_MODES = frozenset({"Formula", "Field File"})


def cell_size_field_function(
    mode: str,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    formula: str = "",
    field_path: str = "",
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Return ``L(x, y, z)``, the local X cell size in mm, of a cell-size field.

    ``Formula`` is a safe expression in ``x, y, z`` (mm), ``xn, yn, zn``
    (0..1 across the part's box) and ``r`` (mm from the box centre).
    ``Field File`` reads ``x, y, z, size`` points (see :func:`load_point_field`)
    and interpolates them by inverse-distance weighting.
    """
    lower = np.asarray(lower, dtype=float)[:3]
    upper = np.asarray(upper, dtype=float)[:3]
    span = np.maximum(upper - lower, 1e-12)
    centre = 0.5 * (lower + upper)

    def checked(values: np.ndarray, shape) -> np.ndarray:
        values = np.broadcast_to(np.asarray(values, dtype=float), shape)
        if not np.all(np.isfinite(values)) or float(np.min(values)) <= 0.0:
            raise ValueError("The cell-size field must be finite and positive everywhere in the part.")
        return values

    if mode == "Formula":
        expr = str(formula or "").strip()
        if not expr:
            raise ValueError("Enter a cell-size formula in x, y, z, xn, yn, zn or r (mm).")

        def formula_size(x, y, z):
            x, y, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                                          np.asarray(z, dtype=float))
            variables = {
                "x": x, "y": y, "z": z,
                "xn": (x - lower[0]) / span[0], "yn": (y - lower[1]) / span[1], "zn": (z - lower[2]) / span[2],
                "r": np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2),
            }
            return checked(evaluate_safe_spatial_formula(expr, variables), x.shape)

        return formula_size
    if mode == "Field File":
        if not str(field_path or "").strip():
            raise ValueError("Choose a cell-size field file with x, y, z, size (mm) columns.")
        from scipy.spatial import cKDTree

        points, values = load_point_field(field_path)
        finite = np.isfinite(values) & np.all(np.isfinite(points), axis=1)
        points, values = points[finite], values[finite]
        if not len(points) or float(np.min(values)) <= 0.0:
            raise ValueError("Every cell size in the field file must be a finite positive length (mm).")
        pad = 0.05 * span
        if not np.any(np.all((points >= lower - pad) & (points <= upper + pad), axis=1)):
            raise ValueError(
                "No point of the cell-size field lies within the part's bounding box. "
                "Check that the file uses the same model coordinates and units."
            )
        tree = cKDTree(points)
        k = min(8, len(points))

        def file_size(x, y, z):
            x, y, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                                          np.asarray(z, dtype=float))
            query = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
            distances, indices = tree.query(query, k=k)
            if k == 1:
                sized = values[indices]
            else:
                weights = 1.0 / np.maximum(distances, 1e-9) ** 2
                sized = np.sum(weights * values[indices], axis=1) / np.sum(weights, axis=1)
            return checked(sized.reshape(x.shape), x.shape)

        return file_size
    raise ValueError(f"{mode!r} is not a cell-size field mode.")


def cell_size_field_minimum(size_fn, lower: np.ndarray, upper: np.ndarray, samples: int = 33) -> float:
    """Smallest cell size of ``size_fn`` over the box, sampled on a regular grid."""
    axes = [np.linspace(float(lower[d]), float(upper[d]), samples) for d in range(3)]
    grid = np.meshgrid(*axes, indexing="ij")
    return float(np.min(size_fn(*grid)))


def _interpolate_axis(values: np.ndarray, axis: int, coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Piecewise-linear resampling along one axis; linear extrapolation past the ends."""
    index = np.clip(np.searchsorted(coarse, fine) - 1, 0, len(coarse) - 2)
    t = ((fine - coarse[index]) / (coarse[index + 1] - coarse[index])).astype(np.float32)
    shape = [1, 1, 1]
    shape[axis] = len(fine)
    t = t.reshape(shape)
    return np.take(values, index, axis=axis) * (1.0 - t) + np.take(values, index + 1, axis=axis) * t


def least_squares_cell_phase(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    pitch_xyz: tuple[float, float, float],
    size_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    phase_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    report: dict | None = None,
    max_nodes: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell coordinates whose cells best follow a 3-D cell-size field.

    The cell coordinate ``u_i`` should have gradient ``g_i = R e_i L0 / (L_i L(x))``:
    cells of size ``L(x)`` along X and ``L(x) L_i / L0`` along the other
    axes, in the (rotated) lattice frame. A field that varies across a cell
    axis has ``curl g != 0``, so no coordinate meets it exactly; this one
    minimizes ``integral |grad u_i - g_i|^2`` (Neumann Poisson problem, solved
    by cosine transform on a coarse grid and resampled linearly). The
    remaining relative Jacobian error is reported, not hidden.
    """
    from scipy.fft import dctn, idctn

    lower = np.asarray(lower, dtype=float)[:3]
    upper = np.asarray(upper, dtype=float)[:3]
    span = upper - lower
    if np.any(span <= 0.0):
        raise ValueError("A cell-size field needs a part with positive extent in X, Y and Z.")
    pitches = tuple(max(float(value), 1e-9) for value in pitch_xyz)
    smallest = cell_size_field_minimum(size_fn, lower, upper, 17)
    step = smallest / 4.0
    counts = [int(np.clip(math.ceil(float(span[d]) / step) + 1, 9, max_nodes)) for d in range(3)]
    coarse = [np.linspace(lower[d], upper[d], counts[d]) for d in range(3)]
    spacing = [float(coarse[d][1] - coarse[d][0]) for d in range(3)]
    sizes = np.asarray(size_fn(*np.meshgrid(*coarse, indexing="ij")), dtype=float)
    rotation = rotation_matrix_xyz(tuple(float(value) for value in rotation_deg))

    eigen = np.zeros(counts)
    for d in range(3):
        k = np.arange(counts[d])
        shape = [1, 1, 1]
        shape[d] = counts[d]
        eigen = eigen + ((2.0 - 2.0 * np.cos(np.pi * k / counts[d])) / spacing[d] ** 2).reshape(shape)
    eigen[0, 0, 0] = 1.0

    centre_index = tuple(c // 2 for c in counts)
    coarse_phase = []
    errors_sq = np.zeros(counts)
    target_sq = np.zeros(counts)
    for i in range(3):
        rate = pitches[0] / (pitches[i] * sizes)
        rhs = np.zeros(counts)
        targets = []
        for d in range(3):
            target = rotation[d, i] * rate
            targets.append(target)
            edge = 0.5 * (np.take(target, np.arange(counts[d] - 1), axis=d)
                          + np.take(target, np.arange(1, counts[d]), axis=d))
            pad = [(0, 0)] * 3
            pad[d] = (1, 1)
            padded = np.pad(edge, pad)
            rhs += (np.take(padded, np.arange(counts[d]), axis=d)
                    - np.take(padded, np.arange(1, counts[d] + 1), axis=d)) / spacing[d]
        transformed = dctn(rhs, type=2, norm="ortho") / eigen
        transformed[0, 0, 0] = 0.0
        phase = idctn(transformed, type=2, norm="ortho")
        phase -= phase[centre_index]
        coarse_phase.append(phase)
        gradient = np.gradient(phase, *spacing)
        for d in range(3):
            errors_sq += (gradient[d] - targets[d]) ** 2
            target_sq += targets[d] ** 2

    relative = np.sqrt(errors_sq / np.maximum(target_sq, 1e-30))
    if report is not None:
        report.update({
            "method": "Least-squares cell coordinates (Neumann Poisson)",
            "solve_grid": list(counts),
            "smallest_cell_mm": float(np.min(sizes)),
            "largest_cell_mm": float(np.max(sizes)),
            "cell_size_error_rms": float(np.sqrt(np.mean(relative ** 2))),
            "cell_size_error_p95": float(np.quantile(relative, 0.95)),
            "cell_size_error_max": float(np.max(relative)),
        })

    result = []
    for i in range(3):
        values = coarse_phase[i].astype(np.float32)
        for d in range(3):
            values = _interpolate_axis(values, d, coarse[d], np.asarray(axes[d], dtype=float))
        result.append((values + np.float32(float(phase_offset[i]))).astype(np.float32))
    return result[0], result[1], result[2]


def build_cell_coordinates(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    pitch_xyz: tuple[float, float, float],
    *,
    coordinate_system: str = "Cartesian",
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    phase_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cylindrical_axis: str = "Z",
    cylindrical_circumferential_cells: int = 12,
    cell_size_grading_mode: str = "Uniform",
    cell_size_end_mm: float = 0.0,
    cell_size_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    report: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map physical grid axes ``(ax, ay, az)`` into normalized unit-cell coordinates ``(u, v, w)``.

    Returns either broadcastable 1-D arrays (fast separable Cartesian case) or
    3-D float32 arrays (rotated, cylindrical, spherical, or radially graded).

    ``Linear X/Y/Z`` grades one cell axis exactly (closed-form phase
    integral): the world axis when unrotated, the rotated cell axis otherwise,
    and in cylindrical coordinates only the cylinder axis. In cylindrical and
    spherical coordinates ``Radial`` grades the radial cell coordinate exactly.
    In Cartesian coordinates ``Radial``, ``Formula`` and ``Field File`` are 3-D
    cell-size fields: no coordinate meets those exactly, so the least-squares
    one is used (:func:`least_squares_cell_phase`) and its error goes into
    ``report``. Combinations with no such axis are refused, not dropped.
    """
    csys = str(coordinate_system or "Cartesian").strip()
    px, py, pz = (max(float(v), 1e-9) for v in pitch_xyz)
    ox, oy, oz = (float(v) for v in phase_offset)
    rx, ry, rz = (float(v) for v in rotation_deg)
    gmode = str(cell_size_grading_mode or "Uniform").strip()
    if gmode not in CELL_SIZE_GRADING_MODES:
        raise ValueError(f"Unsupported cell-size grading mode: {gmode!r}.")
    has_rot = max(abs(rx), abs(ry), abs(rz)) > 1e-9
    if gmode in FIELD_CELL_SIZE_MODES:
        if csys != "Cartesian":
            raise ValueError(f"{gmode} cell-size grading needs Cartesian lattice coordinates.")
        if cell_size_fn is None:
            raise ValueError(f"{gmode} cell-size grading needs a cell-size field.")
        return least_squares_cell_phase(
            axes, lower, upper, (px, py, pz), cell_size_fn,
            rotation_deg=(rx, ry, rz), phase_offset=(ox, oy, oz), report=report,
        )
    p_end = float(cell_size_end_mm) if float(cell_size_end_mm or 0.0) > 0.0 else px
    grad_axis = {"Linear X": 0, "Linear Y": 1, "Linear Z": 2}.get(gmode, -1)
    if gmode != "Uniform" and abs(p_end - px) <= 1e-9 * px:
        gmode, grad_axis = "Uniform", -1

    # Fast separable Cartesian path when unrotated and uniform/axial-linear graded
    if csys not in {"Cartesian", "Cylindrical", "Spherical"}:
        raise ValueError(f"Unsupported lattice coordinate system: {csys!r}.")
    if csys == "Cartesian" and gmode == "Radial":
        # The cell size grows linearly with the distance from the part's box
        # centre. No Cartesian coordinate has cells of size L(r) both along
        # and across the radius; the least-squares one comes closest (on a
        # 6 -> 12 mm cube 7.6 % RMS cell-size error, against 19 % for scaling
        # the radial phase) and reports what is left.
        centre_r = 0.5 * (np.asarray(lower, dtype=float) + np.asarray(upper, dtype=float))
        r_max = max(float(np.linalg.norm(0.5 * (np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))), 1e-9)

        def radial_size(x, y, z):
            r = np.sqrt((x - centre_r[0]) ** 2 + (y - centre_r[1]) ** 2 + (z - centre_r[2]) ** 2)
            return px + (p_end - px) * np.minimum(r / r_max, 1.0)

        return least_squares_cell_phase(
            axes, lower, upper, (px, py, pz), radial_size,
            rotation_deg=(rx, ry, rz), phase_offset=(ox, oy, oz), report=report,
        )
    if csys == "Cartesian" and not has_rot and gmode in {"Uniform", "Linear X", "Linear Y", "Linear Z"}:
        ax_list = []
        pitches = (px, py, pz)
        offsets = (ox, oy, oz)
        for dim in range(3):
            a = np.asarray(axes[dim], dtype=float)
            if dim == grad_axis:
                u = integrated_linear_phase(a, float(lower[dim]), float(upper[dim]), pitches[dim], p_end) + offsets[dim]
            else:
                u = (a - float(lower[dim])) / pitches[dim] + offsets[dim]
            shape = tuple(len(a) if i == dim else 1 for i in range(3))
            ax_list.append(u.reshape(shape))
        return ax_list[0], ax_list[1], ax_list[2]

    # Full 3-D coordinate mapping (chunked-friendly float32)
    center = 0.5 * (np.asarray(lower, dtype=float) + np.asarray(upper, dtype=float))
    x3, y3, z3 = np.meshgrid(
        np.asarray(axes[0], dtype=np.float32) - np.float32(center[0]),
        np.asarray(axes[1], dtype=np.float32) - np.float32(center[1]),
        np.asarray(axes[2], dtype=np.float32) - np.float32(center[2]),
        indexing="ij",
    )
    if has_rot:
        rot = rotation_matrix_xyz((rx, ry, rz)).astype(np.float32)
        # Inverse rotation maps world points into rotated lattice frame
        rt = rot.T
        nx = rt[0, 0] * x3 + rt[0, 1] * y3 + rt[0, 2] * z3
        ny = rt[1, 0] * x3 + rt[1, 1] * y3 + rt[1, 2] * z3
        nz = rt[2, 0] * x3 + rt[2, 1] * y3 + rt[2, 2] * z3
        x3, y3, z3 = nx, ny, nz

    if csys == "Cylindrical":
        axis_key = str(cylindrical_axis or "Z").strip().upper()
        if axis_key == "X":
            axial, p1, p2 = x3, y3, z3
        elif axis_key == "Y":
            axial, p1, p2 = y3, z3, x3
        else:
            axial, p1, p2 = z3, x3, y3
        axis_dim = {"X": 0, "Y": 1, "Z": 2}.get(axis_key, 2)
        if grad_axis >= 0 and grad_axis != axis_dim:
            raise ValueError(
                f"{gmode} cell-size grading has no cell axis in cylindrical coordinates about "
                f"{axis_key}. Use Radial, or Linear {axis_key} along the cylinder axis."
            )
        r = np.sqrt(p1 * p1 + p2 * p2)
        theta = np.arctan2(p2, p1)  # [-pi, pi]
        n_theta = max(3, int(cylindrical_circumferential_cells))
        if gmode == "Radial":
            r_max = max(float(r.max()), 1e-6)
            u = integrated_linear_phase(r, 0.0, r_max, px, p_end).astype(np.float32) + np.float32(ox)
        else:
            u = (r / np.float32(px)) + np.float32(ox)
        # An integer number of cells around 2*pi keeps the field periodic across the seam.
        v = (theta * np.float32(n_theta / (2.0 * math.pi))) + np.float32(oy)
        if grad_axis == axis_dim:
            # Along the (possibly rotated) cylinder axis, between the part's extremes on it.
            w = integrated_linear_phase(
                axial, float(axial.min()), float(axial.max()), pz, p_end
            ).astype(np.float32) + np.float32(oz)
        else:
            w = ((axial + np.float32(center[axis_dim] - lower[axis_dim])) / np.float32(pz)) + np.float32(oz)
        return u, v, w

    if csys == "Spherical":
        if grad_axis >= 0:
            raise ValueError(
                f"{gmode} cell-size grading has no cell axis in spherical coordinates. Use Radial."
            )
        r = np.sqrt(x3 * x3 + y3 * y3 + z3 * z3)
        theta = np.arctan2(y3, x3)
        phi = np.arccos(np.clip(z3 / np.maximum(r, np.float32(1e-9)), np.float32(-1.0), np.float32(1.0)))
        n_az = max(4, int(cylindrical_circumferential_cells))
        n_el = max(2, n_az // 2)
        if gmode == "Radial":
            r_max = max(float(r.max()), 1e-6)
            u = integrated_linear_phase(r, 0.0, r_max, px, p_end).astype(np.float32) + np.float32(ox)
        else:
            u = (r / np.float32(px)) + np.float32(ox)
        v = (theta * np.float32(n_az / (2.0 * math.pi))) + np.float32(oy)
        w = (phi * np.float32(n_el / math.pi)) + np.float32(oz)
        return u, v, w

    # Rotated or radially graded Cartesian
    half_span = np.float32(0.5) * (np.asarray(upper, dtype=np.float32) - np.asarray(lower, dtype=np.float32))
    local = (x3, y3, z3)
    pitches = (px, py, pz)
    offsets = (ox, oy, oz)
    result = []
    for dim in range(3):
        coord = local[dim]
        if dim == grad_axis:
            # Grade along the rotated cell axis between the part's extremes
            # on that axis, so the end cell size is reached at the far side.
            lo_l, hi_l = float(coord.min()), float(coord.max())
            result.append(integrated_linear_phase(coord, lo_l, hi_l, pitches[dim], p_end).astype(np.float32)
                          + np.float32(offsets[dim]))
        else:
            result.append((coord + half_span[dim]) / np.float32(pitches[dim]) + np.float32(offsets[dim]))
    return result[0], result[1], result[2]



def _inverse_linear_phase(u: np.ndarray, lo: float, hi: float, pitch_start: float, pitch_end: float) -> np.ndarray:
    """Position ``lo + s`` whose :func:`integrated_linear_phase` is ``u``."""
    p0 = max(float(pitch_start), 1e-9)
    p1 = max(float(pitch_end), 1e-9)
    span = max(float(hi - lo), 1e-9)
    u = np.asarray(u, dtype=float)
    if abs(p1 - p0) <= 1e-9 * max(p0, p1):
        return float(lo) + u * p0
    slope = (p1 - p0) / span
    return float(lo) + p0 * np.expm1(u * slope) / slope


class CellCoordinateInverse:
    """Physical points of given cell coordinates: the inverse of :func:`build_cell_coordinates`.

    ``extent_lower``/``extent_upper`` are the extreme sample positions of the
    grid the forward map was built on, because a graded or radial map takes its
    end points from that grid. Uniform, linear, rotated, cylindrical and
    spherical maps invert in closed form. Least-squares maps (3-D cell-size
    fields, Cartesian Radial) are tabulated on a grid and inverted by Newton
    iteration. Points below the radial origin or past a pole are clamped onto
    it, where the cells of a curvilinear map collapse.
    """

    def __init__(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
        pitch_xyz: tuple[float, float, float],
        *,
        extent_lower: np.ndarray,
        extent_upper: np.ndarray,
        coordinate_system: str = "Cartesian",
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        phase_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        cylindrical_axis: str = "Z",
        cylindrical_circumferential_cells: int = 12,
        cell_size_grading_mode: str = "Uniform",
        cell_size_end_mm: float = 0.0,
        cell_size_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        max_nodes_per_axis: int = 160,
    ) -> None:
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.pitches = tuple(max(float(v), 1e-9) for v in pitch_xyz)
        self.offsets = tuple(float(v) for v in phase_offset)
        self.csys = str(coordinate_system or "Cartesian").strip()
        rot = tuple(float(v) for v in rotation_deg)
        self.has_rot = max(abs(v) for v in rot) > 1e-9
        self.rot = rotation_matrix_xyz(rot) if self.has_rot else np.eye(3)
        self.center = 0.5 * (self.lower + self.upper)
        gmode = str(cell_size_grading_mode or "Uniform").strip()
        p_end = float(cell_size_end_mm) if float(cell_size_end_mm or 0.0) > 0.0 else self.pitches[0]
        self.grad_axis = {"Linear X": 0, "Linear Y": 1, "Linear Z": 2}.get(gmode, -1)
        if gmode not in FIELD_CELL_SIZE_MODES and gmode != "Uniform" and abs(p_end - self.pitches[0]) <= 1e-9 * self.pitches[0]:
            gmode, self.grad_axis = "Uniform", -1
        self.gmode, self.p_end = gmode, p_end
        self.axis_key = str(cylindrical_axis or "Z").strip().upper()
        self.n_theta = max(3, int(cylindrical_circumferential_cells))
        lo_e = np.asarray(extent_lower, dtype=float)
        hi_e = np.asarray(extent_upper, dtype=float)
        corners = np.array([[(lo_e, hi_e)[i][0], (lo_e, hi_e)[j][1], (lo_e, hi_e)[k][2]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        self.local_corners = (corners - self.center) @ self.rot  # rows: R^T (x - c)
        self.lsq = gmode in FIELD_CELL_SIZE_MODES or (self.csys == "Cartesian" and gmode == "Radial")
        if self.lsq:
            pad = max(self.pitches) if gmode != "Radial" else max(self.pitches + (p_end,))
            lo_g, hi_g = lo_e - pad, hi_e + pad
            step = min(self.pitches) / 8.0
            if cell_size_fn is not None:
                step = min(step, cell_size_field_minimum(cell_size_fn, self.lower, self.upper) / 8.0)
            counts = np.clip(np.ceil((hi_g - lo_g) / step).astype(int) + 1, 9, int(max_nodes_per_axis))
            self.grid_axes = tuple(np.linspace(lo_g[d], hi_g[d], counts[d]) for d in range(3))
            forward = build_cell_coordinates(
                self.grid_axes, self.lower, self.upper, self.pitches,
                coordinate_system=self.csys, rotation_deg=rot, phase_offset=self.offsets,
                cylindrical_axis=self.axis_key, cylindrical_circumferential_cells=self.n_theta,
                cell_size_grading_mode=gmode, cell_size_end_mm=cell_size_end_mm, cell_size_fn=cell_size_fn,
            )
            from scipy.interpolate import RegularGridInterpolator

            shape = tuple(int(c) for c in counts)
            self.forward = [RegularGridInterpolator(self.grid_axes, np.broadcast_to(np.asarray(c, dtype=float), shape),
                                                    bounds_error=False, fill_value=None) for c in forward]
            stride = max(1, int(np.ceil((np.prod(counts) / 200_000.0) ** (1.0 / 3.0))))
            sub = tuple(axis[::stride] for axis in self.grid_axes)
            points = np.stack(np.meshgrid(*sub, indexing="ij"), axis=-1).reshape((-1, 3))
            values = np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), shape)[::stride, ::stride, ::stride].ravel()
                                      for c in forward])
            from scipy.spatial import cKDTree

            self._seed_points, self._seed_tree = points, cKDTree(values)
            self._step = float(np.min([(a[-1] - a[0]) / max(len(a) - 1, 1) for a in self.grid_axes]))

    def valid(self, cell_points: np.ndarray) -> np.ndarray:
        """Cell coordinates the forward map can produce.

        A radial coordinate below the origin or a polar one past a pole has no
        physical point; the closed-form inverse would clamp it onto the axis
        and invent members there.
        """
        u = np.asarray(cell_points, dtype=float).reshape((-1, 3))
        ok = np.ones(len(u), dtype=bool)
        if self.csys in {"Cylindrical", "Spherical"} and not self.lsq:
            ok &= u[:, 0] >= self.offsets[0] - 1e-9
        if self.csys == "Spherical" and not self.lsq:
            n_el = max(2, max(4, self.n_theta) // 2)
            ok &= (u[:, 2] >= self.offsets[2] - 1e-9) & (u[:, 2] <= self.offsets[2] + n_el + 1e-9)
        return ok

    def _from_local(self, local: np.ndarray) -> np.ndarray:
        return self.center + local @ self.rot.T

    def _forward_points(self, points: np.ndarray) -> np.ndarray:
        return np.column_stack([f(points) for f in self.forward])

    def __call__(self, cell_points: np.ndarray) -> np.ndarray:
        u = np.asarray(cell_points, dtype=float).reshape((-1, 3))
        if self.lsq:
            return self._newton(u)
        px, py, pz = self.pitches
        ox, oy, oz = self.offsets
        if self.csys == "Cartesian":
            if not self.has_rot:
                out = np.empty_like(u)
                for d in range(3):
                    if d == self.grad_axis:
                        out[:, d] = _inverse_linear_phase(u[:, d] - self.offsets[d], self.lower[d], self.upper[d],
                                                          self.pitches[d], self.p_end)
                    else:
                        out[:, d] = self.lower[d] + (u[:, d] - self.offsets[d]) * self.pitches[d]
                return out
            half_span = 0.5 * (self.upper - self.lower)
            local = np.empty_like(u)
            for d in range(3):
                if d == self.grad_axis:
                    lo_l, hi_l = float(self.local_corners[:, d].min()), float(self.local_corners[:, d].max())
                    local[:, d] = _inverse_linear_phase(u[:, d] - self.offsets[d], lo_l, hi_l, self.pitches[d], self.p_end)
                else:
                    local[:, d] = (u[:, d] - self.offsets[d]) * self.pitches[d] - half_span[d]
            return self._from_local(local)
        if self.csys == "Cylindrical":
            axis_dim = {"X": 0, "Y": 1, "Z": 2}.get(self.axis_key, 2)
            planar = [(1, 2), (2, 0), (0, 1)][axis_dim]
            radial = np.hypot(self.local_corners[:, planar[0]], self.local_corners[:, planar[1]])
            if self.gmode == "Radial":
                r = _inverse_linear_phase(u[:, 0] - ox, 0.0, float(radial.max()), px, self.p_end)
            else:
                r = (u[:, 0] - ox) * px
            r = np.maximum(r, 0.0)
            theta = (u[:, 1] - oy) * (2.0 * math.pi / self.n_theta)
            if self.grad_axis == axis_dim:
                lo_a, hi_a = float(self.local_corners[:, axis_dim].min()), float(self.local_corners[:, axis_dim].max())
                axial = _inverse_linear_phase(u[:, 2] - oz, lo_a, hi_a, pz, self.p_end)
            else:
                axial = (u[:, 2] - oz) * pz - (self.center[axis_dim] - self.lower[axis_dim])
            local = np.empty_like(u)
            local[:, axis_dim] = axial
            local[:, planar[0]] = r * np.cos(theta)
            local[:, planar[1]] = r * np.sin(theta)
            return self._from_local(local)
        # Spherical
        radius = np.linalg.norm(self.local_corners, axis=1)
        n_az = max(4, self.n_theta)
        n_el = max(2, n_az // 2)
        if self.gmode == "Radial":
            r = _inverse_linear_phase(u[:, 0] - ox, 0.0, float(radius.max()), px, self.p_end)
        else:
            r = (u[:, 0] - ox) * px
        r = np.maximum(r, 0.0)
        theta = (u[:, 1] - oy) * (2.0 * math.pi / n_az)
        phi = np.clip((u[:, 2] - oz) * (math.pi / n_el), 0.0, math.pi)
        local = np.column_stack([r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)])
        return self._from_local(local)

    def _newton(self, u: np.ndarray) -> np.ndarray:
        _, nearest = self._seed_tree.query(u)
        x = self._seed_points[nearest].copy()
        lo = np.array([a[0] for a in self.grid_axes])
        hi = np.array([a[-1] for a in self.grid_axes])
        h = 0.25 * self._step
        for _ in range(40):
            f = self._forward_points(x) - u
            if float(np.max(np.abs(f))) < 1e-7:
                break
            jac = np.empty((len(x), 3, 3))
            for d in range(3):
                shifted = x.copy()
                shifted[:, d] += h
                jac[:, :, d] = (self._forward_points(shifted) - u - f) / h
            step = np.linalg.solve(jac, f[:, :, None])[:, :, 0]
            # A damped step keeps a far initial guess from leaving the table.
            limit = 2.0 * self._step
            scale = np.minimum(1.0, limit / np.maximum(np.linalg.norm(step, axis=1), 1e-30))
            x = np.clip(x - step * scale[:, None], lo, hi)
        return x


# ── Field-Driven Relative Density Grading & Hybrid S-Blending ─────────────────


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "clip": np.clip,
    "pi": math.pi,
}


def evaluate_safe_spatial_formula(
    expr: str,
    variables: dict[str, np.ndarray | float],
) -> np.ndarray:
    """AST-sandboxed evaluator for spatial field expressions ``f(x, y, z, xn, yn, zn, r, d)``."""
    tree = ast.parse(str(expr).strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in _SAFE_FUNCS and not callable(_SAFE_FUNCS[node.id]):
                return _SAFE_FUNCS[node.id]
            raise ValueError(f"Unknown variable {node.id!r} in spatial field formula.")
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError("Unsupported unary operator in spatial formula.")
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return np.power(left, right)
            raise ValueError("Unsupported binary operator in spatial formula.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if callable(fn):
                args = [_eval(a) for a in node.args]
                return fn(*args)
            raise ValueError(f"Unsupported function {node.func.id!r} in spatial formula.")
        raise ValueError(f"Disallowed expression construct: {type(node).__name__}.")

    return np.asarray(_eval(tree), dtype=np.float32)


GRADING_MODES: tuple[str, ...] = (
    "Uniform", "Linear X", "Linear Y", "Linear Z", "Radial",
    "Surface Distance", "Attractor", "Formula", "Field File",
)


def parse_attractors(text: str) -> list[tuple[float, float, float, float]]:
    """Parse ``"x, y, z, r; x, y, z, r"`` (rows split by ``;`` or new lines) in model units."""
    rows: list[tuple[float, float, float, float]] = []
    for raw in str(text or "").replace("\n", ";").split(";"):
        item = raw.strip()
        if not item:
            continue
        parts = [p for p in item.replace(",", " ").split() if p]
        if len(parts) != 4:
            raise ValueError(f"Attractor {item!r} needs four numbers: x, y, z, radius.")
        try:
            x, y, z, r = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Attractor {item!r} contains a non-numeric value.") from exc
        if not all(math.isfinite(v) for v in (x, y, z, r)) or r <= 0.0:
            raise ValueError(f"Attractor {item!r} needs finite coordinates and a positive radius.")
        rows.append((x, y, z, r))
    return rows


def load_point_field(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a scalar point cloud for density grading.

    ``.npy`` holds an ``(N, 4)`` array. Text files (``.csv``, ``.txt``,
    ``.xyz``, ``.dat``) hold one point per row; the first four numeric columns
    are ``x, y, z, value`` in model units, further columns are ignored and
    rows without four numbers (headers, comments) are skipped.
    """
    from pathlib import Path

    target = Path(str(path or "").strip())
    if not str(path or "").strip():
        raise ValueError("Field File grading needs a point-cloud file (x, y, z, value).")
    if not target.is_file():
        raise ValueError(f"Density field file not found: {target}")
    if target.suffix.lower() == ".npy":
        data = np.load(target, allow_pickle=False)
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError("A .npy density field must be an (N, 4) array of x, y, z, value.")
        data = data[:, :4]
    else:
        rows = []
        with target.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.split("#", 1)[0].strip()
                if not text:
                    continue
                numbers = []
                for token in text.replace(",", " ").replace(";", " ").replace("\t", " ").split():
                    try:
                        numbers.append(float(token))
                    except ValueError:
                        break
                    if len(numbers) == 4:
                        break
                if len(numbers) == 4:
                    rows.append(numbers)
        if not rows:
            raise ValueError(f"No rows with x, y, z, value were found in {target.name}.")
        data = np.asarray(rows, dtype=float)
    finite = np.all(np.isfinite(data), axis=1)
    data = data[finite]
    if len(data) < 2:
        raise ValueError("The density field file needs at least two finite points.")
    return data[:, :3].copy(), data[:, 3].copy()


def evaluate_density_grading_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    mode: str = "Uniform",
    min_density: float = 0.15,
    max_density: float = 0.55,
    envelope_sdf: np.ndarray | None = None,
    formula: str = "",
    attractors: list[tuple[float, float, float, float]] | None = None,
    fea_points: np.ndarray | None = None,
    fea_values: np.ndarray | None = None,
    field_invert: bool = False,
) -> np.ndarray | None:
    """Evaluate a spatially varying relative-density field ``rho(x, y, z) in (0, 1)``.

    Supported modes:
    - ``Uniform``: returns ``None`` (caller keeps uniform target density)
    - ``Linear X`` / ``Linear Y`` / ``Linear Z``: ramp from ``min_density`` to ``max_density``
    - ``Radial``: ramp outward from the Z axis through the body centre
    - ``Surface Distance``: dense near outer CAD surface (``max_density``) to light core (``min_density``)
    - ``Attractor``: Gaussian local reinforcement around ``[(x, y, z, radius_mm), ...]``
    - ``Formula``: safe math expression in ``x, y, z, xn, yn, zn, r, d``
    - ``Field File`` (alias ``FEA Field``): an external scalar point cloud, e.g. a
      nodal von Mises stress or strain-energy export, mapped by inverse-distance
      weighting; ``field_invert`` maps high values to low density.
    """
    m = str(mode or "Uniform").strip()
    if m == "FEA Field":
        m = "Field File"
    if m == "Uniform" or not m:
        return None
    dims = tuple(len(a) for a in axes)
    lo_rho = float(np.clip(min_density, 0.02, 0.98))
    hi_rho = float(np.clip(max_density, 0.02, 0.98))
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    span = np.maximum(hi - lo, 1e-9)

    if m in {"Linear X", "Linear Y", "Linear Z"}:
        dim = {"Linear X": 0, "Linear Y": 1, "Linear Z": 2}[m]
        t = np.clip((np.asarray(axes[dim], dtype=float) - lo[dim]) / span[dim], 0.0, 1.0)
        vals = (lo_rho + (hi_rho - lo_rho) * t).astype(np.float32)
        shape = tuple(len(axes[i]) if i == dim else 1 for i in range(3))
        return np.broadcast_to(vals.reshape(shape), dims).copy()

    if m == "Surface Distance":
        if envelope_sdf is None:
            raise ValueError("Surface Distance grading requires the envelope signed distance field.")
        pos = np.maximum(envelope_sdf, np.float32(0.0))
        d_max = max(float(pos.max()), 1e-6)
        # 0 at surface -> hi_rho, d_max at core -> lo_rho
        t = np.clip(pos / np.float32(d_max), np.float32(0.0), np.float32(1.0))
        return (hi_rho + (lo_rho - hi_rho) * t).astype(np.float32)

    center = 0.5 * (lo + hi)
    x3, y3, z3 = np.meshgrid(
        np.asarray(axes[0], dtype=np.float32),
        np.asarray(axes[1], dtype=np.float32),
        np.asarray(axes[2], dtype=np.float32),
        indexing="ij",
    )

    if m == "Radial":
        r = np.sqrt((x3 - np.float32(center[0])) ** 2 + (y3 - np.float32(center[1])) ** 2)
        r_max = max(float(r.max()), 1e-6)
        t = np.clip(r / np.float32(r_max), np.float32(0.0), np.float32(1.0))
        return (lo_rho + (hi_rho - lo_rho) * t).astype(np.float32)

    if m == "Attractor":
        pts_att = list(attractors or [])
        if not pts_att:
            raise ValueError("Attractor grading needs at least one attractor point (x, y, z, radius).")
        w = np.zeros(dims, dtype=np.float32)
        for ax, ay, az, rad in pts_att:
            rr = max(float(rad), 1e-6)
            d2 = (x3 - np.float32(ax)) ** 2 + (y3 - np.float32(ay)) ** 2 + (z3 - np.float32(az)) ** 2
            w = np.maximum(w, np.exp(-d2 / np.float32(2.0 * rr * rr)))
        return (lo_rho + (hi_rho - lo_rho) * w).astype(np.float32)

    if m == "Formula":
        expr = str(formula or "").strip() or f"{lo_rho:.4g} + {hi_rho - lo_rho:.4g} * zn"
        xn = np.clip((x3 - np.float32(lo[0])) / np.float32(span[0]), np.float32(0.0), np.float32(1.0))
        yn = np.clip((y3 - np.float32(lo[1])) / np.float32(span[1]), np.float32(0.0), np.float32(1.0))
        zn = np.clip((z3 - np.float32(lo[2])) / np.float32(span[2]), np.float32(0.0), np.float32(1.0))
        r = np.sqrt((x3 - np.float32(center[0])) ** 2 + (y3 - np.float32(center[1])) ** 2 + (z3 - np.float32(center[2])) ** 2)
        d_surf = np.maximum(envelope_sdf, np.float32(0.0)) if envelope_sdf is not None else np.zeros(dims, dtype=np.float32)
        raw = evaluate_safe_spatial_formula(
            expr, {"x": x3, "y": y3, "z": z3, "xn": xn, "yn": yn, "zn": zn, "r": r, "d": d_surf}
        )
        raw = np.broadcast_to(raw, dims)
        return np.clip(raw, min(lo_rho, hi_rho, 0.02), max(lo_rho, hi_rho, 0.98)).astype(np.float32)

    if m == "Field File":
        if fea_points is None or fea_values is None:
            raise ValueError("Field File grading requires point coordinates and scalar values.")
        values = np.asarray(fea_values, dtype=float)
        if field_invert:
            values = -values
        return map_fea_field_to_density(
            axes, fea_points, values, min_density=lo_rho, max_density=hi_rho
        )

    raise ValueError(f"Unsupported lattice density grading mode: {m!r}.")


def map_fea_field_to_density(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    points: np.ndarray,
    values: np.ndarray,
    *,
    min_density: float = 0.15,
    max_density: float = 0.65,
    k_neighbors: int = 8,
    percentile_clip: tuple[float, float] = (5.0, 98.0),
) -> np.ndarray:
    """Map an external FEA nodal field (e.g. von Mises stress) or CSV cloud onto a 3-D density grid.

    Uses inverse-distance weighting (IDW) over ``k_neighbors`` nearest points
    via ``scipy.spatial.cKDTree`` and robust percentile normalization so single
    stress-concentration nodes do not starve the rest of the lattice.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape((-1, 3))
    vals = np.asarray(values, dtype=float).reshape(-1)
    if len(pts) != len(vals) or not len(pts):
        raise ValueError("FEA field mapping requires matching non-empty point and value arrays.")
    finite = np.isfinite(vals) & np.all(np.isfinite(pts), axis=1)
    pts, vals = pts[finite], vals[finite]
    if not len(pts):
        raise ValueError("FEA field contains no finite samples.")

    v_lo, v_hi = np.percentile(vals, percentile_clip)
    if v_hi <= v_lo + 1e-12:
        norm_vals = np.full(len(vals), 0.5, dtype=float)
    else:
        norm_vals = np.clip((vals - v_lo) / (v_hi - v_lo), 0.0, 1.0)

    tree = cKDTree(pts)
    k = min(max(1, int(k_neighbors)), len(pts))
    dims = tuple(len(a) for a in axes)
    out = np.empty(dims, dtype=np.float32)
    if len(axes[0]) and len(axes[1]) and len(axes[2]):
        # A cloud from another model or unit system would otherwise map one
        # nearest value over the whole part without any sign of a problem.
        grid_lo = np.array([float(np.min(a)) for a in axes])
        grid_hi = np.array([float(np.max(a)) for a in axes])
        pad = 0.05 * np.maximum(grid_hi - grid_lo, 1e-9)
        inside = np.all((pts >= grid_lo - pad) & (pts <= grid_hi + pad), axis=1)
        if not np.any(inside):
            raise ValueError(
                "No point of the density field lies within the part's bounding box. "
                "Check that the file uses the same model coordinates and units."
            )

    # Chunk along X to bound peak RAM on large recovery grids
    y2, z2 = np.meshgrid(axes[1], axes[2], indexing="ij")
    yz = np.column_stack((y2.ravel(), z2.ravel()))
    n_slice = len(yz)
    for ix, xv in enumerate(axes[0]):
        q = np.empty((n_slice, 3), dtype=float)
        q[:, 0] = float(xv)
        q[:, 1:] = yz
        dists, idxs = tree.query(q, k=k)
        if k == 1:
            interp = norm_vals[idxs]
        else:
            w = 1.0 / np.maximum(dists, 1e-9) ** 2
            interp = np.sum(w * norm_vals[idxs], axis=1) / np.sum(w, axis=1)
        out[ix] = (min_density + (max_density - min_density) * interp).reshape(dims[1], dims[2]).astype(np.float32)
    return out


def sigmoid_blend_weight(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    axis: str = "Z",
    midpoint: float = 0.5,
    transition_width: float = 0.15,
    envelope_sdf: np.ndarray | None = None,
) -> np.ndarray:
    """Compute smooth sigmoid weight ``w in [0, 1]`` for multi-morphology hybrid TPMS blending."""
    dims = tuple(len(a) for a in axes)
    key = str(axis or "Z").strip().upper()
    width = max(float(transition_width), 1e-4)
    mid = float(midpoint)
    if key == "SURFACE" and envelope_sdf is not None:
        pos = np.maximum(envelope_sdf, np.float32(0.0))
        d_max = max(float(pos.max()), 1e-6)
        t = pos / np.float32(d_max)
    elif key == "RADIAL":
        center = 0.5 * (np.asarray(lower, dtype=float) + np.asarray(upper, dtype=float))
        x3, y3, _ = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        r = np.sqrt((x3 - center[0]) ** 2 + (y3 - center[1]) ** 2)
        t = r / max(float(r.max()), 1e-6)
    else:
        dim = {"X": 0, "Y": 1, "Z": 2}.get(key, 2)
        span = max(float(upper[dim] - lower[dim]), 1e-9)
        t1d = (np.asarray(axes[dim], dtype=float) - float(lower[dim])) / span
        shape = tuple(len(axes[i]) if i == dim else 1 for i in range(3))
        t = np.broadcast_to(t1d.reshape(shape), dims)
    z = np.clip((t - mid) / (0.25 * width), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ── 2-D Prismatic Cell Level Sets ─────────────────────────────────────────────
#
# Pitch convention, shared with ``structures._honeycomb_lattice``: the hexagon's
# across-corners width equals the pitch (circumradius = pitch / 2), the square
# and auxetic cells are one pitch square, and the triangle side is one pitch.
# Wall half-thickness for a relative density is read from the sorted wall
# distances of one exact 2-D period, so junction overlaps are counted the same
# way the extruded geometry counts them: no thin-wall formula is involved.

_SQRT3 = math.sqrt(3.0)

#: One exact rectangular period of each 2-D pattern, in pitch units.
_PRISMATIC_PERIODS: dict[str, tuple[float, float]] = {
    "honeycomb": (0.5 * _SQRT3, 1.5),
    "triangular_honeycomb": (1.0, _SQRT3),
    "square_grid": (1.0, 1.0),
    "auxetic_honeycomb": (1.0, 1.0),
}

_AUXETIC_SEGMENTS = (
    ((0.0, 0.5), (0.28, 0.5)),
    ((0.72, 0.5), (1.0, 0.5)),
    ((0.28, 0.5), (0.12, 0.14)),
    ((0.28, 0.5), (0.12, 0.86)),
    ((0.72, 0.5), (0.88, 0.14)),
    ((0.72, 0.5), (0.88, 0.86)),
    ((0.12, 0.14), (0.88, 0.14)),
    ((0.12, 0.86), (0.88, 0.86)),
    ((0.50, 0.0), (0.50, 0.14)),
    ((0.50, 0.86), (0.50, 1.0)),
)

_PRISMATIC_CURVES: dict[tuple[str, float], tuple[np.ndarray, np.ndarray, float]] = {}


def _prismatic_key(base_key: str) -> str:
    key = str(base_key or "honeycomb").strip().lower()
    if key not in _PRISMATIC_PERIODS:
        raise ValueError(f"{base_key!r} is not a prismatic lattice family.")
    return key


def _line_scale(normal: tuple[float, float], stretch: tuple[float, float]) -> float:
    """Physical-over-cell distance factor of lines with unit ``normal`` in a stretched cell.

    A line family ``n . c = k`` in cell coordinates lies at ``(S^-1 n) . x = k``
    in the stretched cell ``x = S c``, so cell distances scale by ``1 / |S^-1 n|``.
    """
    return 1.0 / math.hypot(normal[0] / stretch[0], normal[1] / stretch[1])


def _stretch_pair(stretch) -> tuple[float, float]:
    s1, s2 = (float(value) for value in (stretch if stretch is not None else (1.0, 1.0)))
    if not (s1 > 0.0 and s2 > 0.0 and math.isfinite(s1) and math.isfinite(s2)):
        raise ValueError("Prismatic cell stretch must be positive.")
    return s1, s2


def prismatic_wall_distance(
    base_key: str,
    c1: np.ndarray,
    c2: np.ndarray,
    stretch: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Distance to the nearest wall midline, in pitch units, at cell coordinates ``(c1, c2)``.

    ``stretch`` is the in-plane cell size over the pitch, ``(L1, L2) / L``.
    Distances are measured in the stretched cell, so a rectangular grid or a
    stretched hexagon keeps one wall thickness in every direction.
    """
    key = _prismatic_key(base_key)
    s1, s2 = _stretch_pair(stretch)
    c1 = np.asarray(c1)
    c2 = np.asarray(c2)
    if key == "square_grid":
        dx = np.abs(np.mod(c1, 1.0) - 0.5)
        dy = np.abs(np.mod(c2, 1.0) - 0.5)
        return np.minimum((0.5 - dx) * s1, (0.5 - dy) * s2)
    if key == "triangular_honeycomb":
        # Three families of parallel lines at 0, 60 and 120 degrees, spaced by
        # the triangle height h; together they bound equilateral triangles of side 1.
        h = 0.5 * _SQRT3
        d0 = np.abs(np.mod(c2 / h + 0.5, 1.0) - 0.5) * h * _line_scale((0.0, 1.0), (s1, s2))
        d1 = (np.abs(np.mod((0.5 * c2 + 0.5 * _SQRT3 * c1) / h + 0.5, 1.0) - 0.5) * h
              * _line_scale((0.5 * _SQRT3, 0.5), (s1, s2)))
        d2 = (np.abs(np.mod((0.5 * c2 - 0.5 * _SQRT3 * c1) / h + 0.5, 1.0) - 0.5) * h
              * _line_scale((-0.5 * _SQRT3, 0.5), (s1, s2)))
        return np.minimum(d0, np.minimum(d1, d2))
    if key == "auxetic_honeycomb":
        # Re-entrant bow-tie cell on [0, 1]^2, periodic in both directions.
        u_mod = np.mod(c1, 1.0) * s1
        v_mod = np.mod(c2, 1.0) * s2
        best = np.full(np.broadcast_shapes(u_mod.shape, v_mod.shape), np.inf, dtype=np.float32)
        for (ax, ay), (bx, by) in _AUXETIC_SEGMENTS:
            ax, bx, ay, by = ax * s1, bx * s1, ay * s2, by * s2
            vx_s, vy_s = bx - ax, by - ay
            lsq = max(vx_s * vx_s + vy_s * vy_s, 1e-12)
            t = np.clip(((u_mod - ax) * vx_s + (v_mod - ay) * vy_s) / lsq, 0.0, 1.0)
            dx = (u_mod - ax) - t * vx_s
            dy = (v_mod - ay) - t * vy_s
            np.minimum(best, np.sqrt(dx * dx + dy * dy), out=best)
        return best
    # Regular hexagons, circumradius 1/2. In doubled coordinates the hexagon
    # has circumradius 1, rows 1.5 apart and columns sqrt(3) apart. Its edges
    # have normals at 0 and +-60 degrees; each signed edge distance is scaled
    # into the stretched cell before the convex-polygon maximum.
    x2 = np.asarray(c1) * 2.0
    y2 = np.asarray(c2) * 2.0
    k0 = _line_scale((1.0, 0.0), (s1, s2))
    k1 = _line_scale((0.5, 0.5 * _SQRT3), (s1, s2))
    best = np.full(np.broadcast_shapes(x2.shape, y2.shape), np.inf, dtype=np.float32)
    for row_offset in (-1, 0, 1):
        row = np.rint(y2 / 1.5) + row_offset
        col = np.rint(x2 / _SQRT3 - 0.5 * np.mod(row, 2.0))
        dx = np.abs(x2 - _SQRT3 * (col + 0.5 * np.mod(row, 2.0)))
        dy = np.abs(y2 - 1.5 * row)
        border = np.maximum((dx - 0.5 * _SQRT3) * k0, (0.5 * dx + 0.5 * _SQRT3 * dy - 0.5 * _SQRT3) * k1)
        np.minimum(best, np.abs(border), out=best)
    return best * 0.5


def _prismatic_curve(base_key: str, stretch=(1.0, 1.0)) -> tuple[np.ndarray, np.ndarray, float]:
    key = _prismatic_key(base_key)
    s1, s2 = _stretch_pair(stretch)
    cache_key = (key, round(s2 / s1, 4))
    cached = _PRISMATIC_CURVES.get(cache_key)
    if cached is not None:
        fractions, half_walls, opening = cached
        return fractions, half_walls * s1, opening * s1
    period_x, period_y = _PRISMATIC_PERIODS[key]
    ratio = s2 / s1
    samples = 384
    nx = samples
    ny = max(8, int(round(samples * period_y * ratio / period_x)))
    c1 = ((np.arange(nx) + 0.5) / nx * period_x)[:, None]
    c2 = ((np.arange(ny) + 0.5) / ny * period_y)[None, :]
    distances = np.sort(np.asarray(prismatic_wall_distance(key, c1, c2, (1.0, ratio)), dtype=float).ravel())
    fractions = np.linspace(0.001, 0.999, 999)
    curve = (fractions, np.quantile(distances, fractions), float(distances[-1]))
    if len(_PRISMATIC_CURVES) > 64:
        _PRISMATIC_CURVES.clear()
    _PRISMATIC_CURVES[cache_key] = curve
    return curve[0], curve[1] * s1, curve[2] * s1


def prismatic_half_wall_for_density(
    base_key: str, relative: np.ndarray | float, stretch=(1.0, 1.0),
) -> np.ndarray:
    """Wall half-thickness, in pitch units, whose extruded walls occupy ``relative`` of the cell."""
    fractions, half_walls, _ = _prismatic_curve(base_key, stretch)
    rho = np.clip(np.asarray(relative, dtype=float), fractions[0], fractions[-1])
    return np.interp(rho, fractions, half_walls)


def prismatic_opening_width(base_key: str) -> float:
    """Diameter of the largest circle inside one cell opening, in pitch units.

    A wall at least this thick closes the cell. Hexagon: sqrt(3)/2, square: 1,
    triangle: sqrt(3)/3.
    """
    return 2.0 * _prismatic_curve(base_key)[2]


def prismatic_level_field(
    base_key: str,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    shape: tuple[int, int, int],
    pitch: float,
    thickness: float,
    relative: np.ndarray | float | None,
    *,
    extrusion_axis: str = "Z",
    cell_sizes: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Positive-inside signed distance of extruded 2-D cells.

    ``honeycomb`` (regular hexagons), ``auxetic_honeycomb`` (re-entrant
    bow-ties), ``triangular_honeycomb`` (isogrid) and ``square_grid``. The
    wall is never thinner than ``thickness``; above that it is sized to
    ``relative`` from the calibrated period of the pattern. ``cell_sizes`` are
    the X, Y, Z cell sizes of a Cartesian cell; the two in the cross-section
    stretch the pattern, and walls are measured in the stretched cell.
    """
    ax_key = str(extrusion_axis or "Z").strip().upper()
    if ax_key == "X":
        c1, c2, dims = v, w, (1, 2)
    elif ax_key == "Y":
        c1, c2, dims = w, u, (2, 0)
    else:
        c1, c2, dims = u, v, (0, 1)

    p = max(float(pitch), 1e-9)
    stretch = (1.0, 1.0) if cell_sizes is None else tuple(float(cell_sizes[d]) / p for d in dims)
    half_wall_min = 0.5 * max(float(thickness), 1e-6)
    dist = np.asarray(prismatic_wall_distance(base_key, c1, c2, stretch), dtype=np.float32) * np.float32(p)
    if relative is not None:
        half_wall = np.maximum(half_wall_min, p * prismatic_half_wall_for_density(base_key, relative, stretch))
    else:
        half_wall = half_wall_min
    return np.broadcast_to(np.asarray(half_wall, dtype=np.float32) - dist, shape).astype(np.float32).copy()


__all__ = [
    "CellCoordinateInverse",
    "CELL_SIZE_GRADING_MODES",
    "FIELD_CELL_SIZE_MODES",
    "GRADING_MODES",
    "cell_size_field_function",
    "cell_size_field_minimum",
    "least_squares_cell_phase",
    "build_cell_coordinates",
    "evaluate_density_grading_field",
    "evaluate_safe_spatial_formula",
    "gradient_normalized_tpms_sdf",
    "integrated_linear_phase",
    "load_point_field",
    "map_fea_field_to_density",
    "parse_attractors",
    "prismatic_half_wall_for_density",
    "prismatic_level_field",
    "prismatic_opening_width",
    "prismatic_wall_distance",
    "rotation_matrix_xyz",
    "sigmoid_blend_weight",
    "smooth_max",
    "smooth_min",
]
