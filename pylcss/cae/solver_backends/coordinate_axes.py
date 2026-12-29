# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Coordinate systems and material directions, and tensors in them."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError


def basis_from_normal(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit vectors ``(e1, e2)`` with ``e1`` parallel to ``normal``."""
    e1 = np.asarray(normal, dtype=float).reshape(3)
    norm = float(np.linalg.norm(e1))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise SolverBackendError("Cannot build a local frame from a zero normal vector.")
    e1 = e1 / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e2 = ref - float(np.dot(ref, e1)) * e1
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def csys_basis(csys: dict[str, Any], points: np.ndarray | None = None) -> np.ndarray:
    """Compute orthonormal basis matrix ``Q`` (columns = e1, e2, e3) for a CoordinateSystem.

    For ``Rectangular`` returns ``(3, 3)``. For ``Cylindrical`` with ``points``
    of shape ``(N, 3)``, returns ``(N, 3, 3)`` with columns ``(e_r, e_theta, e_z)``.
    """
    ctype = str(csys.get("type") or "Rectangular").strip()
    origin = np.asarray(csys.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    if ctype == "Cylindrical":
        axis = np.asarray(csys.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
        ez = axis / max(float(np.linalg.norm(axis)), 1e-30)
        if points is None:
            e1, e2 = basis_from_normal(ez)
            return np.column_stack((e2, np.cross(ez, e2), ez))
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        rel = pts - origin[None, :]
        radial = rel - (rel @ ez)[:, None] * ez[None, :]
        rn = np.linalg.norm(radial, axis=1)
        _, fallback = basis_from_normal(ez)
        er = np.where(rn[:, None] > 1e-12, radial / np.maximum(rn[:, None], 1e-30), fallback[None, :])
        et = np.cross(ez[None, :], er)
        et = et / np.maximum(np.linalg.norm(et, axis=1, keepdims=True), 1e-30)
        ez_arr = np.broadcast_to(ez[None, :], (len(pts), 3))
        return np.stack((er, et, ez_arr), axis=2)

    e1 = np.asarray(csys.get("axis_x", (1.0, 0.0, 0.0)), dtype=float).reshape(3)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-30)
    e2_raw = np.asarray(csys.get("axis_y", (0.0, 1.0, 0.0)), dtype=float).reshape(3)
    e2 = e2_raw - float(np.dot(e2_raw, e1)) * e1
    if float(np.linalg.norm(e2)) <= 1e-12:
        _, e2 = basis_from_normal(e1)
    else:
        e2 = e2 / float(np.linalg.norm(e2))
    e3 = np.cross(e1, e2)
    return np.column_stack((e1, e2, e3))


def study_csys(entry: dict[str, Any]) -> dict[str, Any]:
    """Unit axes of a study coordinate system given by its origin and the points P1 and P2.

    P1 lies on the X axis and P2 in the XY plane. A cylindrical system turns
    about the Z axis of these points, or about an explicit ``axis``.
    """
    name = str(entry.get("name") or "Coordinate system")
    origin = np.asarray(entry.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    first = np.asarray(entry.get("p1", origin + (1.0, 0.0, 0.0)), dtype=float).reshape(3) - origin
    second = np.asarray(entry.get("p2", origin + (0.0, 1.0, 0.0)), dtype=float).reshape(3) - origin
    normal = np.cross(first, second)
    cylindrical = str(entry.get("kind") or "Cartesian").lower().startswith("cyl")
    if cylindrical and entry.get("axis") is not None:
        normal = np.asarray(entry["axis"], dtype=float).reshape(3)
        if not 0.0 < float(np.linalg.norm(normal)) < np.inf:
            raise SolverBackendError(f"Coordinate system {name!r}: the axis must not be zero.")
    elif not float(np.linalg.norm(normal)) > 1e-9 * float(np.linalg.norm(first) * np.linalg.norm(second)):
        raise SolverBackendError(
            f"Coordinate system {name!r}: the origin, P1 and P2 must not lie on one line."
        )
    if cylindrical:
        return {"type": "Cylindrical", "origin": origin, "axis": normal / np.linalg.norm(normal)}
    return {"type": "Rectangular", "origin": origin, "axis_x": first, "axis_y": second}


def material_basis(orientation: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Material directions at *points* of a material's ``orientation`` (columns = 1, 2, 3).

    ``(3, 3)`` for a rectangular orientation, ``(N, 3, 3)`` for a cylindrical one.
    """
    first = np.asarray(orientation["axis_a"], dtype=float)
    second = np.asarray(orientation["axis_b"], dtype=float)
    if str(orientation.get("system") or "RECTANGULAR").upper() == "CYLINDRICAL":
        return csys_basis({"type": "Cylindrical", "origin": first, "axis": second - first}, points)
    return csys_basis({"axis_x": first, "axis_y": second})


def rotate_symmetric_tensor_to_csys(
    tensor_voigt: np.ndarray,
    csys: dict[str, Any],
    coords: np.ndarray | None = None,
) -> np.ndarray:
    """Transform ``(N, 6)`` symmetric tensors ``[xx, yy, zz, xy, yz, zx]`` into ``csys``.

    Works for both Rectangular and Cylindrical coordinate systems (radial,
    hoop, axial components).
    """
    return rotate_symmetric_tensor(tensor_voigt, csys_basis(csys, coords))


def rotate_symmetric_tensor(tensor_voigt: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``Q^T T Q`` of ``(N, 6)`` tensors with one ``(3, 3)`` or one basis per row ``(N, 3, 3)``."""
    t = np.asarray(tensor_voigt, dtype=float)
    n = t.shape[0]
    mats = np.zeros((n, 3, 3), dtype=float)
    mats[:, 0, 0], mats[:, 1, 1], mats[:, 2, 2] = t[:, 0], t[:, 1], t[:, 2]
    mats[:, 0, 1] = mats[:, 1, 0] = t[:, 3]
    mats[:, 1, 2] = mats[:, 2, 1] = t[:, 4]
    mats[:, 2, 0] = mats[:, 0, 2] = t[:, 5]

    if q.ndim == 2:
        local = np.einsum("ai,nab,bj->nij", q, mats, q)
    else:
        local = np.einsum("nai,nab,nbj->nij", q, mats, q)

    out = np.empty((n, 6), dtype=float)
    out[:, 0] = local[:, 0, 0]
    out[:, 1] = local[:, 1, 1]
    out[:, 2] = local[:, 2, 2]
    out[:, 3] = local[:, 0, 1]
    out[:, 4] = local[:, 1, 2]
    out[:, 5] = local[:, 2, 0]
    return out
