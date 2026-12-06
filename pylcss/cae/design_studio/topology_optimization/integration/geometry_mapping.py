# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Geometry and bounds mapping for topology nodes."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def _flatten(values: Any) -> list[Any]:
    if values is None:
        return []
    if isinstance(values, (list, tuple)):
        out: list[Any] = []
        for item in values:
            out.extend(_flatten(item))
        return out
    return [values]


def _surface_mesh_arrays(
    mesh: Any,
    *,
    allow_tessellation: bool = True,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return row-major vertices/triangles from imported or CAD geometry."""
    if mesh is None:
        return None
    if isinstance(mesh, dict):
        for key in ("mesh", "recovered_shape", "shape", "cad"):
            nested = mesh.get(key)
            if nested is not None and nested is not mesh:
                arrays = _surface_mesh_arrays(
                    nested, allow_tessellation=allow_tessellation
                )
                if arrays is not None:
                    return arrays
        vertices = mesh.get("vertices")
        faces = mesh.get("faces")
        if vertices is not None and faces is not None:
            verts = np.asarray(vertices, dtype=float)
            tris = np.asarray(faces, dtype=int)
            if (
                verts.ndim == 2
                and verts.shape[1] >= 3
                and tris.ndim == 2
                and tris.shape[1] >= 3
            ):
                return verts[:, :3], tris[:, :3]

    if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
        raw_vertices = mesh.vertices
        raw_faces = mesh.faces
        if not callable(raw_vertices) and not callable(raw_faces):
            verts = np.asarray(raw_vertices, dtype=float)
            tris = np.asarray(raw_faces, dtype=int)
            if (
                verts.ndim == 2
                and verts.shape[1] >= 3
                and tris.ndim == 2
                and tris.shape[1] >= 3
            ):
                return verts[:, :3], tris[:, :3]

    if not allow_tessellation:
        return None

    shape = mesh
    if hasattr(shape, "toCompound"):
        try:
            shape = shape.toCompound()
        except Exception:
            pass
    elif hasattr(shape, "val"):
        try:
            shape = shape.val()
        except Exception:
            pass
    if hasattr(shape, "tessellate"):
        try:
            vertices, faces = shape.tessellate(0.5)
            verts = np.asarray(
                [
                    (float(v.x), float(v.y), float(v.z))
                    if hasattr(v, "x")
                    else tuple(v)[:3]
                    for v in vertices
                ],
                dtype=float,
            )
            tris = np.asarray(faces, dtype=int)
            if (
                verts.ndim == 2
                and verts.shape[1] >= 3
                and tris.ndim == 2
                and tris.shape[1] >= 3
            ):
                return verts[:, :3], tris[:, :3]
        except Exception:
            return None
    return None


def _mesh_bounds(
    mesh: Any,
    *,
    allow_tessellation: bool = True,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Bounds for meshes or CAD, optionally avoiding geometry tessellation."""
    if mesh is None:
        return None
    if isinstance(mesh, dict):
        for key in ("mesh", "recovered_shape", "shape", "cad"):
            nested = mesh.get(key)
            if nested is not None and nested is not mesh:
                bounds = _mesh_bounds(nested, allow_tessellation=allow_tessellation)
                if bounds is not None:
                    return bounds
    if hasattr(mesh, "p"):
        pts = np.asarray(mesh.p, dtype=float)
        if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] > 0:
            return pts[:3].min(axis=1), pts[:3].max(axis=1)

    arrays = _surface_mesh_arrays(mesh, allow_tessellation=False)
    if arrays is not None:
        points = arrays[0]
        if len(points):
            return points.min(axis=0), points.max(axis=0)

    shape = mesh
    if hasattr(shape, "toCompound"):
        try:
            shape = shape.toCompound()
        except Exception:
            pass
    elif hasattr(shape, "val"):
        try:
            shape = shape.val()
        except Exception:
            pass
    if hasattr(shape, "wrapped"):
        cached_bounds = getattr(shape, "_pylcss_optimal_bounds", None)
        if cached_bounds is not None:
            return cached_bounds[0].copy(), cached_bounds[1].copy()
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        box = Bnd_Box()
        try:
            BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
            if not box.IsVoid():
                coordinates = np.asarray(box.Get(), dtype=float)
                if np.all(np.isfinite(coordinates)):
                    lo, hi = coordinates[:3], coordinates[3:]
                    try:
                        shape._pylcss_optimal_bounds = (lo.copy(), hi.copy())
                    except Exception:
                        pass
                    return lo, hi
        except (RuntimeError, TypeError, ValueError):
            pass
    if allow_tessellation:
        arrays = _surface_mesh_arrays(shape)
        if arrays is not None and len(arrays[0]):
            return arrays[0].min(axis=0), arrays[0].max(axis=0)
    try:
        bb = shape.BoundingBox()
        return (
            np.asarray([bb.xmin, bb.ymin, bb.zmin], dtype=float),
            np.asarray([bb.xmax, bb.ymax, bb.zmax], dtype=float),
        )
    except Exception:
        return None


def _bbox_tuple(bb: Any) -> Optional[tuple[float, float, float, float, float, float]]:
    if bb is None:
        return None
    if isinstance(bb, (list, tuple)) and len(bb) == 6:
        try:
            return (
                float(bb[0]),
                float(bb[1]),
                float(bb[2]),
                float(bb[3]),
                float(bb[4]),
                float(bb[5]),
            )
        except Exception:
            return None
    if isinstance(bb, dict):
        try:
            return (
                float(bb["xmin"]),
                float(bb["xmax"]),
                float(bb["ymin"]),
                float(bb["ymax"]),
                float(bb["zmin"]),
                float(bb["zmax"]),
            )
        except Exception:
            return None
    try:
        return (
            float(bb.xmin),
            float(bb.xmax),
            float(bb.ymin),
            float(bb.ymax),
            float(bb.zmin),
            float(bb.zmax),
        )
    except Exception:
        return None


def _entry_bboxes(
    entry: dict[str, Any],
) -> list[tuple[float, float, float, float, float, float]]:
    bboxes: list[tuple[float, float, float, float, float, float]] = []
    for face in entry.get("geometries") or []:
        try:
            bb = _bbox_tuple(face.BoundingBox())
        except Exception:
            bb = None
        if bb is not None:
            bboxes.append(bb)

    for b in entry.get("bboxes") or []:
        bb = _bbox_tuple(b)
        if bb is not None:
            bboxes.append(bb)
    bb = _bbox_tuple(entry.get("bbox"))
    if bb is not None:
        bboxes.append(bb)

    viz = entry.get("viz") if isinstance(entry.get("viz"), dict) else {}
    for face in viz.get("faces") or []:
        bb = _bbox_tuple(face.get("bbox") if isinstance(face, dict) else None)
        if bb is not None:
            bboxes.append(bb)
    bb = _bbox_tuple(viz.get("bbox"))
    if bb is not None:
        bboxes.append(bb)
    return bboxes


def _fraction(value: float, lo: float, hi: float, *, invert: bool = False) -> float:
    span = max(float(hi) - float(lo), 1e-12)
    frac = (float(value) - float(lo)) / span
    if invert:
        frac = 1.0 - frac
    return float(np.clip(frac, 0.0, 1.0))


def _fraction_box(
    bbox: tuple[float, float, float, float, float, float],
    bounds: tuple[np.ndarray, np.ndarray],
) -> tuple[float, float, float, float, float, float]:
    mins, maxs = bounds
    vals = [
        _fraction(bbox[0], mins[0], maxs[0]),
        _fraction(bbox[1], mins[0], maxs[0]),
        _fraction(bbox[2], mins[1], maxs[1]),
        _fraction(bbox[3], mins[1], maxs[1]),
        _fraction(bbox[4], mins[2], maxs[2]),
        _fraction(bbox[5], mins[2], maxs[2]),
    ]
    return tuple(vals)  # type: ignore[return-value]
