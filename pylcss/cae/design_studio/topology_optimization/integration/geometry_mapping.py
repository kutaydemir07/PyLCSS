# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Geometry and bounding boxes for topology studies."""

from __future__ import annotations

from typing import Any

import numpy as np


Bounds = tuple[np.ndarray, np.ndarray]


def design_domain_volume(geometry: Any) -> float | None:
    """Volume of the CAD part or closed imported surface; None when it has none."""
    from ..geometry.non_design import design_domain_shape

    try:
        shape = design_domain_shape(geometry)
    except (ValueError, TypeError, AttributeError):
        arrays = _surface_mesh_arrays(geometry, allow_tessellation=False)
        if arrays is None:
            return None
        import trimesh

        surface = trimesh.Trimesh(vertices=arrays[0], faces=arrays[1], process=True)
        volume = abs(float(surface.volume)) if surface.is_watertight else 0.0
    else:
        solids = shape.Solids()
        # Bodies of an assembly may overlap; the grid counts shared space once.
        volume = abs(float((solids[0].fuse(*solids[1:]) if len(solids) > 1 else shape).Volume()))
    return volume if np.isfinite(volume) and volume > 0.0 else None


def _surface_mesh_arrays(
    mesh: Any,
    *,
    allow_tessellation: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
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

    shape = _cad_shape(mesh)
    if not hasattr(shape, "tessellate"):
        return None
    vertices, faces = shape.tessellate(0.5)
    if not vertices or not faces:
        return None
    return (
        np.asarray([vertex.toTuple() for vertex in vertices], dtype=float),
        np.asarray(faces, dtype=int),
    )


def _cad_shape(value: Any) -> Any:
    """The shape held by a CAD assembly or workplane; other values unchanged."""
    if hasattr(value, "toCompound"):
        return value.toCompound()
    if hasattr(value, "val"):
        return value.val()
    return value


def mesh_bounds(mesh: Any) -> Bounds | None:
    """Bounds of an imported surface from its points, or of CAD from its exact surfaces."""
    if mesh is None:
        return None
    if isinstance(mesh, dict):
        for key in ("mesh", "recovered_shape", "shape", "cad"):
            nested = mesh.get(key)
            if nested is not None and nested is not mesh:
                bounds = mesh_bounds(nested)
                if bounds is not None:
                    return bounds
    arrays = _surface_mesh_arrays(mesh, allow_tessellation=False)
    if arrays is not None:
        points = arrays[0]
        if len(points):
            return points.min(axis=0), points.max(axis=0)

    shape = _cad_shape(mesh)
    if not hasattr(shape, "wrapped"):
        return None
    cached_bounds = getattr(shape, "_pylcss_optimal_bounds", None)
    if cached_bounds is not None:
        return cached_bounds[0].copy(), cached_bounds[1].copy()
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    if box.IsVoid():
        return None
    coordinates = np.asarray(box.Get(), dtype=float)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("The CAD body has no finite bounding box.")
    lo, hi = coordinates[:3], coordinates[3:]
    shape._pylcss_optimal_bounds = (lo.copy(), hi.copy())
    return lo, hi


def bounds_payload(bounds: Bounds) -> dict[str, list[float]]:
    """Bounds in the form of a saved result."""
    return {"min": [float(value) for value in bounds[0]], "max": [float(value) for value in bounds[1]]}
