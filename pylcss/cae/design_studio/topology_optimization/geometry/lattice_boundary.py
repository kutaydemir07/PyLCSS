# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Closed triangle surface of the part that a lattice fills."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh


def _drop_collapsed_faces(mesh: trimesh.Trimesh) -> None:
    faces = np.asarray(mesh.faces)
    mesh.update_faces((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2]))
    mesh.remove_unreferenced_vertices()


def _cad_shape(geometry: Any) -> Any:
    """The CAD body of a workplane, of a shape or of a stored result, or None."""
    import cadquery as cq

    if isinstance(geometry, dict):
        candidates = [geometry.get(key) for key in ("cad_shape", "shape", "cad", "source_shape", "mesh")]
    else:
        candidates = [geometry]
    for candidate in candidates:
        shape = candidate.val() if isinstance(candidate, cq.Workplane) else candidate
        if isinstance(shape, cq.Shape):
            return shape
    return None


def geometry_triangle_mesh(geometry: Any, tolerance: float) -> trimesh.Trimesh:
    """Return the closed surface of the part, turned outward."""
    from ..integration.geometry_mapping import _surface_mesh_arrays
    arrays = _surface_mesh_arrays(geometry, allow_tessellation=False)
    if isinstance(geometry, trimesh.Trimesh):
        mesh = geometry.copy()
    elif arrays is not None:
        mesh = trimesh.Trimesh(*arrays, process=True)
    else:
        shape = _cad_shape(geometry)
        if shape is None or not shape.isValid() or not shape.Solids():
            raise ValueError("Lattice generation needs a valid CAD solid or a closed STL surface.")
        from .cad_tessellation import tessellate_cad_absolute
        points, triangles = tessellate_cad_absolute(shape, float(tolerance), 0.15)
        mesh = trimesh.Trimesh(points, triangles, process=True)
    # OCC poles/seams, and recovered vertices snapped onto a boundary plane,
    # leave triangles whose corners merge into one vertex. Remove exactly those
    # collapsed faces, without reorienting cavity shells. A thin triangle with
    # three distinct corners still closes the surface and must stay.
    mesh.merge_vertices()
    _drop_collapsed_faces(mesh)
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if not mesh.is_winding_consistent:
        trimesh.repair.fix_winding(mesh)
    _drop_collapsed_faces(mesh)
    if not len(mesh.faces) or not mesh.is_winding_consistent or not mesh.is_watertight:
        raise ValueError("The CAD or STL body for the lattice must have a closed surface.")
    # Preserve inward cavity shells. Fixing every component independently would
    # turn those holes into solid material. A wholly reversed boundary is safe
    # to reverse as a whole.
    if mesh.volume < 0:
        mesh.invert()
    return mesh


__all__ = ["geometry_triangle_mesh"]
