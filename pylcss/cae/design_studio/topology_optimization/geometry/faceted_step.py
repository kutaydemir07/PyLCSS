# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write a lattice as a STEP solid of flat triangles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .surface_mesh import decimate_surface
from .triangle_distance import TriangleDistance
from .triangle_step import write_triangle_step

#: A CAD program makes one face per triangle and becomes slow with more of them.
MOST_TRIANGLES = 100_000
#: How far a reduced surface may move at any point, as a share of the thinnest wall or strut; the user is told
DEVIATION_SHARE = 0.20
#: A surface cannot lose more than about 95 % of its triangles within that distance.
_MOST_REDUCTION = 20
_SAMPLES = 200_000


def can_write_faceted_step(result: dict) -> bool:
    recovered = result.get("recovered_shape") or {}
    faces = recovered.get("faces")
    return (faces is not None and 0 < len(faces) <= _MOST_REDUCTION * MOST_TRIANGLES
            and recovered.get("is_watertight") is not False)


def _reduced(vertices: np.ndarray, faces: np.ndarray) -> tuple[trimesh.Trimesh, float]:
    """Return a surface with fewer triangles, and the largest distance between the two surfaces."""
    mesh = trimesh.Trimesh(*decimate_surface(vertices, faces, MOST_TRIANGLES), process=False)
    if not mesh.is_volume or len(mesh.faces) > MOST_TRIANGLES:
        raise ValueError(f"The {len(faces):,} triangles of this lattice are too many for a STEP file. "
                         "Export it as STL or 3MF, or use a coarser resolution.")
    sample = vertices
    if len(vertices) > _SAMPLES:
        sample = vertices[np.random.default_rng(0).choice(len(vertices), _SAMPLES, replace=False)]
    there = TriangleDistance(vertices, faces).at_points(mesh.vertices)
    back = TriangleDistance(mesh.vertices, mesh.faces).at_points(sample)
    return mesh, max(float(np.abs(there).max()), float(np.abs(back).max()))


def _thinnest_member(recovered: dict) -> float:
    sizing = recovered.get("lattice_sizing") or {}
    built = (sizing.get("built_member") or {}).get("value")
    return float(built or sizing.get("member_thickness_model_units") or 0.0)


def write_faceted_step(result: dict, path: str | Path) -> dict[str, Any]:
    """Write the surface of a lattice result, reduced to a size that CAD programs can open."""
    recovered = result["recovered_shape"]
    vertices, faces = np.asarray(recovered["vertices"], dtype=float), np.asarray(recovered["faces"], dtype=np.int64)
    source_faces, deviation = len(faces), 0.0
    if source_faces > MOST_TRIANGLES:
        mesh, deviation = _reduced(vertices, faces)
        limit = DEVIATION_SHARE * _thinnest_member(recovered)
        if 0.0 < limit < deviation:
            raise ValueError(
                f"A STEP file can hold {MOST_TRIANGLES:,} triangles, and this lattice has {source_faces:,}. Fewer "
                f"triangles would move its surface by {deviation:.2g} mm. Export it as STL or 3MF, or use a smaller part.")
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)
    write_triangle_step(path, vertices, faces, "Lattice")
    return {"format": "step", "path": str(path), "faces": len(faces), "source_faces": source_faces,
            "deviation_mm": deviation}


__all__ = ["MOST_TRIANGLES", "can_write_faceted_step", "write_faceted_step"]
