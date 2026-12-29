# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Triangles of a lattice for the 3D view. The export always uses the full surface."""
from __future__ import annotations

from .surface_mesh import decimate_surface

#: A graphics card turns this many triangles smoothly.
MOST_DISPLAY_FACES = 2_000_000


def lattice_cell_result(payload) -> bool:
    """Whether the surface of a result is lattice cells."""
    return bool(payload.get("generated_lattice") or payload.get("study_kind") == "lattice_infill")


def display_mesh(surface) -> dict | None:
    """Return a coarser mesh of the closed surface for the view, or None if it can show all triangles."""
    if len(surface["faces"]) <= MOST_DISPLAY_FACES:
        return None
    vertices, faces = decimate_surface(surface["vertices"], surface["faces"], MOST_DISPLAY_FACES)
    return {"vertices": vertices, "faces": faces}


def displayed_surface(payload) -> dict:
    """Return the triangles that the view draws."""
    mesh = payload.get("lattice_preview_mesh") or payload["recovered_shape"]
    # Files of earlier versions keep the closed surface in an entry of its own.
    return mesh.get("section_mesh", mesh)
