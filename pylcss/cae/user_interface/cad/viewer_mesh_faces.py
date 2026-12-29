# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Pick the surfaces of a mesh, which has no CAD faces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pylcss.cae.studies.mesh_surfaces import (
    EARLIER_NUMBER_BASE,
    FACE_DIRECTIONS,
    SURFACE_NUMBER_BASE,
    direction_patches,
    smooth_regions,
    surface_order,
    triangle_surface,
)

from .vtk_mesh import build_surface_polydata, surface_triangles

__all__ = ["MeshFace", "MeshFacesMixin"]

# With more triangles the window would block for seconds, so such a mesh cannot be picked.
MOST_PICKABLE_TRIANGLES = 50000


@dataclass(frozen=True)
class MeshFace:
    """A surface of a mesh by the numbers that a pick on it can be stored with."""

    number: int
    earlier_number: int | None = None  # in studies of earlier versions


class MeshFacesMixin:
    def ensure_mesh_face_picking(self) -> bool:
        """Find the surfaces of the shown mesh when they are needed first."""
        if not self._all_occ_faces and self._pickable_surface_dataset is not None:
            self._find_mesh_faces(self._pickable_surface_dataset)
        return bool(self._all_occ_faces)

    def _find_mesh_faces(self, dataset) -> None:
        points, triangles, cells = surface_triangles(dataset)
        surface = (triangle_surface(points, triangles)
                   if 0 < dataset.GetNumberOfCells() <= MOST_PICKABLE_TRIANGLES else None)
        if surface is None:
            return
        cells = cells[surface.source]

        def add(face: MeshFace, chosen: np.ndarray) -> None:
            nodes, corners = np.unique(surface.faces[chosen], return_inverse=True)
            self._all_occ_faces.append(face)
            self._face_polydata_list.append(build_surface_polydata(points[nodes], corners.reshape(-1, 3)))

        # Patches by direction are only shown for the picks of older studies; a click selects a
        # smooth surface, which can also be a cylinder, a cone or a fillet.
        for direction in FACE_DIRECTIONS:
            for number, patch in direction_patches(surface, direction).items():
                add(MeshFace(number), patch)
        regions = smooth_regions(surface)
        for rank, position in enumerate(surface_order(surface, regions)):
            face = len(self._all_occ_faces)
            add(MeshFace(SURFACE_NUMBER_BASE + rank, EARLIER_NUMBER_BASE + int(position)), regions[position])
            self._face_map.update(dict.fromkeys(cells[regions[position]].tolist(), face))
