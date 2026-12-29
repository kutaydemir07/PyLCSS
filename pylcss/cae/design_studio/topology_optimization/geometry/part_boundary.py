# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Give a surface mesh the original faces of its CAD part."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from manifold3d import Error, Manifold, Mesh64, OpType

from ..integration.geometry_mapping import mesh_bounds
from .geometry_lattice import geometry_triangle_mesh

# Largest distance between a CAD face and its triangles, as a share of the size of the part
FACE_TOLERANCE = 1e-4


def solid_from_mesh(vertices: np.ndarray, faces: np.ndarray, name: str) -> Manifold:
    """A closed mesh as a solid for Boolean operations."""
    mesh = Mesh64(np.array(vertices, dtype=np.float64, order="C"), np.array(faces, dtype=np.uint64, order="C"))
    # Each CAD face has its own nodes on the edges.
    mesh.merge()
    solid = Manifold(mesh)
    if solid.status() != Error.NoError or solid.is_empty():
        raise ValueError(f"{name} is not a closed surface.")
    return solid


def mesh_from_solid(solid: Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = solid.to_mesh64()
    return np.asarray(mesh.vert_properties)[:, :3].copy(), np.asarray(mesh.tri_verts).astype(np.int64)


class PartBoundary:
    """The CAD part and its non-design layers."""

    def __init__(self, part: Any, layers: Iterable[Any] = ()) -> None:
        low, high = mesh_bounds(part)
        self.tolerance = FACE_TOLERANCE * float(np.max(high - low))
        self.part = self._solid(part, "The part")
        self.layers = [self._solid(layer, "A non-design region") for layer in layers]

    def _solid(self, shape: Any, name: str) -> Manifold:
        # The bodies of an assembly may overlap.
        bodies = shape.Solids() if hasattr(shape, "Solids") else [shape]
        meshes = [geometry_triangle_mesh(body, self.tolerance) for body in bodies]
        return Manifold.batch_boolean(
            [solid_from_mesh(mesh.vertices, mesh.faces, name) for mesh in meshes], OpType.Add)

    def kept(self) -> Manifold:
        """The non-design layers inside the part."""
        return Manifold.batch_boolean(self.layers, OpType.Add) ^ self.part

    def restore(self, solid: Manifold) -> Manifold:
        """Add the layers to *solid*, and cut it with the part."""
        return Manifold.batch_boolean([solid, *self.layers], OpType.Add) ^ self.part

    def is_material(self, solid: Manifold) -> bool:
        """Whether *solid* lies in the part."""
        return (solid ^ self.part).volume() > 0.99 * solid.volume()
