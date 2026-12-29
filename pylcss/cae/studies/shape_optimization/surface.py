# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Nodes and outer surface of a tetrahedral mesh."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pylcss.cae.solver_backends.element_faces import exterior_faces, face_pairs

from ..settings import StudyError

# Two facets belong to one smooth patch when their normals differ by less than this angle.
FEATURE_ANGLE_DEG = 40.0


@dataclass
class Surface:
    """Outward triangles of a solid mesh.

    A quadratic element face gives four triangles, so that they pass through its midside nodes.
    """

    triangles: np.ndarray  # (F, 3) node indices
    normals: np.ndarray  # (F, 3) unit normals
    areas: np.ndarray  # (F,)
    patches: np.ndarray  # (F,) number of the smooth patch
    element_faces: np.ndarray  # (F, 2) one-based CalculiX element and face
    nodes: np.ndarray  # sorted node indices on the surface
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    edge: float  # median length of the triangle edges

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.bbox_max - self.bbox_min))

    def picked(self, mesh: Any, geometries: Sequence[Any]) -> np.ndarray:
        """Mask of the triangles on the CAD faces *geometries*."""
        faces = np.asarray(face_pairs(mesh, geometries), dtype=np.int64).reshape(-1, 2)
        return np.isin(self.element_faces @ [8, 1], faces @ [8, 1])


def mesh_points_nx3(mesh: Any) -> np.ndarray:
    """Return a contiguous ``(N, 3)`` float64 copy of mesh node coordinates."""
    return np.ascontiguousarray(np.asarray(mesh.p, dtype=float).T, dtype=np.float64)


def mesh_corner_cells(mesh: Any) -> np.ndarray:
    """Return ``(E, 4)`` integer corner tetrahedron connectivity."""
    t = np.asarray(mesh.t, dtype=int)
    if t.ndim != 2 or t.shape[0] < 4:
        raise StudyError("Shape and size optimization needs tetrahedral meshes (Tet4 or Tet10).")
    return np.ascontiguousarray(t[:4].T, dtype=int)


def clone_mesh_with_points(base_mesh: Any, points_nx3: np.ndarray) -> Any:
    """Copy *base_mesh* with new ``(N, 3)`` coordinates; the node numbers stay the same."""
    new_p = np.ascontiguousarray(np.asarray(points_nx3, dtype=np.float64).T)
    if new_p.shape != np.asarray(base_mesh.p).shape:
        raise StudyError(
            f"The array of moved nodes {new_p.shape} does not match the original mesh "
            f"{np.asarray(base_mesh.p).shape}."
        )
    clone = copy.copy(base_mesh)
    # skfem MeshTet / MeshTet2 store coordinates in ``doflocs`` and expose ``p`` as a property.
    object.__setattr__(clone, "doflocs" if hasattr(clone, "doflocs") else "p", new_p)
    # The cached CAD distances and Jacobians no longer fit the moved nodes.
    for stale_attr in (
        "_geometry_selection_cache",
        "tet10_jacobians_verified",
        "quality_report",
    ):
        if hasattr(clone, stale_attr):
            object.__setattr__(clone, stale_attr, None)
    object.__setattr__(clone, "cad_face_selection_by_facets", False)
    object.__setattr__(clone, "enable_geometry_selection_cache", False)
    return clone


def outer_surface(mesh: Any) -> Surface:
    """The outer surface of a Tet4 or Tet10 mesh."""
    mesh_corner_cells(mesh)
    points = mesh_points_nx3(mesh)
    triangles, inside, owners = [], [], []
    for group in exterior_faces(mesh):
        corners = [(0, 1, 2)]
        if group.nodes.shape[1] == 6:
            corners = [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]
        for columns in corners:
            triangles.append(group.nodes[:, columns])
            inside.append(group.inside)
            owners.append(np.column_stack((group.elements + 1, group.faces)))
    tris, inner, owner = np.vstack(triangles), np.vstack(inside), np.vstack(owners)
    a, b, c = (points[tris[:, k]] for k in range(3))
    vectors = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", vectors, inner - a) > 0.0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    vectors[flip] *= -1.0
    length = np.linalg.norm(vectors, axis=1)
    normals = vectors / np.maximum(length, 1e-300)[:, None]
    nodes = np.unique(tris)
    return Surface(
        triangles=tris,
        normals=normals,
        areas=0.5 * length,
        patches=_smooth_patches(tris, normals),
        element_faces=owner,
        nodes=nodes,
        bbox_min=points[nodes].min(axis=0),
        bbox_max=points[nodes].max(axis=0),
        edge=float(np.median(np.linalg.norm(b - a, axis=1))),
    )


def _smooth_patches(triangles: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Number the areas of the surface that are bounded by sharp edges."""
    count = len(triangles)
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(count), 3)
    order = np.lexsort(edges.T)
    edges, owner = edges[order], owner[order]
    same = np.flatnonzero(np.all(edges[1:] == edges[:-1], axis=1))
    first, second = owner[same], owner[same + 1]
    smooth = np.einsum("ij,ij->i", normals[first], normals[second]) > np.cos(np.radians(FEATURE_ANGLE_DEG))
    links = coo_matrix((np.ones(smooth.sum()), (first[smooth], second[smooth])), shape=(count, count))
    return connected_components(links, directed=False)[1]
