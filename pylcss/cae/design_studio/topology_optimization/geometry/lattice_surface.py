# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Closed triangle surface of a sampled lattice."""

from __future__ import annotations

import numpy as np
import trimesh
from numba import njit, prange

#: Smallest distance of a surface vertex to a grid node, as a share of the spacing.
NODE_CLEARANCE = 0.02


@njit(parallel=True, cache=True)
def _off_the_nodes(level, clearance):
    """Copy of ``level`` without values closer to zero than ``clearance``."""
    result = np.empty_like(level)
    for i in prange(level.shape[0]):
        for j in range(level.shape[1]):
            for k in range(level.shape[2]):
                value = level[i, j, k]
                if abs(value) < clearance:
                    value = clearance if value > 0.0 else -clearance
                result[i, j, k] = value
    return result


def contour_lattice(level: np.ndarray, spacing, origin) -> trimesh.Trimesh:
    """Return the surface ``level = 0``, with the normals out of the positive side.

    Samples almost on the surface are moved off it first. Then no two vertices fall together, and
    every triangle stays in its own grid cell, so the surface cannot intersect itself.
    """
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

    spacing = np.asarray(spacing, dtype=float)
    clearance = np.float32(NODE_CLEARANCE * float(np.min(spacing)))
    field = _off_the_nodes(np.ascontiguousarray(level, dtype=np.float32), clearance)
    # VTK runs through X first and NumPy through the last axis, so the axes are swapped here and back below.
    image = vtkImageData()
    image.SetDimensions(*field.shape[::-1])
    image.GetPointData().SetScalars(numpy_to_vtk(field.ravel(), deep=False))
    contour = vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, 0.0)
    for switch_off in (contour.ComputeNormalsOff, contour.ComputeGradientsOff, contour.ComputeScalarsOff,
                       contour.InterpolateAttributesOff):
        switch_off()
    contour.Update()
    surface = contour.GetOutput()
    if not surface.GetNumberOfPolys():
        return trimesh.Trimesh(process=False)
    vertices = vtk_to_numpy(surface.GetPoints().GetData())[:, ::-1].astype(np.float64)
    faces = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)[:, ::-1].astype(np.int64)
    return trimesh.Trimesh(vertices * spacing + np.asarray(origin, dtype=np.float64), faces, process=False)


def enclosed_volume(mesh: trimesh.Trimesh) -> float:
    """Volume inside a closed surface."""
    if not len(mesh.faces):
        return 0.0
    a, b, c = (np.asarray(mesh.vertices)[mesh.faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def is_closed(faces: np.ndarray) -> bool:
    """Whether each edge belongs to two triangles that run along it in opposite directions."""
    faces = np.asarray(faces, dtype=np.int64)
    if not len(faces):
        return False
    count = int(faces.max()) + 1
    start, end = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    forward, backward = np.sort(start * count + end), np.sort(end * count + start)
    return bool(np.array_equal(forward, backward) and np.all(np.diff(forward) > 0))


def signed_shell_volumes(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    """Volume enclosed by each connected surface, negative for a cavity, and the shell of each face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces, dtype=np.int64)
    if not len(faces):
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    rows = np.concatenate([faces[:, 0], faces[:, 1]])
    columns = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)), shape=(len(vertices),) * 2)
    _, of_vertex = connected_components(graph, directed=False)
    _, shell = np.unique(of_vertex[faces[:, 0]], return_inverse=True)
    a, b, c = (np.asarray(vertices, dtype=float)[faces[:, i]] for i in range(3))
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    return np.bincount(shell, weights=volumes), shell


__all__ = ["contour_lattice", "enclosed_volume", "is_closed", "signed_shell_volumes"]
