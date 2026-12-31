# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Collapse very short mesh edges left by the intersections of CAD faces."""

from __future__ import annotations

from itertools import combinations

import numpy as np

# Mean ratio of a nearly flat tetrahedron. Do not remove a regular edge of a sliver.
FLAT = 0.01
_SHORT = 0.08
_EDGES = np.array(list(combinations(range(4), 2)))


def _quality(x: np.ndarray) -> np.ndarray:
    """Signed mean ratio. Gmsh tetrahedra must keep their positive orientation."""
    a, b, c = (x[:, 1:] - x[:, :1]).transpose(1, 0, 2)
    determinant = np.einsum("ij,ij->i", a, np.cross(b, c))
    squared = sum(np.sum((x[:, i] - x[:, j])**2, axis=1) for i, j in _EDGES)
    return 12.0 * np.sign(determinant) * np.cbrt(0.5 * determinant)**2 / np.maximum(squared, 1e-300)


def _link(cells: np.ndarray, *vertices: int) -> set[tuple[int, ...]]:
    """Faces opposite these vertices, including all their edges and corners."""
    result = set()
    for cell in cells:
        opposite = sorted(set(cell) - set(vertices))
        for size in range(1, len(opposite) + 1):
            result.update(combinations(opposite, size))
    return result


def _collapse(cells: np.ndarray, u: int, v: int, points: np.ndarray) -> np.ndarray | None:
    """Replace u by v. The link condition prevents joining distinct sheets or closing a hole."""
    first, second = (cells == u).any(axis=1), (cells == v).any(axis=1)
    shared = first & second
    if not first.any():
        return cells
    if not shared.any() or _link(cells[first], u) & _link(cells[second], v) != _link(cells[shared], u, v):
        return None
    before = cells[first & ~second]
    after = np.where(before == u, v, before)
    if cells.shape[1] == 4:
        new = _quality(points[after])
        if np.any(new < np.minimum(FLAT, _quality(points[before]))) or not len(after):
            return None
    else:
        def normals(triangles):
            x = points[triangles]
            return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])

        if np.any(np.sum(normals(before) * normals(after), axis=1) <= 0):
            return None
    return np.where(cells[~shared] == u, v, cells[~shared])


def clean_tetrahedra(points: np.ndarray, faces: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a consistent surface and volume. Never delete an isolated bad tetrahedron."""
    bad = cells[_quality(points[cells]) < FLAT]
    if not len(bad):
        return faces, cells
    # Bound the cost on a mesh which needs to be regenerated at a smaller size.
    for _ in range(128):
        candidates = bad[:, _EDGES]
        lengths = np.linalg.norm(points[candidates[:, :, 0]] - points[candidates[:, :, 1]], axis=2)
        short = np.argwhere(lengths <= _SHORT * lengths.max(axis=1, keepdims=True))
        tried = set()
        for i, j in short[np.argsort(lengths[tuple(short.T)])]:
            edge = tuple(sorted(candidates[i, j]))
            if edge in tried:
                continue
            tried.add(edge)
            for u, v in (edge, edge[::-1]):
                surface = _collapse(faces, u, v, points)
                if surface is None:
                    continue
                volume = _collapse(cells, u, v, points)
                if volume is None:
                    continue
                faces, cells = surface, volume
                bad = np.where(bad == u, v, bad)
                bad = bad[(_quality(points[bad]) < FLAT) & (np.sum(bad == v, axis=1) < 2)]
                break
            else:
                continue
            break
        else:
            break
        if not len(bad):
            break
    return faces, cells


def quadratic_mesh(points: np.ndarray, cells: np.ndarray, original: np.ndarray):
    """Keep the original curved edge nodes. Only new edges start with a straight midpoint."""
    from skfem import MeshTet, MeshTet2

    vertices, indices = np.unique(cells, return_inverse=True)
    linear = MeshTet(points[vertices].T, indices.reshape(cells.shape).T)
    mesh = MeshTet2.from_mesh(linear)
    # meshio and skfem use the same local order of the six midside nodes.
    edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])

    def keys(tetrahedra):
        a, b = tetrahedra[:, edges].astype(np.int64).transpose(2, 0, 1)
        return (np.minimum(a, b) * len(points) + np.maximum(a, b)).ravel()

    keys_old, first = np.unique(keys(original), return_index=True)
    current = keys(cells)
    locations = np.minimum(np.searchsorted(keys_old, current), len(keys_old) - 1)
    known = keys_old[locations] == current
    mids = mesh.dofs.element_dofs[4:].T.ravel()
    mesh.doflocs[:, mids[known]] = points[original[:, 4:].ravel()[first[locations[known]]]].T
    return mesh
