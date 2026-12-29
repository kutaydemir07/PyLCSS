# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Triangles, outlines and well-spaced points of the faces a condition acts on.

This uses NumPy only, so it can run in another thread and be tested without OpenGL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import edge_points, private_cad_mesh_copy
from pylcss.cae.studies.mesh_selection import mesh_points, mesh_tetrahedra, mesh_triangles
from pylcss.cae.studies.mesh_surfaces import outer_triangles

__all__ = ["BodySurface", "Patch", "patch_of", "sample_patch", "with_line_normals"]

_EMPTY_POINTS = np.empty((0, 3))
_EMPTY_CELLS = np.empty((0, 3), dtype=np.int64)
_EMPTY_LINES = np.empty((0, 2), dtype=np.int64)


@dataclass
class Patch:
    """What is drawn of one selected face, edge, vertex or set of mesh facets."""

    vertices: np.ndarray = field(default_factory=lambda: _EMPTY_POINTS)
    triangles: np.ndarray = field(default_factory=lambda: _EMPTY_CELLS)
    lines: np.ndarray = field(default_factory=lambda: _EMPTY_LINES)
    line_normals: np.ndarray | None = None  # of an edge of a 2D model, away from the material
    samples: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def is_surface(self) -> bool:
        return len(self.triangles) > 0

    def _triangle_areas(self) -> np.ndarray:
        corners = self.vertices[self.triangles]
        return 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )

    @property
    def area(self) -> float:
        return float(self._triangle_areas().sum()) if self.is_surface else 0.0

    @property
    def center(self) -> np.ndarray | None:
        """Center of the area, or of the points of an edge or vertex."""
        if self.is_surface and self.area > 0.0:
            return np.average(self.vertices[self.triangles].mean(axis=1), axis=0,
                              weights=self._triangle_areas())
        return self.vertices.mean(axis=0) if len(self.vertices) else None

    @property
    def extent(self) -> float:
        """Size of the patch: the root of its area, or the diagonal of an edge."""
        if self.is_surface:
            return float(np.sqrt(self.area))
        return float(np.linalg.norm(np.ptp(self.vertices, axis=0))) if len(self.vertices) else 0.0


def with_line_normals(patch: Patch, sheet: Patch) -> Patch:
    """An edge of a flat *sheet* in the XY plane with normals that point away from the sheet."""
    ends = patch.vertices[patch.lines]
    along = ends[:, 1] - ends[:, 0]
    normals = np.column_stack((along[:, 1], -along[:, 0], np.zeros(len(along))))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    step = 0.01 * sheet.extent * normals
    inside, outside = (_covered(sheet, ends.mean(axis=1) + side * step) for side in (-1.0, 1.0))
    normals[outside & ~inside] *= -1.0
    return Patch(patch.vertices, lines=patch.lines, line_normals=normals)


def _covered(sheet: Patch, points: np.ndarray) -> np.ndarray:
    """Which *points* lie on a triangle of a flat sheet in the XY plane."""
    a, b, c = (sheet.vertices[sheet.triangles[:, corner], :2] for corner in range(3))

    def side(start, end):
        edge, reach = end - start, points[:, None, :2] - start
        return edge[:, 0] * reach[..., 1] - edge[:, 1] * reach[..., 0]

    sides = np.stack((side(a, b), side(b, c), side(c, a)))
    return ((sides >= 0.0).all(axis=0) | (sides <= 0.0).all(axis=0)).any(axis=1)


def _boundary_lines(triangles: np.ndarray) -> np.ndarray:
    """Edges that belong to exactly one triangle."""
    if not len(triangles):
        return _EMPTY_LINES
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return unique[counts == 1]


def _clean_triangles(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    triangles = np.asarray(triangles, dtype=np.int64)
    if triangles.ndim != 2 or triangles.shape[1] < 3 or not len(vertices):
        return _EMPTY_CELLS
    triangles = triangles[:, :3]
    return triangles[np.all((triangles >= 0) & (triangles < len(vertices)), axis=1)]


def _weld(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Let triangles share the corners that lie on one point, as STL files do not."""
    size = float(np.ptp(vertices, axis=0).max()) if len(vertices) else 0.0
    if size <= 0.0:
        return triangles
    cells = np.round((vertices - vertices.min(axis=0)) / (1e-6 * size)).astype(np.int64)
    _, first, owner = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    return first[np.ravel(owner)][triangles]


class BodySurface:
    """The outside facets of a mesh part, turned so that they face outwards.

    Facets picked on a volume mesh are stored without a winding. The nearest
    outside facet of the body tells which side of them is the material.
    """

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        corners = np.asarray(vertices, dtype=float)[triangles]
        self._centers = corners.mean(axis=1)
        self._normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self._tree = None

    @classmethod
    def of(cls, mesh: Any) -> "BodySurface | None":
        """The surface of a volume mesh or of a closed triangle mesh; None for a shell."""
        points = mesh_points(mesh)
        if points is None:
            return None
        points = points.T
        tetrahedra = mesh_tetrahedra(mesh)
        if tetrahedra is not None:
            facets, opposite = outer_triangles(tetrahedra)
            corners = points[facets]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            inwards = np.einsum("ij,ij->i", normals, points[opposite] - corners[:, 0]) > 0.0
            facets[inwards] = facets[inwards][:, ::-1]
            return cls(points, facets)
        triangles = mesh_triangles(mesh)
        if triangles is None or not len(triangles):
            return None
        triangles = _clean_triangles(points, _weld(points, np.asarray(triangles)))
        if len(_boundary_lines(triangles)):
            return None
        corners = points[triangles]
        volume = float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())
        return cls(points, triangles if volume >= 0.0 else triangles[:, ::-1])

    def outward(self, points: np.ndarray) -> np.ndarray:
        """Outward directions of the body next to *points*."""
        from scipy.spatial import cKDTree

        if self._tree is None:
            self._tree = cKDTree(self._centers)
        return self._normals[self._tree.query(points)[1]]


def _mesh_patch(selection: dict[str, Any], body: BodySurface | None) -> Patch:
    vertices = np.asarray(selection.get("surface_vertices") or [], dtype=float).reshape(-1, 3)
    triangles = _clean_triangles(vertices, selection.get("surface_triangles") or [])
    if len(triangles):
        triangles = _clean_triangles(vertices, _weld(vertices, triangles))
        if body is not None:
            corners = vertices[triangles]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            inwards = np.einsum("ij,ij->i", normals, body.outward(corners.mean(axis=1))) < 0.0
            triangles = triangles.copy()
            triangles[inwards] = triangles[inwards][:, ::-1]
        return Patch(vertices, triangles, _boundary_lines(triangles))
    # The open end of a shell has no facets: show its free edges.
    vertices = np.asarray(selection.get("edge_vertices") or [], dtype=float).reshape(-1, 3)
    lines = np.asarray(selection.get("edge_lines") or [], dtype=np.int64)
    if len(vertices) and lines.ndim == 2 and len(lines):
        lines = lines[:, :2]
        return Patch(vertices, lines=lines[np.all((lines >= 0) & (lines < len(vertices)), axis=1)])
    points = np.asarray(selection.get("selected_vertices") or [], dtype=float).reshape(-1, 3)
    return Patch(points) if len(points) else Patch()


def patch_of(entity: Any, body: BodySurface | None = None) -> Patch:
    """Tessellate a CAD entity, or take the facets of a mesh selection.

    CAD faces keep the orientation they have in their solid, so the triangles
    turn counterclockwise seen from outside the material; *body* orients the
    facets of a mesh part.
    """
    if isinstance(entity, dict):
        return _mesh_patch(entity, body)
    try:
        kind = str(entity.ShapeType())
    except Exception:
        kind = "Face"
    if kind == "Vertex":
        center = entity.Center()
        return Patch(np.asarray([(center.x, center.y, center.z)], dtype=float))
    if kind == "Edge":
        points = edge_points(entity)
        index = np.arange(len(points) - 1)
        return Patch(points, lines=np.column_stack([index, index + 1]))

    vertices, triangles = private_cad_mesh_copy(entity).tessellate(tolerance=0.15, angularTolerance=0.3)
    points = np.asarray([(v.x, v.y, v.z) for v in vertices], dtype=float).reshape(-1, 3)
    cells = _clean_triangles(points, triangles)
    return Patch(points, cells, _boundary_lines(cells))


def _surface_candidates(patch: Patch, count: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """Points spread evenly over the area of the patch, with their normals."""
    corners = patch.vertices[patch.triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    keep = areas > 1e-12 * max(float(areas.max()), 1e-300)
    corners, normals, areas = corners[keep], normals[keep], areas[keep]
    if not len(areas):
        return _EMPTY_POINTS, _EMPTY_POINTS
    normals = normals / areas[:, None]
    # Stratified positions along the summed area, folded into each triangle by
    # the golden ratio: even, dense where triangles are large, and repeatable.
    steps = (np.arange(count) + 0.5) / count
    cell = np.minimum(np.searchsorted(np.cumsum(areas) / areas.sum(), steps), len(areas) - 1)
    u = np.modf(0.5 + 0.7548776662466927 * np.arange(count))[0]
    v = np.modf(0.5 + 0.5698402909980532 * np.arange(count))[0]
    fold = u + v > 1.0
    u, v = np.where(fold, 1.0 - u, u), np.where(fold, 1.0 - v, v)
    chosen = corners[cell]
    points = (chosen[:, 0] + u[:, None] * (chosen[:, 1] - chosen[:, 0])
              + v[:, None] * (chosen[:, 2] - chosen[:, 0]))
    return points, normals[cell]


def sample_patch(patch: Patch, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return *count* evenly spread points of the patch and their outward normals.

    Points of vertices, and of edges without ``line_normals``, have no normal; it is returned as zero.
    """
    count = max(1, int(count))
    cached = patch.samples.get(count)
    if cached is not None:
        return cached
    if patch.is_surface:
        candidates, normals = _surface_candidates(patch)
    elif len(patch.lines):
        middles = patch.vertices[patch.lines].mean(axis=1)
        candidates, normals = middles, np.zeros_like(middles) if patch.line_normals is None else patch.line_normals
    else:
        candidates, normals = patch.vertices, np.zeros_like(patch.vertices)
    if len(candidates) > count:
        # Farthest points first, then a few rounds of k-means: the points move
        # off the rim and share the face evenly.
        chosen = [int(np.argmin(np.linalg.norm(candidates - candidates.mean(axis=0), axis=1)))]
        distance = np.linalg.norm(candidates - candidates[chosen[0]], axis=1)
        while len(chosen) < count:
            chosen.append(int(np.argmax(distance)))
            distance = np.minimum(distance, np.linalg.norm(candidates - candidates[chosen[-1]], axis=1))
        centers = candidates[chosen]
        for _ in range(6):
            owner = np.argmin(np.linalg.norm(candidates[:, None] - centers[None], axis=2), axis=1)
            centers = np.asarray([
                candidates[owner == k].mean(axis=0) if np.any(owner == k) else centers[k]
                for k in range(count)
            ])
        nearest = np.argmin(np.linalg.norm(candidates[:, None] - centers[None], axis=2), axis=0)
        nearest = nearest[np.sort(np.unique(nearest, return_index=True)[1])]
        candidates, normals = candidates[nearest], normals[nearest]
    result = (candidates, normals)
    patch.samples[count] = result
    return result
