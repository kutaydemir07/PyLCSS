# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Surfaces of a triangle mesh and the numbers that a pick on them is stored with.

The 3D view and the solver find the same surface by its number, so both use this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FACE_DIRECTIONS = ("<X", ">X", "<Y", ">Y", "<Z", ">Z")
# Patches by direction: 1000 numbers for each direction. Only studies of earlier versions have them.
PATCH_NUMBER_BASE = 1000
PATCH_NUMBER_STRIDE = 1000
# Surfaces counted in the order of their exact areas. Two equally large ones can swap
# places from one mesh to the next, so this numbering is only read, from older studies.
EARLIER_NUMBER_BASE = 100000
# Surfaces counted in the order of ``surface_order``.
SURFACE_NUMBER_BASE = 1000000
_FEATURE_ANGLE_DEG = 35.0


@dataclass(frozen=True)
class TriangleSurface:
    """Triangles with their centers, areas and normals, which point away from the middle of the body."""

    points: np.ndarray
    faces: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    edge_scale: float  # median length of the edges
    source: np.ndarray  # position of each triangle in the list that was given

    @property
    def spans(self) -> np.ndarray:
        return np.ptp(self.points, axis=0)

    def measure(self, triangles: np.ndarray) -> tuple[float, np.ndarray]:
        """Area and center of some triangles."""
        areas = self.areas[triangles]
        area = float(np.sum(areas))
        return area, np.sum(self.centers[triangles] * areas[:, None], axis=0) / area


def triangle_surface(points: np.ndarray, faces: np.ndarray) -> TriangleSurface | None:
    """Measure the triangles; those without an area are left out. None if none is left."""
    points, faces = np.asarray(points, dtype=float), np.asarray(faces, dtype=int)
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    doubled = np.linalg.norm(normals, axis=1)
    source = np.flatnonzero(doubled > 1e-12)
    if not source.size:
        return None
    corners, doubled = corners[source], doubled[source]
    normals = normals[source] / doubled[:, None]
    centers = corners.mean(axis=1)
    middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
    normals[np.einsum("ij,ij->i", normals, centers - middle) < 0.0] *= -1.0
    lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    return TriangleSurface(
        points, faces[source], centers, normals, 0.5 * doubled, float(np.median(lengths[lengths > 1e-9])), source)


def outer_triangles(tetrahedra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The faces that belong to one tetrahedron only, and the node of it that is not on the face."""
    faces = tetrahedra[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    opposite = tetrahedra[:, [3, 2, 1, 0]].reshape(-1)
    outside = _once(faces)
    return faces[outside], opposite[outside]


def free_edges(triangles: np.ndarray) -> np.ndarray:
    """The edges that belong to one triangle only."""
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return edges[_once(edges)]


def _once(cells: np.ndarray) -> np.ndarray:
    """Positions of the cells whose nodes, in any order, no other cell has."""
    _cells, first, counts = np.unique(np.sort(cells, axis=1), axis=0, return_index=True, return_counts=True)
    return np.sort(first[counts == 1])


# -- smooth surfaces ------------------------------------------------------------------
def surface_order(surface: TriangleSurface, regions: list[np.ndarray]) -> np.ndarray:
    """The positions of the ``smooth_regions`` in the order in which they are numbered."""
    measures = [surface.measure(region) for region in regions]
    return steady_surface_order(
        [area for area, _center in measures], [center for _area, center in measures], float(surface.spans.max()))


def smooth_regions(surface: TriangleSurface) -> list[np.ndarray]:
    """Split the surface at its sharp edges; the largest region comes first."""
    faces, normals = surface.faces, surface.normals
    weld = max(1e-9, float(surface.spans.max()) * 1e-8)
    # Places instead of node numbers also join STL triangles that have their own vertices.
    places = [tuple(row) for row in np.rint(surface.points / weld).astype(np.int64).tolist()]
    owners_of_edge: dict[tuple, list[int]] = {}
    for index, (a, b, c) in enumerate(faces.tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((places[first], places[second])))
            owners_of_edge.setdefault(edge, []).append(index)

    neighbors: list[set[int]] = [set() for _ in range(len(faces))]
    least = math.cos(math.radians(_FEATURE_ANGLE_DEG))
    for owners in owners_of_edge.values():
        for position, owner in enumerate(owners):
            for other in owners[position + 1:]:
                if float(np.dot(normals[owner], normals[other])) >= least:
                    neighbors[owner].add(other)
                    neighbors[other].add(owner)
    return _largest_first(surface, _connected(neighbors))


def smooth_lines(points: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Split free edges at their corners. Each line holds the positions of its edges."""
    along = points[edges[:, 1]] - points[edges[:, 0]]
    along /= np.linalg.norm(along, axis=1)[:, None]
    edges_at_node: dict[int, list[int]] = {}
    for position, node in zip(np.repeat(np.arange(len(edges)), 2), edges.ravel()):
        edges_at_node.setdefault(int(node), []).append(int(position))
    neighbors: list[set[int]] = [set() for _ in edges]
    least = math.cos(math.radians(_FEATURE_ANGLE_DEG))
    for joined in edges_at_node.values():
        if len(joined) == 2 and abs(float(along[joined[0]] @ along[joined[1]])) >= least:
            neighbors[joined[0]].add(joined[1])
            neighbors[joined[1]].add(joined[0])
    return _connected(neighbors)


def _connected(neighbors: list[set[int]]) -> list[np.ndarray]:
    """Groups of triangles that are joined by their neighbors."""
    groups, visited = [], [False] * len(neighbors)
    for start in range(len(neighbors)):
        if visited[start]:
            continue
        visited[start] = True
        waiting, group = [start], []
        while waiting:
            current = waiting.pop()
            group.append(current)
            for other in neighbors[current]:
                if not visited[other]:
                    visited[other] = True
                    waiting.append(other)
        groups.append(np.asarray(group, dtype=int))
    return groups


def _largest_first(surface: TriangleSurface, groups: list[np.ndarray]) -> list[np.ndarray]:
    measured = [(*surface.measure(group), group) for group in groups]
    measured = [item for item in measured if item[0] > 1e-12]
    measured.sort(key=lambda item: (-item[0], *item[1].tolist()))
    return [group for _area, _center, group in measured]


def steady_surface_order(areas, centers, span: float) -> np.ndarray:
    """Order surfaces by area, then position, whatever round-off or a new mesh adds.

    Values closer than a thousandth count as equal. The upper and lower end of a tube
    are thus always told apart by their position, and a pick on one of them reaches
    the same end in the solver.
    """
    areas = np.asarray(areas, dtype=float)
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    if not len(areas):
        return np.empty(0, dtype=int)
    keys = np.column_stack([-areas / max(float(areas.max()), 1e-300), centers / max(float(span), 1e-300)])

    def arrange(rows: np.ndarray, column: int) -> np.ndarray:
        rows = rows[np.argsort(keys[rows, column], kind="stable")]
        if len(rows) < 2 or column == keys.shape[1] - 1:
            return rows
        breaks = np.flatnonzero(np.diff(keys[rows, column]) > 1e-3) + 1
        return np.concatenate([arrange(run, column + 1) for run in np.split(rows, breaks)])

    return arrange(np.arange(len(areas)), 0)


# -- faces by direction ---------------------------------------------------------------
def axis_and_sign(selector: str) -> tuple[int, float]:
    return "XYZ".index(selector[-1]), -1.0 if selector.startswith("<") else 1.0


def facing_triangles(surface: TriangleSurface, selector: str, *, is_shell: bool = False) -> np.ndarray | None:
    """The triangles at the end of the body that a direction such as ">X" names.

    None for an open shell whose end has no face, only an edge.
    """
    axis, sign = axis_and_sign(selector)
    # Along the direction, so that the end of the body is always the largest value.
    places = sign * surface.centers[:, axis]
    span = float(surface.spans[axis])
    reach = 3.0 * surface.edge_scale
    near = max(1e-6, 0.005 * span, min(reach, 0.08 * span) if span > 1e-9 else reach)
    facing = sign * surface.normals[:, axis] >= 0.30
    if is_shell:
        # Beads of an open shell can have normals along the direction although they are far from
        # the end of the body.
        end = float((sign * surface.points[:, axis]).max())
        if not facing.any() or abs(places[facing].max() - end) > near:
            return None
    if not facing.any():
        facing = np.ones(len(places), dtype=bool)
    return np.flatnonzero(facing & (places >= places[facing].max() - near))


def direction_patches(surface: TriangleSurface, selector: str, *, is_shell: bool = False) -> dict[int, np.ndarray]:
    """The connected patches at the end of the body that a direction names, by their number."""
    chosen = facing_triangles(surface, selector, is_shell=is_shell)
    if chosen is None:
        return {}
    owners_of_edge: dict[tuple[int, int], list[int]] = {}
    for index, (a, b, c) in enumerate(surface.faces[chosen].tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            owners_of_edge.setdefault((min(first, second), max(first, second)), []).append(index)
    neighbors: list[set[int]] = [set() for _ in chosen]
    for owners in owners_of_edge.values():
        for owner in owners:
            neighbors[owner].update(other for other in owners if other != owner)
    patches = _largest_first(surface, [chosen[group] for group in _connected(neighbors)])
    first = PATCH_NUMBER_BASE + FACE_DIRECTIONS.index(selector) * PATCH_NUMBER_STRIDE
    return {first + rank: patch for rank, patch in enumerate(patches)}
