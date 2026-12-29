# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Spot welds between the sheets of a crash model.

A connection joins two shell parts wherever the second lies within the contact distance of the
first. Each weld is a spot-weld beam (*MAT_SPOTWELD, beam formulation 9) from the first sheet to the
second, tied to both by *CONTACT_SPOTWELD, the usual mesh-independent weld of crash models.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .settings import StudyError

DEFAULT_WELD_PITCH_MM = 30.0
DEFAULT_WELD_DIAMETER_MM = 6.0


@dataclass
class SpotWeldGroup:
    """Spot welds of one connection: their end points and beam properties."""

    first: int
    second: int
    first_name: str
    second_name: str
    ends: np.ndarray
    diameter_mm: float
    normal_failure_kn: float = 0.0
    shear_failure_kn: float = 0.0


def is_shell_mesh(mesh: Any) -> bool:
    connectivity = np.asarray(getattr(mesh, "t", np.empty((0, 0))))
    return connectivity.ndim == 2 and connectivity.shape[0] == 3


def spot_weld_groups(connections: Sequence[dict[str, Any]], names: Sequence[str],
                     meshes: Sequence[Any]) -> list[SpotWeldGroup]:
    """Weld groups of the study's spot-weld connections, placed on the part meshes."""
    index = {str(name).casefold(): k for k, name in enumerate(names)}
    groups = []
    for row, connection in enumerate(connections, start=1):
        parts = [str(name) for name in connection.get("parts") or []]
        label = f"Spot welds {' – '.join(parts) or row}"
        if len(parts) != 2 or parts[0].casefold() == parts[1].casefold():
            raise StudyError(f"{label}: choose two different parts.")
        try:
            first, second = (index[name.casefold()] for name in parts)
        except KeyError as exc:
            raise StudyError(f"{label}: the study has no part named {exc.args[0]!r}.") from exc
        mesh_a, mesh_b = meshes[first], meshes[second]
        if not (is_shell_mesh(mesh_a) and is_shell_mesh(mesh_b)):
            raise StudyError(f"{label}: spot welds join shell parts; set the mesh to Shell.")
        pitch = _positive(connection.get("pitch_mm", DEFAULT_WELD_PITCH_MM), f"{label}: pitch")
        diameter = _positive(connection.get("diameter_mm", DEFAULT_WELD_DIAMETER_MM),
                             f"{label}: weld diameter")
        normal = _nonnegative(connection.get("normal_failure_kN", 0.0), f"{label}: normal failure force")
        shear = _nonnegative(connection.get("shear_failure_kN", 0.0), f"{label}: shear failure force")
        t_a = float(getattr(mesh_a, "shell_thickness", 0.0) or 0.0)
        t_b = float(getattr(mesh_b, "shell_thickness", 0.0) or 0.0)
        # Sheets that touch have their midsurfaces half of both thicknesses apart;
        # the extra allowance takes in small CAD gaps and curved flanges.
        contact = 0.5 * (t_a + t_b)
        reach = contact + max(0.5, 0.5 * contact)
        ends = spot_weld_sites(mesh_a, mesh_b, pitch=pitch, reach=reach)
        if not len(ends):
            raise StudyError(
                f"{label}: {parts[0]} and {parts[1]} do not overlap within {reach:.3g} mm, so no "
                "weld can be placed. Bring their flanges into contact."
            )
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        if np.any(length < 0.05 * max(contact, 1e-9)):
            raise StudyError(
                f"{label}: the shells of {parts[0]} and {parts[1]} lie on top of each other. "
                "Offset the flanges by half of both sheet thicknesses."
            )
        groups.append(SpotWeldGroup(
            first=first, second=second, first_name=parts[0], second_name=parts[1],
            ends=ends, diameter_mm=diameter, normal_failure_kn=normal,
            shear_failure_kn=shear,
        ))
    return groups


def _positive(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label} must be numeric.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise StudyError(f"{label} must be greater than zero.")
    return number


def _nonnegative(value: Any, label: str) -> float:
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label} must be numeric.") from exc
    if not math.isfinite(number) or number < 0.0:
        raise StudyError(f"{label} must not be negative.")
    return number


# -- places of the welds ---------------------------------------------------------------

def spot_weld_sites(first: Any, second: Any, *, pitch: float, reach: float) -> np.ndarray:
    """End points ``(N, 2, 3)`` of welds from shell mesh *first* to shell mesh *second*.

    Nodes of *first* within *reach* of *second* form the overlap. Each separate overlap gets one row
    along the middle of a narrow flange, or a grid on a wide one, *pitch* apart to half an element.
    """
    nodes, _distance, closest = nodes_near(first, second, reach)
    if not nodes.size:
        return np.empty((0, 2, 3))
    points = np.asarray(first.p, dtype=float).T
    graph, depth, size = _overlap_graph(points, np.asarray(first.t, dtype=int).T, nodes)
    points = points[nodes]
    middle = _middle_nodes(points, depth, 0.5 * pitch, 0.5 * size)
    chosen: list[int] = []
    count, part = connected_components(graph, directed=False)
    for number in range(count):
        chosen += _row_of_welds(points, graph, np.flatnonzero(middle & (part == number)), pitch, size)
    return np.stack([points[chosen], closest[chosen]], axis=1)


def _overlap_graph(points: np.ndarray, triangles: np.ndarray, nodes: np.ndarray) -> tuple[Any, np.ndarray, float]:
    """Edges between the *nodes* of the overlap, the distance of each node to its border, and the element size."""
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, uses = np.unique(edges, axis=0, return_counts=True)
    place = np.full(len(points), -1)
    place[nodes] = np.arange(len(nodes))
    ends = place[edges]
    inside = ends >= 0
    border = np.zeros(len(nodes), dtype=bool)
    # Quads are stored as triangle pairs: their diagonal is used twice, a free edge once.
    outer = ends[(inside.sum(axis=1) == 1) | (uses == 1)]
    border[outer[outer >= 0]] = True
    inner = inside.all(axis=1)
    length = np.linalg.norm(points[edges[inner, 0]] - points[edges[inner, 1]], axis=1)
    graph = coo_matrix((length, ends[inner].T), shape=(len(nodes), len(nodes))).tocsr()
    depth = np.zeros(len(nodes))
    if border.any():
        depth = dijkstra(graph, directed=False, indices=np.flatnonzero(border), min_only=True)
        depth[~np.isfinite(depth)] = 0.0
    return graph, depth, float(np.median(length)) if length.size else 0.0


def _middle_nodes(points: np.ndarray, depth: np.ndarray, far: float, tolerance: float) -> np.ndarray:
    """Whether a node lies in the middle of its flange, or at least *far* from the border."""
    around = cKDTree(points).query_ball_point(points, far)
    deepest = np.array([depth[near].max() for near in around])
    return depth >= np.minimum(deepest, far) - tolerance


def _row_of_welds(points: np.ndarray, graph: Any, nodes: np.ndarray, pitch: float, size: float) -> list[int]:
    """Nodes for the welds of one overlap, with the same free length at both ends of a row."""
    if not nodes.size:
        return []

    def farthest_from(node: int) -> int:
        return int(nodes[np.argmax(dijkstra(graph, directed=False, indices=node)[nodes])])

    def spread(start: int) -> list[int]:
        chosen, distance = [start], np.linalg.norm(points[nodes] - points[start], axis=1)
        while (free := distance >= pitch - 0.5 * size).any():
            # The nearest free node goes on along the row and leaves no gap.
            chosen.append(int(nodes[np.argmin(np.where(free, distance, np.inf))]))
            distance = np.minimum(distance, np.linalg.norm(points[nodes] - points[chosen[-1]], axis=1))
        return chosen

    start = farthest_from(int(nodes[0]))
    end = farthest_from(start)
    from_end_to_end = spread(start)
    rest = float(np.linalg.norm(points[from_end_to_end] - points[end], axis=1).min())
    from_start = np.linalg.norm(points[nodes] - points[start], axis=1)
    centered = spread(int(nodes[np.argmin(np.abs(from_start - 0.5 * rest))]))
    return centered if len(centered) >= len(from_end_to_end) else from_end_to_end


def nodes_near(first: Any, second: Any, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes of *first* within *reach* of the surface of *second*, their distances and the closest points."""
    points, surface = np.asarray(first.p, dtype=float).T, np.asarray(second.p, dtype=float).T
    boxed = np.flatnonzero(np.all((points >= surface.min(axis=0) - reach) & (points <= surface.max(axis=0) + reach), axis=1))
    distance, closest = _surface_distance(points[boxed], surface, np.asarray(second.t, dtype=int).T, reach)
    near = distance <= reach
    return boxed[near], distance[near], closest[near]


def _closest_on_triangles(point: np.ndarray, a: np.ndarray, b: np.ndarray,
                          c: np.ndarray) -> np.ndarray:
    """Closest points to *point* (one per row) on triangles ``abc`` (Ericson)."""
    ab, ac, ap = b - a, c - a, point - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = point - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = point - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    safe = np.where(np.abs(denom) > 1e-300, denom, 1.0)
    v = vb / safe
    w = vc / safe
    result = a + ab * v[:, None] + ac * w[:, None]

    def put(mask, value):
        result[mask] = value[mask]

    with np.errstate(divide="ignore", invalid="ignore"):
        # Edge regions first, vertex regions last so they win at corners.
        edge_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put(edge_bc, b + (c - b) * t_bc[:, None])
        edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        put(edge_ac, a + ac * (d2 / (d2 - d6))[:, None])
        edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        put(edge_ab, a + ab * (d1 / (d1 - d3))[:, None])
        put((d6 >= 0) & (d5 <= d6), c)
        put((d3 >= 0) & (d4 <= d3), b)
        put((d1 <= 0) & (d2 <= 0), a)
    return result


def _surface_distance(points: np.ndarray, xyz: np.ndarray, triangles: np.ndarray,
                      reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance from *points* to a triangle surface within *reach*, and the closest points."""
    a, b, c = xyz[triangles[:, 0]], xyz[triangles[:, 1]], xyz[triangles[:, 2]]
    centre = (a + b + c) / 3.0
    radius = float(np.max(np.linalg.norm(np.stack([a, b, c], axis=1) - centre[:, None], axis=2)))
    found = cKDTree(centre).query_ball_point(points, reach + radius)
    sizes = np.fromiter(map(len, found), dtype=int, count=len(found))
    node = np.repeat(np.arange(len(points)), sizes)
    tri = np.concatenate([np.asarray(item, dtype=int) for item in found if item] or
                         [np.empty(0, dtype=int)])
    distance = np.full(len(points), np.inf)
    closest = np.full((len(points), 3), np.nan)
    if not tri.size:
        return distance, closest
    near = _closest_on_triangles(points[node], a[tri], b[tri], c[tri])
    gap = np.linalg.norm(near - points[node], axis=1)
    order = np.lexsort((gap, node))
    first = np.unique(node[order], return_index=True)[1]
    pick = order[first]
    distance[node[pick]] = gap[pick]
    closest[node[pick]] = near[pick]
    return distance, closest
