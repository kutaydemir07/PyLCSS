# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Crash models of several parts: one deck with contact and spot welds.

Each part is meshed on its own and keeps its material and shell section. The
parts are joined into one model whose nodes stay separate, so parts touch
only through the automatic contact and hold together only through spot welds.
Supports and the impact face select nodes on the mesh of their own part.

A spot-weld connection joins two shell parts along their flange overlap:
wherever the second part lies within the sheet contact distance of the first,
weld points are spread at the requested pitch, the middle of the overlap
first. Each weld is a spot-weld beam (*MAT_SPOTWELD, beam formulation 9)
from the first sheet to the second, tied to both by *CONTACT_SPOTWELD, the
usual mesh-independent weld of crash models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .settings import StudyError

DEFAULT_WELD_PITCH_MM = 30.0
DEFAULT_WELD_DIAMETER_MM = 6.0


@dataclass
class CrashPart:
    """One part of an assembled crash model and its slice of nodes and elements."""

    name: str
    node_start: int
    node_count: int
    element_start: int
    element_count: int
    material: dict[str, Any]
    thickness: float = 0.0
    nip: int = 0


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
    pitch_mm: float = DEFAULT_WELD_PITCH_MM
    extra: dict[str, Any] = field(default_factory=dict)


def _shell_like(mesh: Any) -> bool:
    connectivity = np.asarray(getattr(mesh, "t", np.empty((0, 0))))
    return connectivity.ndim == 2 and connectivity.shape[0] == 3


def assemble_crash_meshes(names: Sequence[str], meshes: Sequence[Any],
                          materials: Sequence[dict[str, Any]]) -> Any:
    """One crash mesh from the meshes of several parts, nodes kept apart.

    The result carries ``crash_parts``: per part its node and element slice,
    material, shell thickness and integration points.
    """
    shells = [_shell_like(mesh) for mesh in meshes]
    if any(shells) and not all(shells):
        raise StudyError("All parts of a crash model need the same element type.")
    points, connectivity, parts = [], [], []
    node_start = element_start = 0
    pairs = []
    for name, mesh, material in zip(names, meshes, materials):
        xyz = np.asarray(mesh.p, dtype=float)
        cells = np.asarray(mesh.t, dtype=int)
        if not all(shells):
            cells = cells[:4]
        quad_pairs = np.asarray(getattr(mesh, "shell_quad_triangles", np.empty((0, 2))),
                                dtype=int).reshape(-1, 2)
        if quad_pairs.size:
            pairs.append(quad_pairs + element_start)
        points.append(xyz)
        connectivity.append(cells + node_start)
        parts.append(CrashPart(
            name=str(name), node_start=node_start, node_count=xyz.shape[1],
            element_start=element_start, element_count=cells.shape[1],
            material=dict(material),
            thickness=float(getattr(mesh, "shell_thickness", 0.0) or 0.0) if all(shells) else 0.0,
            nip=int(getattr(mesh, "shell_nip", 0) or 0) if all(shells) else 0,
        ))
        node_start += xyz.shape[1]
        element_start += cells.shape[1]
    p = np.hstack(points)
    t = np.hstack(connectivity)
    if all(shells):
        from .meshing import ShellSurfaceMesh

        combined = ShellSurfaceMesh.__new__(ShellSurfaceMesh)
        combined.p = np.ascontiguousarray(p)
        combined.t = np.ascontiguousarray(t)
        combined.shell_quad_triangles = (np.vstack(pairs) if pairs
                                         else np.empty((0, 2), dtype=int))
        combined.shell_thickness = parts[0].thickness
        combined.shell_nip = parts[0].nip
    else:
        from skfem import MeshTet

        combined = MeshTet(p, t)
    combined.crash_parts = parts
    return combined


def part_of_nodes(mesh: Any, node_index: np.ndarray) -> np.ndarray:
    """Index into ``mesh.crash_parts`` of each zero-based node; zeros for one part."""
    from pylcss.cae.solver_backends.mesh import crash_part_of_nodes

    return crash_part_of_nodes(mesh, node_index)


# -- conditions -------------------------------------------------------------

def localize_condition(record: dict[str, Any], part_mesh: Any, offset: int, *,
                       key: str = "geometries", tolerance: float | None = None,
                       cap_to_mesh_tolerance: bool = True, label: str = "") -> dict[str, Any]:
    """Resolve a condition on the mesh of its part; node ids then address the assembly."""
    from pylcss.cae.solver_backends.selection import (
        nodes_matching_condition,
        nodes_matching_geometries,
        normalize_geometries,
    )

    record = dict(record)
    condition = str(record.get("condition") or "").strip()
    geometries = normalize_geometries(record.get(key))
    if condition:
        nodes = np.asarray(nodes_matching_condition(part_mesh, condition), dtype=int)
        record.pop("condition", None)
    elif geometries:
        kwargs = {"cap_to_mesh_tolerance": cap_to_mesh_tolerance}
        if tolerance is not None:
            kwargs["tolerance"] = tolerance
        nodes = np.asarray(nodes_matching_geometries(part_mesh, geometries, **kwargs), dtype=int)
    else:
        return record
    if not nodes.size:
        raise StudyError(f"{label or record.get('name') or 'A condition'}: the selection matched "
                         "no mesh nodes of its part.")
    record[key] = [{"node_ids": nodes + int(offset)}]
    return record


# -- spot welds -------------------------------------------------------------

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


def spot_weld_sites(first: Any, second: Any, *, pitch: float, reach: float) -> np.ndarray:
    """End points ``(N, 2, 3)`` of welds from shell mesh *first* to shell mesh *second*.

    Nodes of *first* within *reach* of *second* form the overlap. Welds go to
    the nodes deepest inside the overlap first, each at least *pitch* from the
    others, which puts one row along a narrow flange and a grid on a wide one.
    """
    xyz = np.asarray(first.p, dtype=float).T
    tri = np.asarray(first.t, dtype=int).T
    other_xyz = np.asarray(second.p, dtype=float).T
    other_tri = np.asarray(second.t, dtype=int).T
    low, high = other_xyz.min(axis=0) - reach, other_xyz.max(axis=0) + reach
    candidates = np.flatnonzero(np.all((xyz >= low) & (xyz <= high), axis=1))
    distance, closest = _surface_distance(xyz[candidates], other_xyz, other_tri, reach)
    inside = distance <= reach
    overlap = candidates[inside]
    if not overlap.size:
        return np.empty((0, 2, 3))
    target = np.full((len(xyz), 3), np.nan)
    target[overlap] = closest[inside]

    # Depth inside the overlap: distance along the mesh to its border.
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges, uses = np.unique(edges, axis=0, return_counts=True)
    in_overlap = np.zeros(len(xyz), dtype=bool)
    in_overlap[overlap] = True
    border = np.zeros(len(xyz), dtype=bool)
    crossing = in_overlap[edges[:, 0]] != in_overlap[edges[:, 1]]
    border[edges[crossing].ravel()] = True
    # Quads are stored as triangle pairs: their diagonal is used twice, a free edge once.
    border[edges[uses == 1].ravel()] = True
    border &= in_overlap
    keep = in_overlap[edges[:, 0]] & in_overlap[edges[:, 1]]
    inner = edges[keep]
    length = np.linalg.norm(xyz[inner[:, 0]] - xyz[inner[:, 1]], axis=1)
    graph = coo_matrix((np.r_[length, length], (np.r_[inner[:, 0], inner[:, 1]],
                                                 np.r_[inner[:, 1], inner[:, 0]])),
                       shape=(len(xyz), len(xyz))).tocsr()
    sources = np.flatnonzero(border)
    if sources.size:
        depth = dijkstra(graph, directed=False, indices=sources, min_only=True)
    else:
        depth = np.zeros(len(xyz))
    depth = np.where(np.isfinite(depth), depth, 0.0)

    order = overlap[np.lexsort((xyz[overlap, 2], xyz[overlap, 1], xyz[overlap, 0],
                                -np.round(depth[overlap], 6)))]
    chosen: list[int] = []
    cells: dict[tuple[int, int, int], list[int]] = {}
    for node in order:
        point = xyz[node]
        key = tuple(int(v) for v in np.floor(point / pitch))
        clear = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.linalg.norm(xyz[other] - point) < pitch:
                            clear = False
                            break
                    if not clear:
                        break
                if not clear:
                    break
            if not clear:
                break
        if clear:
            chosen.append(int(node))
            cells.setdefault(key, []).append(int(node))
    chosen_array = np.asarray(chosen, dtype=int)
    return np.stack([xyz[chosen_array], target[chosen_array]], axis=1)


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
        if not (_shell_like(mesh_a) and _shell_like(mesh_b)):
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
            shear_failure_kn=shear, pitch_mm=pitch,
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
