# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Crash models of several parts: one deck with contact and spot welds.

Each part is meshed on its own and keeps its material and shell section. The
parts are joined into one model whose nodes stay separate, so parts touch
only through the automatic contact and hold together only through spot welds.
Supports and the impact face select nodes on the mesh of their own part.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np

from .crash_spot_welds import is_shell_mesh, nodes_near
from .settings import StudyError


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


def assemble_crash_meshes(names: Sequence[str], meshes: Sequence[Any],
                          materials: Sequence[dict[str, Any]]) -> Any:
    """One crash mesh from the meshes of several parts, nodes kept apart.

    The result carries ``crash_parts``: per part its node and element slice,
    material, shell thickness and integration points.
    """
    shells = [is_shell_mesh(mesh) for mesh in meshes]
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
        from .shell_mesh import ShellSurfaceMesh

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


def overlap_warnings(names: Sequence[str], meshes: Sequence[Any]) -> list[str]:
    """Shell parts that start inside each other: their contact pushes them apart when the run begins.

    Sheets that touch have their midsurfaces half of both thicknesses apart. Less than half of that
    is reported; coarse elements on curved flanges come a little closer without harm.
    """
    deepest: dict[tuple[int, int], float] = {}
    for one, other in permutations(range(len(meshes)), 2):
        if not (is_shell_mesh(meshes[one]) and is_shell_mesh(meshes[other])):
            continue
        apart = 0.5 * (meshes[one].shell_thickness + meshes[other].shell_thickness)
        _nodes, distance, _closest = nodes_near(meshes[one], meshes[other], 0.5 * apart)
        if distance.size:
            pair = (min(one, other), max(one, other))
            deepest[pair] = max(deepest.get(pair, 0.0), apart - float(distance.min()))
    return [f"{names[one]} and {names[other]} overlap by {depth:.2g} mm at the start. Move them apart so that they only touch."
            for (one, other), depth in deepest.items()]
