# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Find faces and nodes on the surface of a mesh by a rule or by the number of a pick."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.element_faces import element_family, exterior_faces, face_triangles, midside_nodes
from pylcss.cae.solver_backends.selection import nodes_matching_condition

from .mesh_surfaces import (
    EARLIER_NUMBER_BASE,
    FACE_DIRECTIONS,
    PATCH_NUMBER_BASE,
    PATCH_NUMBER_STRIDE,
    SURFACE_NUMBER_BASE,
    TriangleSurface,
    axis_and_sign,
    direction_patches,
    facing_triangles,
    free_edges,
    outer_triangles,
    smooth_lines,
    smooth_regions,
    surface_order,
    triangle_surface,
)
from .settings import StudyError


# -- arrays of a mesh -----------------------------------------------------------------
def mesh_points(mesh: Any) -> np.ndarray | None:
    """Node coordinates as a (3, n) array; None if *mesh* is no mesh."""
    if isinstance(mesh, dict):
        if mesh.get("mesh") is not None:
            return mesh_points(mesh["mesh"])
        points = np.asarray(mesh["vertices"], dtype=float) if mesh.get("vertices") is not None else None
        return points[:, :3].T if points is not None and points.ndim == 2 and len(points) else None
    points = np.asarray(getattr(mesh, "p", ()), dtype=float)
    return points[:3] if points.ndim == 2 and points.shape[0] >= 3 and points.shape[1] else None


def mesh_tetrahedra(mesh: Any) -> np.ndarray | None:
    """Corner nodes of the tetrahedra as an (n, 4) array; None for a shell or a surface."""
    if isinstance(mesh, dict):
        if mesh.get("mesh") is not None:
            return mesh_tetrahedra(mesh["mesh"])
        cells = np.asarray(mesh.get("t", ()))
    else:
        cells = np.asarray(getattr(mesh, "t", ()))
    return cells[:4].T.astype(int) if cells.ndim == 2 and cells.shape[0] in (4, 10) else None


def mesh_triangles(mesh: Any) -> np.ndarray | None:
    """Corner nodes of the triangles of a sheet or a surface as an (n, 3) array; None for a solid."""
    if isinstance(mesh, dict):
        if mesh.get("mesh") is not None:
            return mesh_triangles(mesh["mesh"])
        for name in ("faces", "triangles"):
            if mesh.get(name) is not None:
                return np.asarray(mesh[name], dtype=int)[:, :3]
        cells = np.asarray(mesh.get("t", ()))
    else:
        cells = np.asarray(getattr(mesh, "t", ()))
        blocks = [(element_family(kind), nodes) for kind, nodes in getattr(mesh, "cell_blocks", None) or ()]
        if blocks and all(family in ("tri", "quad") for family, _nodes in blocks):  # a 2D model
            return np.concatenate([face_triangles(family, nodes) for family, nodes in blocks])
    return cells.T.astype(int) if cells.ndim == 2 and cells.shape[0] == 3 else None


def mesh_surface(mesh: Any) -> TriangleSurface | None:
    """The outer triangles of a mesh."""
    points = mesh_points(mesh)
    if points is None:
        return None
    tetrahedra = mesh_tetrahedra(mesh)
    faces = mesh_triangles(mesh) if tetrahedra is None else outer_triangles(tetrahedra)[0]
    if faces is None:
        faces = _outer_triangles_of_solids(mesh.get("mesh") if isinstance(mesh, dict) else mesh)
    return None if faces is None or not len(faces) else triangle_surface(points.T, faces)


def _outer_triangles_of_solids(mesh: Any) -> np.ndarray | None:
    """The outside of a mesh of hexahedra and wedges, with two triangles for a face of four corners."""
    if getattr(mesh, "cell_blocks", None) is None:
        return None
    outside = [group.nodes[:, :group.corner_count] for group in exterior_faces(mesh)]
    triangles = [corners[:, [0, last - 1, last]] for corners in outside for last in range(2, corners.shape[1])]
    return np.concatenate(triangles) if triangles else None


# -- rules ----------------------------------------------------------------------------
def select_on_mesh(mesh: Any, rule: Any) -> list[dict[str, Any]]:
    """The part of a mesh that a ``SelectionRule`` names."""
    if rule.entity == "Edge":
        return [_mesh_part(mesh, _edge_nodes_by_rule(mesh, rule))]
    if rule.entity == "Vertex":
        return [_mesh_part(mesh, _nodes_by_rule(mesh_points(mesh), rule))]
    if rule.method == "Direction" and rule.direction not in FACE_DIRECTIONS:
        raise StudyError(
            f"'{rule.direction}' is not a direction. A mesh part accepts <X, >X, <Y, >Y, <Z or >Z.")
    if rule.method == "Index" and not 0 <= rule.number < len(FACE_DIRECTIONS):
        raise StudyError(f"Mesh face index {rule.number} is out of range; use 0..{len(FACE_DIRECTIONS) - 1}.")
    if rule.method in {"Direction", "Index"}:
        direction = rule.direction if rule.method == "Direction" else FACE_DIRECTIONS[rule.number]
        return [_end_of_mesh(mesh, direction)]

    surface = mesh_surface(mesh)
    if surface is None:
        raise StudyError("The outer surface of the mesh was not found.")
    if rule.method == "NearestToPoint":
        chosen = [int(np.argmin(np.linalg.norm(surface.centers - rule.point, axis=1)))]
    elif rule.method == "Largest Area":
        is_shell = mesh_tetrahedra(mesh) is None
        ends = [facing_triangles(surface, direction, is_shell=is_shell) for direction in FACE_DIRECTIONS]
        chosen = max((end for end in ends if end is not None), key=lambda end: surface.areas[end].sum(), default=[])
    elif rule.method == "Box":
        chosen = np.all((surface.centers >= rule.low) & (surface.centers <= rule.high), axis=1)
    elif rule.method == "Coordinate Range":
        chosen = nodes_matching_condition(SimpleNamespace(p=surface.centers.T), rule.expression, label="Coordinate range")
    else:
        chosen = []
    return [_mesh_face(mesh, surface.faces[chosen])]


def _edge_nodes_by_rule(mesh: Any, rule: Any) -> np.ndarray:
    """The nodes on the free edge of a shell or 2D mesh that a rule names."""
    triangles = mesh_triangles(mesh)
    if triangles is None:
        raise StudyError("A solid mesh has no edges to select. Select a face or mesh nodes.")
    points = mesh_points(mesh).T
    edges = free_edges(triangles)
    middles = points[edges].mean(axis=1)
    if rule.method == "Direction" and rule.direction in FACE_DIRECTIONS:
        chosen = np.isin(edges, _end_nodes(points.T, rule.direction)).all(axis=1)
    elif rule.method == "NearestToPoint":
        nearest = int(np.argmin(np.linalg.norm(middles - rule.point, axis=1)))
        chosen = next(line for line in smooth_lines(points, edges) if nearest in line)
    elif rule.method == "Box":
        chosen = np.all((middles >= rule.low) & (middles <= rule.high), axis=1)
    elif rule.method == "Coordinate Range":
        chosen = nodes_matching_condition(SimpleNamespace(p=middles.T), rule.expression, label="Coordinate range")
    else:
        raise StudyError("The edges of a mesh are found by a direction, the nearest point, a box or a coordinate range.")
    return _with_midside_nodes(mesh, edges[chosen])


def _nodes_by_rule(points: np.ndarray, rule: Any) -> np.ndarray:
    if rule.method == "Direction":
        if rule.direction not in FACE_DIRECTIONS:
            raise StudyError("Vertex direction must be one of <X, >X, <Y, >Y, <Z, >Z.")
        return _end_nodes(points, rule.direction)
    if rule.method == "NearestToPoint":
        return np.array([np.argmin(np.linalg.norm(points.T - rule.point, axis=1))])
    if rule.method == "Index":
        if not 0 <= rule.number < points.shape[1]:
            raise StudyError(f"Mesh vertex index {rule.number} is out of range (0..{points.shape[1] - 1}).")
        return np.array([rule.number])
    if rule.method == "Box":
        return np.flatnonzero(np.all((points.T >= rule.low) & (points.T <= rule.high), axis=1))
    if rule.method == "Coordinate Range":
        return nodes_matching_condition(SimpleNamespace(p=points), rule.expression, label="Coordinate range")
    raise StudyError(f"{rule.method} is not meaningful for mesh vertices. Use Direction, Nearest Point, "
                     "Index, Bounding Box, or Coordinate Range.")


def _end_nodes(points: np.ndarray, direction: str) -> np.ndarray:
    """The nodes at the end of the mesh that a direction names."""
    axis, sign = axis_and_sign(direction)
    places = sign * points[axis]
    return np.flatnonzero(places >= places.max() - max(1e-6, 0.0025 * float(np.ptp(points, axis=1).max())))


def _end_of_mesh(mesh: Any, direction: str) -> dict[str, Any]:
    """The face at an end of the mesh, or the nodes of the free edge if a shell has no face there."""
    surface = mesh_surface(mesh)
    chosen = (None if surface is None
              else facing_triangles(surface, direction, is_shell=mesh_tetrahedra(mesh) is None))
    if chosen is None:
        return _mesh_part(mesh, _end_nodes(mesh_points(mesh), direction))
    return _mesh_face(mesh, surface.faces[chosen])


# -- picks ----------------------------------------------------------------------------
def picked_on_mesh(mesh: Any, entity: str, numbers: list[int]) -> list[dict[str, Any] | None]:
    """The parts of a mesh behind the numbers of a pick; None for a number that is not there."""
    if entity == "Edge":
        raise StudyError("A new mesh has no fixed link to CAD edges. Pick the edge on the CAD body.")
    if entity == "Vertex":
        ids = np.asarray(numbers)
        ids = np.unique(ids[ids < mesh_points(mesh).shape[1]])
        if not ids.size:
            raise StudyError("None of the stored mesh vertex indices exist on this mesh.")
        return [_mesh_part(mesh, ids)]
    # In older files, 0 to 5 mean all faces of one direction.
    patches = {number: _end_of_mesh(mesh, FACE_DIRECTIONS[number]) for number in numbers if number < len(FACE_DIRECTIONS)}
    surface = mesh_surface(mesh)
    if surface is not None:
        for number, triangles in _numbered_triangles(mesh, surface, numbers).items():
            patches[number] = _mesh_face(mesh, surface.faces[triangles])
    return [patches.get(number) for number in numbers]


def _numbered_triangles(mesh: Any, surface: TriangleSurface, numbers: list[int]) -> dict[int, np.ndarray]:
    found: dict[int, np.ndarray] = {}
    if max(numbers) >= EARLIER_NUMBER_BASE:
        regions = smooth_regions(surface)
        found.update(enumerate(regions, EARLIER_NUMBER_BASE))
        found.update(enumerate((regions[position] for position in surface_order(surface, regions)), SURFACE_NUMBER_BASE))
    for direction in {(number - PATCH_NUMBER_BASE) // PATCH_NUMBER_STRIDE for number in numbers}:
        if 0 <= direction < len(FACE_DIRECTIONS):
            found.update(direction_patches(
                surface, FACE_DIRECTIONS[direction], is_shell=mesh_tetrahedra(mesh) is None))
    return {number: found[number] for number in numbers if number in found}


# -- result ---------------------------------------------------------------------------
def _mesh_face(mesh: Any, faces: np.ndarray) -> dict[str, Any]:
    """The nodes of outer triangles, with the midside nodes of second-order elements."""
    return _mesh_part(mesh, _with_midside_nodes(mesh, faces), faces)


def _with_midside_nodes(mesh: Any, cells: np.ndarray) -> np.ndarray:
    elements = mesh.get("mesh") if isinstance(mesh, dict) else mesh
    ids = np.unique(cells)
    return ids if elements is None or not len(ids) else np.union1d(ids, midside_nodes(elements, cells))


def _mesh_part(mesh: Any, ids: np.ndarray, faces: np.ndarray | None = None) -> dict[str, Any]:
    """Nodes of a mesh with what the symbols of a support or load are drawn on."""
    if not len(ids):
        raise StudyError("The selection matched no mesh nodes.")
    points = mesh_points(mesh)
    chosen = points[:, ids]
    low, high = chosen.min(axis=1), chosen.max(axis=1)
    part = {
        "mesh_selection": True,
        "node_ids": ids.tolist(),
        "center": (0.5 * (low + high)).tolist(),
        "bbox": {f"{axis}{end}": float(value) for end, values in (("min", low), ("max", high))
                 for axis, value in zip("xyz", values)},
    }
    if faces is not None:
        nodes, triangles = np.unique(faces, return_inverse=True)
        part["surface_vertices"] = points[:, nodes].T.tolist()
        part["surface_triangles"] = triangles.reshape(-1, 3).tolist()
        return part
    part["selected_vertices"] = chosen.T.tolist()
    # The open end of a shell has no face. Its edges are kept, so that the whole rim can be shown.
    triangles = mesh_triangles(mesh)
    if triangles is not None:
        edges = free_edges(triangles)
        edges = edges[np.isin(edges, ids).all(axis=1)]
        if len(edges):
            nodes, lines = np.unique(edges, return_inverse=True)
            part["edge_vertices"] = points[:, nodes].T.tolist()
            part["edge_lines"] = lines.reshape(-1, 2).tolist()
    return part
