# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Faces, edges and volumes of analysis elements, integrated with their shape functions.

Every surface, line and body load of the CalculiX decks takes its nodal shares
from here, so a force, a pressure and an elastic support on the same face use
the same weights on tetrahedra, hexahedra, wedges, shells and plane elements.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np

from .base import SolverBackendError
from .mesh import mesh_to_tet4, mesh_to_tet10, tet10_connectivity
from .plane_section import PlaneSection, plane_section
from .selection import (
    HEX_FACE_CORNERS,
    TET_FACE_CORNERS,
    WEDGE_FACE_CORNERS,
    cad_face_normal,
    cad_facets_matching_geometries,
    nodes_matching_geometries,
)

_CORNERS = {"tet": 4, "hex": 8, "wedge": 6, "tri": 3, "quad": 4, "line": 2}
# Corner pair of each midside node, in connectivity order after the corners.
_EDGES = {
    "tet": ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)),
    "hex": ((0, 1), (1, 2), (2, 3), (0, 3), (4, 5), (5, 6), (6, 7), (4, 7),
            (0, 4), (1, 5), (2, 6), (3, 7)),
    "wedge": ((0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)),
    "tri": ((0, 1), (1, 2), (0, 2)),
    "quad": ((0, 1), (1, 2), (2, 3), (0, 3)),
    "line": ((0, 1),),
}
_FACES = {
    "tet": tuple(tuple(int(i) for i in row) for row in TET_FACE_CORNERS),
    "hex": HEX_FACE_CORNERS,
    "wedge": WEDGE_FACE_CORNERS,
}
_FACE_CORNERS = {3: 3, 6: 3, 4: 4, 8: 4}
# Family and order of a surface element, by its number of nodes.
_SURFACE_KINDS = {3: ("tri", False), 6: ("tri", True), 4: ("quad", False), 8: ("quad", True)}
_FAMILY = {
    "tetra": "tet", "tetra10": "tet", "hexahedron": "hex", "hexahedron20": "hex",
    "wedge": "wedge", "wedge15": "wedge", "triangle": "tri", "triangle6": "tri",
    "quad": "quad", "quad8": "quad", "line": "line", "line3": "line",
}


@dataclass(frozen=True)
class ElementFaces:
    """Faces of one node count: corners first, then the midside nodes in edge order."""

    nodes: np.ndarray  # (F, k) zero-based mesh nodes
    elements: np.ndarray  # (F,) zero-based element numbers over the whole mesh
    faces: np.ndarray  # (F,) one-based CalculiX face numbers; 0 for a shell
    inside: np.ndarray  # (F, 3) centroid of the element behind each face
    section: PlaneSection | None = None  # of a 2D model, whose faces are the edges of its elements

    @property
    def corner_count(self) -> int:
        return 2 if self.section is not None else _FACE_CORNERS[self.nodes.shape[1]]

    def quadrature(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shape values ``(Q, k)`` and weighted area vectors ``(F, Q, 3)``."""
        if self.section is not None:
            return self.section.edge_quadrature(points[self.nodes])
        return face_quadrature(points[self.nodes])

    def only(self, rows: np.ndarray) -> ElementFaces:
        return ElementFaces(self.nodes[rows], self.elements[rows], self.faces[rows], self.inside[rows], self.section)


def element_family(cell_type: str) -> str:
    """Return tet, hex, wedge, tri, quad or line for a meshio or CalculiX type name."""
    name = str(cell_type).strip().lower()
    if name in _FAMILY:
        return _FAMILY[name]
    if name.startswith("c3d"):
        digits = "".join(ch for ch in name[3:] if ch.isdigit())
        family = {"4": "tet", "10": "tet", "8": "hex", "20": "hex", "6": "wedge", "15": "wedge"}.get(digits)
    else:
        digits = "".join(ch for ch in name.lstrip("cpsaxem3d") if ch.isdigit())
        family = {"3": "tri", "6": "tri", "4": "quad", "8": "quad"}.get(digits)
    if family is None:
        raise SolverBackendError(f"Element type {cell_type!r} has no face definition.")
    return family


def corner_count(family: str) -> int:
    return _CORNERS[family]


def element_blocks(mesh: Any) -> list[tuple[str, np.ndarray]]:
    """Return ``(family, (E, n) connectivity)`` of every element block, in element order."""
    if hasattr(mesh, "beam_cells"):
        return [("line", np.asarray(mesh.beam_cells, dtype=int))]
    if hasattr(mesh, "shell_thickness"):
        quadratic = [("tri", getattr(mesh, "shell_triangles6", None)),
                     ("quad", getattr(mesh, "shell_quads8", None))]
        blocks = [(family, np.asarray(cells, dtype=int)) for family, cells in quadratic
                  if cells is not None and len(cells)]
        if blocks:
            return blocks
    raw_blocks = getattr(mesh, "cell_blocks", None)
    if raw_blocks:
        return [(element_family(name), np.asarray(cells, dtype=int)) for name, cells in raw_blocks]
    if hasattr(mesh, "shell_thickness"):
        triangles = np.asarray(mesh.t, dtype=int).T
        single = np.ones(len(triangles), dtype=bool)
        pairs = np.asarray(getattr(mesh, "shell_quad_triangles", ()), dtype=int)
        if pairs.size:
            single[pairs.ravel()] = False
            blocks = [("tri", triangles[single]), ("quad", np.asarray(mesh.shell_quads, dtype=int))]
        else:
            blocks = [("tri", triangles)]
        return [(family, cells) for family, cells in blocks if len(cells)]
    if np.asarray(mesh.t).shape[0] in (2, 3):
        return [("line", np.asarray(mesh.t, dtype=int).T)]
    if tet10_connectivity(mesh) is not None:
        return [("tet", mesh_to_tet10(mesh, [])[1])]
    return [("tet", mesh_to_tet4(mesh, [])[1])]


@lru_cache(maxsize=None)
def _face_columns(family: str, quadratic: bool, plane: bool = False) -> tuple[tuple[int, ...], ...]:
    """Local connectivity columns of each face: corners, then midsides between them.

    The faces of a *plane* element are its edges.
    """
    if plane:
        first = _CORNERS[family]
        return tuple((*pair, first + index) if quadratic else pair for index, pair in enumerate(_EDGES[family]))
    mids = {frozenset(pair): _CORNERS[family] + index for index, pair in enumerate(_EDGES[family])}
    columns = []
    for face in _FACES.get(family, (tuple(range(_CORNERS[family])),)):
        extra = tuple(mids[frozenset((a, b))] for a, b in zip(face, face[1:] + face[:1])) if quadratic else ()
        columns.append(tuple(face) + extra)
    return tuple(columns)


def face_triangles(family: str, cells: np.ndarray) -> np.ndarray:
    """Corner nodes of triangles that cover every face of the elements *cells*."""
    faces = [cells[:, columns] for columns in _face_columns(family, False)]
    return np.concatenate([face[:, [0, corner, corner + 1]] for face in faces for corner in range(1, face.shape[1] - 1)])


def exterior_faces(mesh: Any, selected: np.ndarray | None = None) -> list[ElementFaces]:
    """Faces on the outside of a solid mesh, edges on the outline of a 2D model, or the elements of a shell mesh.

    *selected* (a node mask) keeps only the faces whose corners are all selected.
    """
    points, section = np.asarray(mesh.p, dtype=float).T, plane_section(mesh)
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    offset = 0
    for family, cells in element_blocks(mesh):
        elements = np.arange(offset, offset + len(cells))
        offset += len(cells)
        if family == "line":
            continue
        quadratic = cells.shape[1] > _CORNERS[family]
        solid = family in _FACES or section is not None
        for number, columns in enumerate(_face_columns(family, quadratic, section is not None), start=1):
            nodes = cells[:, columns]
            corners = 2 if section else _FACE_CORNERS[len(columns)]
            rows = (np.arange(len(cells)) if selected is None
                    else np.flatnonzero(selected[nodes[:, :corners]].all(axis=1)))
            if rows.size:
                groups.append((nodes[rows], elements[rows], np.full(rows.size, number if solid else 0),
                               points[cells[rows]].mean(axis=1), solid))
    if not groups:
        return []
    # A solid face shared by two elements is inside the part.
    keys = np.full((sum(len(group[0]) for group in groups), 4), -1, dtype=int)
    start = 0
    for nodes, *_ in groups:
        corners = 2 if section else _FACE_CORNERS[nodes.shape[1]]
        keys[start:start + len(nodes), 4 - corners:] = np.sort(nodes[:, :corners], axis=1)
        start += len(nodes)
    # A pyramid is a wedge with one edge collapsed. Its quads with a repeated corner are triangles.
    repeated = (keys[:, 1:] == keys[:, :-1]) & (keys[:, 1:] >= 0)
    if repeated.any():
        keys[:, 1:][repeated] = -1
        keys.sort(axis=1)
    order = np.lexsort(keys.T)
    same = np.r_[False, np.all(keys[order[1:]] == keys[order[:-1]], axis=1), False]
    single = np.empty(len(keys), dtype=bool)
    single[order] = ~(same[1:] | same[:-1])
    merged: dict[int, list[tuple[np.ndarray, ...]]] = {}
    start = 0
    for nodes, elements, faces, inside, solid in groups:
        keep = single[start:start + len(nodes)] if solid else np.ones(len(nodes), dtype=bool)
        start += len(nodes)
        if keep.any():
            merged.setdefault(nodes.shape[1], []).append((nodes[keep], elements[keep], faces[keep], inside[keep]))
    return [ElementFaces(*(np.concatenate(parts) for parts in zip(*rows)), section) for rows in merged.values()]


def _cad_items(items: list[Any], kind: str) -> list[Any]:
    """The selection as native CAD faces or edges, or an empty list when it holds anything else."""
    return items if {getattr(item, "ShapeType", lambda: None)() for item in items} == {kind} else []


def _aligned_with_cad(group: ElementFaces, points: np.ndarray, faces: list[Any]) -> np.ndarray:
    """Mark element faces whose normal follows a selected CAD face within 45 degrees.

    The rim nodes of a bore also lie on its flat end; the normal tells the two apart.
    So it does for the shell elements that start at the end face of a solid meshed on
    its midsurface.
    """
    from cadquery import Vertex

    corners = points[group.nodes[:, :group.corner_count]]
    area = 0.5 * (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                  if group.corner_count == 3
                  else np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
    length = np.linalg.norm(area, axis=1)
    keep = np.zeros(len(corners), dtype=bool)
    for row in np.flatnonzero(length > 0.0):
        centre = corners[row].mean(axis=0)
        vertex = Vertex.makeVertex(*(float(v) for v in centre))
        owner = min(faces, key=lambda face: face.distance(vertex)) if len(faces) > 1 else faces[0]
        normal = cad_face_normal(owner, centre)
        keep[row] = abs(float(area[row] @ normal)) >= np.sqrt(0.5) * length[row]
    return keep


def selected_faces(
    mesh: Any, node_ids_1based: Any, geometries: Sequence[Any] | None = None,
) -> list[ElementFaces]:
    """Exterior element faces on the selection.

    Faces picked on the mesh are taken as they are. Otherwise a face belongs to
    the selection when all its corners do; native CAD faces also have to own it.
    """
    items = [item for item in geometries or [] if item is not None]
    if len(items) == 1 and isinstance(items[0], Mapping) and items[0].get("tet_faces") is not None:
        return [group for group, _ in faces_from_pairs(mesh, items[0]["tet_faces"])]
    points = np.asarray(mesh.p, dtype=float).T
    selected = np.zeros(len(points), dtype=bool)
    selected[np.asarray(node_ids_1based, dtype=int) - 1] = True
    owned = cad_facets_matching_geometries(mesh, items)
    keep_owned = None
    if owned is not None:
        keep_owned = set(map(tuple, np.sort(np.asarray(mesh.facets)[:, owned].T, axis=1).tolist()))
    cad_faces = _cad_items(items, "Face") if owned is None else []
    cad_edges = _cad_items(items, "Edge") if plane_section(mesh) is not None else []
    result = []
    for group in exterior_faces(mesh, selected):
        if keep_owned is not None:
            corners = np.sort(group.nodes[:, :group.corner_count], axis=1).tolist()
            keep = np.array([tuple(row) in keep_owned for row in corners], dtype=bool)
        elif cad_faces and group.section is None:
            keep = _aligned_with_cad(group, points, cad_faces)
        elif cad_edges:
            keep = np.array([any(_edge_follows_curve(edge, *points[ends]) for edge in cad_edges)
                             for ends in group.nodes[:, :2]], dtype=bool)
        else:
            keep = np.ones(len(group.nodes), dtype=bool)
        if keep.any():
            result.append(group.only(keep))
    return result


def face_pairs(mesh: Any, geometries: Sequence[Any]) -> list[tuple[int, int]]:
    """One-based CalculiX ``(element, face)`` numbers of the solid faces on a selection."""
    nodes = nodes_matching_geometries(mesh, geometries)
    return [(int(element) + 1, int(face)) for group in selected_faces(mesh, nodes + 1, geometries)
            for element, face in zip(group.elements, group.faces) if face > 0]


def faces_from_pairs(mesh: Any, pairs: Sequence[tuple[int, int]]) -> list[tuple[ElementFaces, np.ndarray]]:
    """Element faces of one-based ``(element, face)`` pairs, each with its rows in *pairs*."""
    points, section = np.asarray(mesh.p, dtype=float).T, plane_section(mesh)
    wanted = np.asarray(pairs, dtype=int).reshape(-1, 2)
    found = np.zeros(len(wanted), dtype=bool)
    merged: dict[int, list[tuple[np.ndarray, ...]]] = {}
    offset = 0
    for family, cells in element_blocks(mesh):
        local = wanted[:, 0] - 1 - offset
        offset += len(cells)
        if family not in _FACES and section is None:
            continue
        here = (local >= 0) & (local < len(cells))
        quadratic = cells.shape[1] > _CORNERS[family]
        for number, columns in enumerate(_face_columns(family, quadratic, section is not None), start=1):
            rows = np.flatnonzero(here & (wanted[:, 1] == number))
            if rows.size:
                chosen = cells[local[rows]]
                merged.setdefault(len(columns), []).append(
                    (chosen[:, columns], wanted[rows, 0] - 1, wanted[rows, 1], points[chosen].mean(axis=1), rows))
                found[rows] = True
    if not found.all():
        element, face = wanted[np.flatnonzero(~found)[0]]
        raise SolverBackendError(f"Element {element} has no face S{face}.")
    result = []
    for rows in merged.values():
        nodes, elements, faces, inside, index = (np.concatenate(parts) for parts in zip(*rows))
        result.append((ElementFaces(nodes, elements, faces, inside, section), index))
    return result


def reference_nodes(family: str, quadratic: bool) -> np.ndarray:
    """Local coordinates of an element's nodes: corners, then midside nodes."""
    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    base = square if family in ("quad", "hex") else np.vstack((np.zeros(3), np.eye(3))) if family == "tet" else triangle
    if family in ("hex", "wedge"):
        base = np.vstack([np.column_stack((base, np.full(len(base), level))) for level in (-1.0, 1.0)])
    if quadratic:
        base = np.vstack((base, [(base[a] + base[b]) / 2.0 for a, b in _EDGES[family]]))
    return base


def _monomials(family: str, quadratic: bool) -> np.ndarray:
    """Exponents of the polynomial space spanned by an element's shape functions."""
    order = 2 if quadratic else 1
    if family in ("quad", "hex"):
        terms = [term for term in product(range(order + 1), repeat=2 if family == "quad" else 3)
                 if sum(power == 2 for power in term) <= 1]
    elif family == "tet":
        terms = [term for term in product(range(order + 1), repeat=3) if sum(term) <= order]
    else:
        plane = [term for term in product(range(order + 1), repeat=2) if sum(term) <= order]
        terms = plane if family == "tri" else [
            (*term, height) for term in plane for height in range(order + 1) if height < 2 or sum(term) <= 1]
    return np.array(terms)


def shape_functions(family: str, quadratic: bool, sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape values ``(Q, n)`` and local gradients ``(Q, d, n)`` at local coordinates *sites*.

    The shape functions are the nodal basis of the element's polynomial space:
    one at their own node and zero at every other node.
    """
    powers = _monomials(family, quadratic)
    coefficients = np.linalg.inv(np.prod(reference_nodes(family, quadratic)[:, None] ** powers, axis=2))
    values = np.prod(sites[:, None] ** powers, axis=2) @ coefficients
    gradients = []
    for axis in range(powers.shape[1]):
        lowered = powers.copy()
        lowered[:, axis] = np.maximum(lowered[:, axis] - 1, 0)
        gradients.append((powers[:, axis] * np.prod(sites[:, None] ** lowered, axis=2)) @ coefficients)
    return values, np.stack(gradients, axis=1)


@lru_cache(maxsize=None)
def _shape_rule(family: str, quadratic: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shape values, local gradients and weights at the integration points of one element type."""
    line = list(zip(*np.polynomial.legendre.leggauss(3 if quadratic else 2)))
    if family in ("quad", "hex"):
        rule = [([x for x, _ in row], np.prod([w for _, w in row]))
                for row in product(line, repeat=2 if family == "quad" else 3)]
    else:
        from skfem.quadrature import get_quadrature_tri

        sites, weights = get_quadrature_tri(5)
        rule = [((x, y), w) for x, y, w in zip(*sites, weights)]
        if family == "wedge":
            rule = [((*site, z), w * wz) for site, w in rule for z, wz in line]
    values, gradients = shape_functions(family, quadratic, np.array([site for site, _ in rule], dtype=float))
    return values, gradients, np.array([weight for _, weight in rule])


def face_quadrature(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape values ``(Q, k)`` and weighted area vectors ``(F, Q, 3)`` of ``(F, k, 3)`` faces."""
    values, gradients, weights = _shape_rule(*_SURFACE_KINDS[xyz.shape[1]])
    tangents = np.einsum("qdk,fkc->fqdc", gradients, xyz - xyz[:, :1])
    return values, np.cross(tangents[:, :, 0], tangents[:, :, 1]) * weights[None, :, None]


def node_normals(xyz: np.ndarray) -> np.ndarray:
    """Unit normals ``(E, k, 3)`` of ``(E, k, 3)`` surface elements at their own nodes."""
    kind = _SURFACE_KINDS[xyz.shape[1]]
    _values, gradients = shape_functions(*kind, reference_nodes(*kind))
    tangents = np.einsum("qdk,fkc->fqdc", gradients, xyz)
    normals = np.cross(tangents[:, :, 0], tangents[:, :, 1])
    return normals / np.maximum(np.linalg.norm(normals, axis=2), 1e-30)[:, :, None]


def inward_quadrature(group: ElementFaces, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape values and area vectors that point into the element behind each solid face."""
    values, vectors = group.quadrature(points)
    inward = group.inside - points[group.nodes].mean(axis=1)
    outward = np.einsum("fc,fc->f", vectors.sum(axis=1), inward) < 0.0
    vectors[outward] *= -1.0
    return values, vectors


def surface_weights(
    mesh: Any, node_ids_1based: Any, geometries: Sequence[Any] | None = None,
) -> dict[int, float]:
    """Integral of each node's shape function over the selected faces, by zero-based node.

    The weights add up to the selected area. A flat quadratic triangle gives
    zero to its corners and a third of its area to each midside node.
    """
    points = np.asarray(mesh.p, dtype=float).T
    totals = np.zeros(len(points))
    for group in selected_faces(mesh, node_ids_1based, geometries):
        values, vectors = group.quadrature(points)
        areas = np.linalg.norm(vectors, axis=2)
        local = areas @ values
        local[np.abs(local) < 1e-14 * areas.sum(axis=1, keepdims=True)] = 0.0
        np.add.at(totals, group.nodes, local)
    return {int(node): float(totals[node]) for node in np.flatnonzero(totals)}


def surface_node_normals(
    mesh: Any, node_ids_1based: Any, geometries: Sequence[Any] | None = None,
) -> dict[int, np.ndarray]:
    """Outward unit normal at each node of the selected faces, by zero-based node.

    Every selected face adds its area vector to its nodes, so a curved face is
    followed. A shell has no inside; its normals point away from the mesh center.
    """
    points = np.asarray(mesh.p, dtype=float).T
    shell = hasattr(mesh, "shell_thickness")
    sums = np.zeros_like(points)
    for group in selected_faces(mesh, node_ids_1based, geometries):
        if shell:
            group = replace(group, inside=np.broadcast_to(points.mean(axis=0), (len(group.nodes), 3)))
        _, vectors = inward_quadrature(group, points)
        np.add.at(sums, group.nodes, -vectors.sum(axis=1)[:, None])
    lengths = np.linalg.norm(sums, axis=1)
    return {int(node): sums[node] / lengths[node] for node in np.flatnonzero(lengths > 1e-30)}


def _edge_follows_curve(edge: Any, first: np.ndarray, second: np.ndarray) -> bool:
    """Whether the chord between two nodes runs along a CAD edge, not across it."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.gp import gp_Pnt, gp_Vec

    curve = BRep_Tool.Curve_s(edge.wrapped, 0.0, 1.0)
    projection = GeomAPI_ProjectPointOnCurve(gp_Pnt(*(float(v) for v in (first + second) / 2.0)), curve)
    if not projection.NbPoints():
        return False
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1(projection.LowerDistanceParameter(), point, tangent)
    direction = np.array([tangent.X(), tangent.Y(), tangent.Z()])
    chord = second - first
    scale = float(np.linalg.norm(direction) * np.linalg.norm(chord))
    return scale > 0.0 and abs(float(direction @ chord)) >= np.sqrt(0.5) * scale


def _edge_lies_in_face(face: Any, first: np.ndarray, second: np.ndarray) -> bool:
    """Whether the chord between two nodes runs along a CAD face, not away from it."""
    chord = second - first
    return abs(float(cad_face_normal(face, (first + second) / 2.0) @ chord)) <= np.sqrt(0.5) * np.linalg.norm(chord)


def _element_sides(mesh: Any) -> np.ndarray:
    """The lower corner node, the higher one and the midside node (-1 without one) of every element side."""
    rows = []
    for family, cells in element_blocks(mesh):
        quadratic = cells.shape[1] > _CORNERS[family]
        for index, (a, b) in enumerate(_EDGES[family]):
            mid = cells[:, _CORNERS[family] + index] if quadratic else np.full(len(cells), -1)
            rows.append(np.column_stack((np.minimum(cells[:, a], cells[:, b]),
                                         np.maximum(cells[:, a], cells[:, b]), mid)))
    return np.concatenate(rows)


def midside_nodes(mesh: Any, cells: np.ndarray) -> np.ndarray:
    """The midside nodes on the sides of *cells*, triangles or edges of corner nodes; none for linear elements."""
    sides = _element_sides(mesh)
    sides = sides[sides[:, 2] >= 0]
    wanted = np.sort(np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    count = np.asarray(mesh.p).shape[1]
    return np.unique(sides[np.isin(sides[:, 0] * count + sides[:, 1], wanted[:, 0] * count + wanted[:, 1]), 2])


def edge_weights(mesh: Any, node_ids_1based: Any, geometries: Sequence[Any] | None = None) -> dict[int, float]:
    """Integral of each node's shape function along the selected element edges.

    A linear edge gives each end half its length; a quadratic one gives a sixth
    to each end and two thirds to its midside node. A selection on the solid
    behind a midsurface reaches half a wall thickness, so on a shell its outline
    comes before the edges between two elements.
    """
    points = np.asarray(mesh.p, dtype=float).T
    segments, usage = np.unique(_element_sides(mesh), axis=0, return_counts=True)
    along = {"Edge": _edge_follows_curve, "Face": _edge_lies_in_face}
    cad_items = [(item, along[item.ShapeType()]) for item in geometries or []
                 if getattr(item, "ShapeType", lambda: None)() in along]
    chosen = np.zeros(len(segments), dtype=bool)
    for item, runs_along in cad_items or [(None, None)]:
        ids = (np.asarray(node_ids_1based, dtype=int) - 1 if item is None
               else nodes_matching_geometries(mesh, [item]))
        selected = np.zeros(len(points) + 1, dtype=bool)
        selected[ids] = True
        selected[-1] = True  # stands for "no midside node"
        candidates = np.flatnonzero(selected[segments].all(axis=1))
        if item is not None:
            candidates = np.array([row for row in candidates
                                   if runs_along(item, points[segments[row, 0]], points[segments[row, 1]])], dtype=int)
            if hasattr(mesh, "shell_thickness") and np.any(usage[candidates] != 2):
                candidates = candidates[usage[candidates] != 2]
        chosen[candidates] = True
    totals = np.zeros(len(points))
    for a, b, mid in segments[chosen]:
        if mid < 0:
            length = float(np.linalg.norm(points[b] - points[a]))
            totals[[a, b]] += length / 2.0
            continue
        # Three-point Gauss rule on the curved edge.
        sites, weights = np.polynomial.legendre.leggauss(3)
        values = np.column_stack((sites * (sites - 1) / 2, sites * (sites + 1) / 2, 1 - sites**2))
        slopes = np.column_stack((sites - 0.5, sites + 0.5, -2 * sites))
        nodes = np.array([a, b, mid])
        speed = np.linalg.norm(slopes @ points[nodes], axis=1)
        totals[nodes] += (weights * speed) @ values
    return {int(node): float(totals[node]) for node in np.flatnonzero(totals)}


def load_shares(
    mesh: Any,
    node_ids_1based: Any,
    geometries: Sequence[Any] | None,
    label: str,
    *,
    entity: str | None = None,
    warnings: list[str] | None = None,
) -> dict[int, float]:
    """Share of a load that each node carries; the shares add up to one.

    A face selection is integrated over its element faces, an edge selection
    along its element edges, and picked points share the load equally. The end
    face of a solid meshed on its midsurface is the edge of that shell. A
    coordinate condition or node list is read as the largest of these that its
    nodes cover completely; *warnings* says so when that is not a face.
    """
    ids = np.unique(np.asarray(node_ids_1based, dtype=int).reshape(-1))
    if not ids.size:
        raise SolverBackendError(f"{label} matched no mesh nodes. Review its selection.")
    items = [item for item in geometries or [] if item is not None]
    kinds = {str(getattr(item, "ShapeType", lambda: "")() or "") for item in items} - {""}
    if not kinds and entity and items:
        kinds = {str(entity).title()}
    kinds = {"Edge" if kind == "Wire" else kind for kind in kinds}
    if len(kinds) > 1:
        raise SolverBackendError(
            f"{label} mixes {' and '.join(sorted(kind.lower() for kind in kinds))} selections. "
            "Make one load for each kind.")
    kind = kinds.pop() if kinds else ""
    weights: dict[int, float] = {}
    if kind not in ("Edge", "Vertex") or (kind == "Edge" and plane_section(mesh) is not None):
        weights = surface_weights(mesh, ids, items)
    if (kind == "Edge" and not weights) or (not weights and (not kind or (kind == "Face" and hasattr(mesh, "shell_thickness")))):
        weights = edge_weights(mesh, ids, items)
        if weights and not kind and warnings is not None:
            warnings.append(f"{label}: the selected nodes cover element edges but no whole element face; "
                            "the load acts along those edges.")
    total = sum(weights.values())
    if total > 1e-16:
        return {node: weight / total for node, weight in sorted(weights.items())}
    if kind and kind != "Vertex":
        what = "edge" if kind == "Edge" else "face"
        raise SolverBackendError(
            f"{label}: no element {what} of the mesh lies wholly on the selected {kind.lower()}s. "
            f"Use a smaller element size there, or select the {kind.lower()}s again.")
    if not kind and ids.size > 1 and warnings is not None:
        warnings.append(f"{label}: the {ids.size} selected nodes cover no whole element face or edge; "
                        "each carries an equal point load.")
    return {int(node) - 1: 1.0 / ids.size for node in ids}


def _sheet_volumes(mesh: Any, xyz: np.ndarray, thickness: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Shape values ``(Q, k)`` and the volume ``(E, Q)`` at the integration points of shells or 2D elements."""
    values, vectors = face_quadrature(xyz)
    areas = np.linalg.norm(vectors, axis=2)
    section = plane_section(mesh)
    if section is not None:
        return values, areas * section.depth(xyz[:, :, 0] @ values.T)
    return values, areas * float(thickness or mesh.shell_thickness)


def nodal_volumes(mesh: Any, points: np.ndarray | None = None) -> np.ndarray:
    """Integral of each node's shape function over the solid elements of a mesh."""
    from .tet10_geometry import tet_nodal_volume_weights

    xyz = np.asarray(mesh.p, dtype=float).T if points is None else np.asarray(points, dtype=float)
    totals = np.zeros(len(xyz))
    for family, cells in element_blocks(mesh):
        if family == "tet":
            totals += tet_nodal_volume_weights(xyz, cells)
        elif family in ("hex", "wedge"):
            values, gradients, weights = _shape_rule(family, cells.shape[1] > _CORNERS[family])
            for start in range(0, len(cells), 4096):
                batch = cells[start:start + 4096]
                corners = xyz[batch] - xyz[batch[:, :1]]
                jacobian = np.abs(np.linalg.det(np.einsum("qdk,ekc->eqdc", gradients, corners)))
                np.add.at(totals, batch, (jacobian * weights) @ values)
        else:
            values, amounts = _sheet_volumes(mesh, xyz[cells])
            np.add.at(totals, cells, amounts @ values)
    return totals


def nodal_integral(mesh: Any, field: np.ndarray, section: float | None = None) -> np.ndarray:
    """Integral of each node's shape function times a nodal vector *field* over the volume of a mesh.

    Solids use the integration points at which CalculiX takes body loads.
    *section* is the thickness of a shell or the cross-section area of a beam; a 2D model has its own.
    """
    from .tet10_geometry import tet_body_rule

    xyz, field = np.asarray(mesh.p, dtype=float).T, np.asarray(field, dtype=float)
    totals = np.zeros_like(field)
    for family, cells in element_blocks(mesh):
        quadratic = cells.shape[1] > _CORNERS[family]
        if family == "line":
            share = np.array([[4, -1, 2], [-1, 4, 2], [2, 2, 16]]) / 30.0 if quadratic else (np.eye(2) + 1.0) / 6.0
            lengths = np.linalg.norm(xyz[cells[:, 1]] - xyz[cells[:, 0]], axis=1)
            np.add.at(totals, cells, np.einsum("e,ij,ejc->eic", section * lengths, share, field[cells]))
            continue
        if family in ("tri", "quad"):
            values, amounts = _sheet_volumes(mesh, xyz[cells], section)
        else:
            values, gradients, weights = (
                tet_body_rule(quadratic) if family == "tet" else _shape_rule(family, quadratic))
            jacobian = np.einsum("qdk,ekc->eqdc", gradients, xyz[cells] - xyz[cells[:, :1]])
            amounts = np.abs(np.linalg.det(jacobian)) * weights
        np.add.at(totals, cells, np.einsum("eq,qi,qj,ejc->eic", amounts, values, values, field[cells], optimize=True))
    return totals


def element_volumes(mesh: Any) -> np.ndarray:
    """Volume of every solid element, or area times thickness of a shell or plane element."""
    from .tet10_geometry import tet10_volumes

    xyz = np.asarray(mesh.p, dtype=float).T
    volumes = []
    for family, cells in element_blocks(mesh):
        if family == "tet" and cells.shape[1] == 10:
            volumes.append(tet10_volumes(xyz, cells))
        elif family == "tet":
            corners = xyz[cells]
            volumes.append(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0)
        elif family in ("hex", "wedge"):
            _, gradients, weights = _shape_rule(family, cells.shape[1] > _CORNERS[family])
            corners = xyz[cells] - xyz[cells[:, :1]]
            volumes.append(np.abs(np.linalg.det(np.einsum("qdk,ekc->eqdc", gradients, corners))) @ weights)
        else:
            volumes.append(_sheet_volumes(mesh, xyz[cells])[1].sum(axis=1))
    return np.concatenate(volumes)


def pressure_nodal_forces(
    mesh: Any,
    pairs: Sequence[tuple[int, int]],
    pressure: float | np.ndarray,
    points: np.ndarray | None = None,
) -> np.ndarray:
    """Consistent ``(N, 3)`` nodal forces of a pressure that pushes on solid faces.

    *pressure* is one value or one per ``(element, face)`` pair; *points* are
    deformed node coordinates for a load that follows the surface.
    """
    xyz = np.asarray(mesh.p, dtype=float).T if points is None else np.asarray(points, dtype=float)
    values = np.broadcast_to(np.asarray(pressure, dtype=float), (len(pairs),))
    forces = np.zeros((len(xyz), 3))
    for group, rows in faces_from_pairs(mesh, pairs):
        if points is not None:
            group = replace(group, inside=_element_centres(mesh, xyz, group.elements))
        shapes, vectors = inward_quadrature(group, xyz)
        np.add.at(forces, group.nodes, np.einsum("fqc,qk,f->fkc", vectors, shapes, values[rows]))
    return forces


def means_over_faces(
    mesh: Any, pairs: Sequence[tuple[int, int]], values_at: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Mean of a function of the position over each one-based ``(element, face)`` pair."""
    points = np.asarray(mesh.p, dtype=float).T
    means = np.zeros(len(pairs))
    for group, rows in faces_from_pairs(mesh, pairs):
        shapes, vectors = group.quadrature(points)
        areas = np.linalg.norm(vectors, axis=2)
        sites = np.einsum("qk,fkc->fqc", shapes, points[group.nodes])
        samples = np.asarray(values_at(sites.reshape(-1, 3)), dtype=float).reshape(areas.shape)
        means[rows] = (samples * areas).sum(axis=1) / areas.sum(axis=1)
    return means


def _element_centres(mesh: Any, points: np.ndarray, elements: np.ndarray) -> np.ndarray:
    centres = np.zeros((len(elements), 3))
    offset = 0
    for _, cells in element_blocks(mesh):
        here = (elements >= offset) & (elements < offset + len(cells))
        centres[here] = points[cells[elements[here] - offset]].mean(axis=1)
        offset += len(cells)
    return centres
