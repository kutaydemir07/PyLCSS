# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Tell a converged peak from one that grows for as long as the mesh is refined."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.element_faces import element_blocks, exterior_faces

# Turn of the surface at an edge that counts as sharp. Quadratic faces follow
# the CAD surface to within a few degrees; linear ones turn by the full angle
# that one element covers on a fillet or a hole.
_SHARP_TURN_QUADRATIC = 30.0
_SHARP_TURN_LINEAR = 60.0
# A held face next to a free one has an unbounded elastic stress above about 60 degrees of
# material: sin(angle)**2 = (kappa + 1) / 4 with kappa = 3 - 4 nu (Williams 1952, J. Appl. Mech. 19).
_CLAMPED_ANGLE = 75.0


@dataclass(frozen=True)
class SurfaceEdge:
    """An edge where two surface faces of the mesh meet."""

    angle: float  # Degrees of material between the faces: 180 on a flat face, 90 at the edge of a box.
    follows_cad: bool  # Whether both faces follow a round surface.
    corners: tuple[np.ndarray, np.ndarray]  # Corner nodes of the two faces.

    @property
    def sharp_turn(self) -> float:
        return _SHARP_TURN_QUADRATIC if self.follows_cad else _SHARP_TURN_LINEAR


def _near_corners(mesh: Any, node: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Masks of the element corners within two elements of *node*, and of all corners of their elements.

    Nodal stresses are extrapolated and can peak on the first or second node off the edge.
    """
    points = np.asarray(mesh.p, dtype=float).T
    if points.shape[1] != 3:
        return None
    corners = [cells[:, :{"tet": 4, "hex": 8, "wedge": 6}[family]]
               for family, cells in element_blocks(mesh) if family in {"tet", "hex", "wedge"}]
    blocks = [cells for family, cells in element_blocks(mesh) if family in {"tet", "hex", "wedge"}]
    if not blocks:
        return None
    vertex = np.zeros(len(points), dtype=bool)
    around = np.zeros(len(points), dtype=bool)
    for cells, ends in zip(blocks, corners):
        vertex[ends] = True
        around[ends[(cells == node).any(axis=1)]] = True
    distance = np.linalg.norm(points - points[node], axis=1)
    around[node] = False
    reach = 2.0 * float(distance[around].mean()) if around.any() else 0.0
    near = vertex & (around | (distance <= reach))
    near[node] = vertex[node]
    neighbours = np.zeros(len(points), dtype=bool)
    for ends in corners:
        neighbours[ends[near[ends].any(axis=1)]] = True
    return near, neighbours


def _surface_near(mesh: Any, node: int) -> tuple[np.ndarray, list[SurfaceEdge]]:
    """Corner nodes within two elements of *node*, and the edges of the surface between them."""
    masks = _near_corners(mesh, node)
    if masks is None:
        return np.zeros(0, dtype=int), []
    near, neighbours = masks
    points = np.asarray(mesh.p, dtype=float).T
    sides: dict[tuple[int, int], list] = {}
    for group in exterior_faces(mesh, neighbours):
        count = group.corner_count
        quadratic = group.nodes.shape[1] > count
        for face, centre in zip(group.nodes, group.inside):
            around, middles = face[:count], face[count:]
            for side in np.flatnonzero(near[around] & near[np.roll(around, -1)]):
                order = np.roll(np.arange(count), -side)
                xyz = points[around[order]]
                bend = None  # Linear faces have none.
                if quadratic:
                    # In-plane derivative of the quadratic face at the middle of its first side.
                    mid = points[middles[order]]
                    bend = bool(np.abs(mid - 0.5 * (xyz + np.roll(xyz, -1, axis=0))).max() > 1e-3 * np.ptp(xyz, axis=0).max())
                    inward = (
                        2.0 * (mid[1] + mid[2] - mid[0]) - xyz[0] - xyz[2] if count == 3
                        else mid[1] + mid[3] + 0.5 * (mid[2] - mid[0]) - 0.5 * xyz.sum(axis=0)
                    )
                else:
                    inward = xyz[2:].mean(axis=0) - xyz[:2].mean(axis=0)
                along = xyz[1] - xyz[0]
                normal = np.cross(along, inward)
                if normal @ (xyz.mean(axis=0) - centre) < 0.0:
                    normal = -normal
                inward = np.cross(np.cross(along, inward), along)
                lengths = np.linalg.norm(inward), np.linalg.norm(normal)
                if min(lengths) > 0.0:
                    ends = tuple(sorted(around[order[:2]].tolist()))
                    sides.setdefault(ends, []).append((inward / lengths[0], normal / lengths[1], bend, around))
    edges = []
    for pair in sides.values():
        if len(pair) != 2:
            continue
        (inward, normal, bend, first), (other, _normal, other_bend, second) = pair
        between = float(np.degrees(np.arccos(np.clip(inward @ other, -1.0, 1.0))))
        # A straight face beside a bent one is a folded element that the mesher straightened on a round surface.
        edges.append(SurfaceEdge(
            360.0 - between if other @ normal > 0.0 else between, bend is not None and bend == other_bend,
            (first, second)))
    return np.flatnonzero(near), edges


def _ends_a_support(edge: SurfaceEdge, held: np.ndarray, sliding: np.ndarray) -> bool:
    """Whether a support ends at *edge* so that the elastic stress has no limit there.

    *held* are the nodes of the supported faces, *sliding* those that move freely
    along their face. A face that slides is a mirror: the material behind it doubles
    the angle, so a symmetry plane that covers a whole face leaves no edge.
    """
    kinds = {
        "free" if not held[corners].all() else "sliding" if sliding[corners].any() else "fixed"
        for corners in edge.corners
    }
    if kinds == {"fixed", "free"}:
        return edge.angle > _CLAMPED_ANGLE
    return "sliding" in kinds and len(kinds) == 2 and 2.0 * edge.angle > 180.0 + edge.sharp_turn


def singular_peak(data: dict[str, Any]) -> dict[str, Any] | None:
    """Why the maximum stress of a result has no limit under refinement, or ``None``.

    ``{"site": "support"}`` at the edge of a rigid support, ``{"site": "inner edge",
    "angle_deg": 270.0}`` at a sharp inner edge. Shells and beams are left out: the
    corners of their drawn sections are not part of the model.
    """
    stress, mesh = data.get("stress"), data.get("mesh")
    if (stress is None or mesh is None or data.get("stress_location") == "expanded_section"
            or float(data.get("peak_plastic_strain") or 0.0) > 0.0):
        return None
    values = np.asarray(stress, dtype=float).reshape(-1)
    if values.size != np.shape(mesh.p)[1] or not np.isfinite(values).any() or not np.nanmax(values) > 0.0:
        return None
    near, edges = _surface_near(mesh, int(np.nanargmax(values)))
    if not near.size:
        return None
    support_nodes = data.get("support_nodes") or {}
    held, sliding, lines = np.zeros((3, values.size), dtype=bool)
    for mask, kind in ((held, "faces"), (sliding, "sliding"), (lines, "lines")):
        mask[np.asarray(support_nodes.get(kind, ()), dtype=int)] = True
    if lines[near].any() or any(_ends_a_support(edge, held, sliding) for edge in edges):
        return {"site": "support"}
    angle = max((edge.angle for edge in edges if edge.angle > 180.0 + edge.sharp_turn), default=None)
    return None if angle is None else {"site": "inner edge", "angle_deg": angle}


def far_from_singular_places(analysis: Mapping[str, Any], from_supports: float, from_edges: float) -> np.ndarray:
    """The nodes that are farther than these distances in mm from the supports and from sharp inner edges.

    The elastic stress has no limit at both places. A distance in mm leaves out the same region in every mesh,
    so the stress that remains converges. The tetrahedra need straight edges inside the mesh.

    The mesh shows an inner edge only where it turns more than a coarse mesh does at a fillet. The *analysis* can have
    those of the CAD body in addition, as pieces [piece, end, xyz].
    """
    from scipy.spatial import cKDTree

    mesh = analysis["mesh"]
    nodes, points = np.asarray(getattr(mesh, "doflocs", mesh.p), dtype=float).T, np.asarray(mesh.p, dtype=float).T
    supports = analysis.get("support_nodes") or {}
    held = np.zeros(len(nodes), dtype=bool)
    held[np.asarray(supports.get("faces", ()), dtype=int)] = True
    held[np.asarray(supports.get("sliding", ()), dtype=int)] = False
    held[np.asarray(supports.get("lines", ()), dtype=int)] = True
    faces = np.asarray(mesh.facets)[:3, mesh.boundary_facets()].T
    inner_edges = points[_sharp_inner_edges(mesh, points)]
    if analysis.get("sharp_inner_edges") is not None:
        inner_edges = np.concatenate([inner_edges, analysis["sharp_inner_edges"]])
    places = ((np.concatenate([nodes[held], _points_on(points[faces[held[faces].all(axis=1)]], 0.5 * from_supports)]),
               from_supports),
              (_points_on(inner_edges, 0.5 * from_edges), from_edges))
    far = np.ones(len(nodes), dtype=bool)
    for there, distance in places:
        if len(there):
            far &= np.isinf(cKDTree(there).query(nodes, distance_upper_bound=distance)[0])
    return far


def _points_on(corners: np.ndarray, spacing: float) -> np.ndarray:
    """Points on edges or triangles, given by their corners, that are no farther apart than *spacing*."""
    if not len(corners):
        return np.empty((0, 3))
    longest = float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max())
    steps = max(1, int(np.ceil(longest / spacing)))
    shares = np.array([share for share in np.ndindex(*(steps + 1,) * corners.shape[1]) if sum(share) == steps]) / steps
    return np.einsum("sc,ncx->nsx", shares, corners).reshape(-1, 3)


def _sharp_inner_edges(mesh: Any, points: np.ndarray, turn: float = _SHARP_TURN_LINEAR) -> np.ndarray:
    """The corner nodes of the inner edges at which the surface of the tetrahedra turns by more than *turn* degrees."""
    tetrahedra = np.asarray(mesh.t)[:4].T
    outside = mesh.boundary_facets()
    faces = np.asarray(mesh.facets)[:3, outside].T
    inside = points[tetrahedra[np.asarray(mesh.f2t)[0, outside]]].mean(axis=1)
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    middles = corners.mean(axis=1)
    normals[np.einsum("ij,ij->i", normals, middles - inside) < 0.0] *= -1.0
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owners = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owners = edges[order], owners[order]
    pairs = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    first, second = owners[pairs], owners[pairs + 1]
    turned = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", normals[first], normals[second]), -1.0, 1.0)))
    # At an inner edge, the middle of the one face lies on the outer side of the other.
    inner = np.einsum("ij,ij->i", normals[first], middles[second] - middles[first]) > 0.0
    return edges[pairs[inner & (turned > turn)]]
