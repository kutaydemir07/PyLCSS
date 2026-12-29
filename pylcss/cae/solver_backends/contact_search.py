# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Find the faces of two solid parts, or of one part, that touch."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from pylcss.cae.solver_backends.element_faces import ElementFaces, exterior_faces, faces_from_pairs

Faces = list[tuple[int, int]]  # Zero-based element and one-based CalculiX face of each.

_COSINE_OF_OPPOSED_FACES = -math.cos(math.radians(60.0))  # the normals of two faces that touch
# Triangles of a face by its number of nodes: between the corners, and through the midside nodes.
_FLAT_TRIANGLES = {3: ((0, 1, 2),), 6: ((0, 1, 2),), 4: ((0, 1, 2), (0, 2, 3)), 8: ((0, 1, 2), (0, 2, 3))}
_CURVED_TRIANGLES = {
    **_FLAT_TRIANGLES,
    6: ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
    8: ((0, 4, 7), (4, 1, 5), (5, 2, 6), (7, 6, 3), (4, 5, 6), (4, 6, 7)),
}


class _Triangles(NamedTuple):
    """The faces of a part as triangles."""

    nodes: np.ndarray  # (T, 3)
    faces: np.ndarray  # (T,) row of the face that each belongs to
    corners: np.ndarray  # (T, 3, 3) places
    normals: np.ndarray  # (T, 3), outward

    def surface(self) -> Any:
        import trimesh

        return trimesh.Trimesh(
            vertices=self.corners.reshape(-1, 3), faces=np.arange(3 * len(self.corners)).reshape(-1, 3), process=False)

    def samples(self) -> np.ndarray:
        """``(T, 4, 3)`` points inside: the center, and the corners a quarter of the way towards it.

        A side face that only shares an edge with the contact plane has none of them close to it.
        """
        centers = self.corners.mean(axis=1, keepdims=True)
        return np.concatenate([centers, 0.75 * self.corners + 0.25 * centers], axis=1)


def _groups(mesh: Any, faces: Faces) -> list[tuple[ElementFaces, np.ndarray]]:
    return faces_from_pairs(mesh, np.asarray(faces, dtype=int) + (1, 0))


def _triangles(mesh: Any, faces: Faces, pattern: dict[int, tuple] = _FLAT_TRIANGLES) -> _Triangles:
    points = np.asarray(mesh.p, dtype=float).T
    nodes, rows, inside = [], [], []
    for group, index in _groups(mesh, faces):
        for columns in pattern[group.nodes.shape[1]]:
            nodes.append(group.nodes[:, columns])
            rows.append(index)
            inside.append(group.inside)
    nodes, rows, inside = np.concatenate(nodes), np.concatenate(rows), np.concatenate(inside)
    corners = points[nodes]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals[np.einsum("ij,ij->i", normals, inside - corners[:, 0]) > 0.0] *= -1.0
    return _Triangles(nodes, rows, corners, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30))


def outer_faces(mesh: Any) -> Faces:
    """The faces on the outside of a part."""
    return [
        (int(element), int(face)) for group in exterior_faces(mesh) for element, face in zip(group.elements, group.faces)]


def faces_near_box(mesh: Any, faces: Faces, other_min: np.ndarray, other_max: np.ndarray, margin: float) -> Faces:
    """The faces whose bounding box lies within *margin* of the box of another part."""
    if not faces:
        return []
    points = np.asarray(mesh.p, dtype=float).T
    near = np.zeros(len(faces), dtype=bool)
    for group, index in _groups(mesh, faces):
        corners = points[group.nodes[:, :group.corner_count]]
        near[index] = np.all((corners.max(axis=1) >= other_min - margin)
                             & (corners.min(axis=1) <= other_max + margin), axis=1)
    return [face for face, kept in zip(faces, near) if kept]


def matching_contact_faces(first: Any, faces_a: Faces, second: Any, faces_b: Faces) -> tuple[Faces, Faces] | None:
    """Find shared CAD facets before the proximity search can pick up edge neighbors."""
    group = getattr(first, "contact_mesh_group", None)
    if group is None or group is not getattr(second, "contact_mesh_group", None):
        return None

    def by_corners(mesh: Any, faces: Faces) -> dict[tuple, tuple[int, int]]:
        points = np.asarray(mesh.p, dtype=float).T
        # The two local node tables are copies of one mesh. No tolerance or
        # rounding here: a real clearance must never be treated as coincidence.
        return {
            tuple(sorted(map(tuple, corners))): faces[row]
            for group, index in _groups(mesh, faces)
            for corners, row in zip(points[group.nodes[:, :group.corner_count]], index)}

    a, b = by_corners(first, faces_a), by_corners(second, faces_b)
    shared = [key for key in a if key in b]
    return ([a[key] for key in shared], [b[key] for key in shared]) if shared else None


def include_contact_gaps(
    first: Any, faces_a: Faces, second: Any, faces_b: Faces, matched: tuple[Faces, Faces], tolerance: float,
) -> tuple[Faces, Faces]:
    """Keep other close faces of two parts that already touch somewhere."""
    shared_a, shared_b = matched
    used_a, used_b = set(shared_a), set(shared_b)
    rest_a = [f for f in faces_a if f not in used_a]
    rest_b = [f for f in faces_b if f not in used_b]
    # Search only between unmatched patches. Comparing the remaining faces
    # against the shared patch would also pick up its coplanar neighbors.
    near_a = filter_opposing_contact_faces(first, rest_a, second, rest_b, tolerance)
    if near_a:
        near_b = filter_opposing_contact_faces(second, rest_b, first, near_a, tolerance)
        if near_b:
            return shared_a + near_a, shared_b + near_b
    return matched


def filter_opposing_contact_faces(
    source: Any, source_faces: Faces, target: Any, target_faces: Faces, tolerance: float,
) -> Faces:
    """The faces of *source* whose inside lies within *tolerance* of an opposed face of *target*."""
    import trimesh

    if not source_faces or not target_faces:
        return []
    own, other = _triangles(source, source_faces), _triangles(target, target_faces)
    samples = own.samples()
    _closest, distance, hit = trimesh.proximity.closest_point(other.surface(), samples.reshape(-1, 3))
    opposed = np.einsum("ij,ikj->ik", own.normals, other.normals[hit.reshape(samples.shape[:2])])
    touches = (distance.reshape(opposed.shape) <= tolerance + 1e-6) & (opposed <= _COSINE_OF_OPPOSED_FACES)
    kept = np.zeros(len(source_faces), dtype=bool)
    kept[own.faces[touches.any(axis=1)]] = True
    return [face for face, keep in zip(source_faces, kept) if keep]


def self_contact_sides(mesh: Any, faces: Faces, tolerance: float) -> tuple[list[tuple[Faces, Faces]], int]:
    """Split the facing surfaces of one part into ``(master, slave)`` face lists.

    CalculiX does not resolve a contact pair that names one surface twice: the
    penalty formulations diverge and mortar contact converges without seeing
    the contact. Each gap no wider than *tolerance* therefore becomes a pair
    of separate surfaces. Two faces face each other when their outward normals
    oppose and the gap lies outside the material, which rules out the two
    sides of a thin wall. Also returns the number of faces left out because
    their gap has no two distinct sides, as inside a closed bore.
    """
    if not faces:
        return [], 0
    triangles = _triangles(mesh, faces)
    links = _links(triangles, _facing_triangles(triangles, tolerance))
    regions, left_out, side = [], 0, {}
    for start in sorted(links):
        if start in side:
            continue
        side[start] = 0
        region, stack, consistent = [], [start], True
        while stack:
            triangle = stack.pop()
            region.append(triangle)
            for other, flip in links[triangle]:
                if other not in side:
                    side[other] = side[triangle] ^ flip
                    stack.append(other)
                elif side[other] != side[triangle] ^ flip:
                    consistent = False
        members = np.asarray(region)
        if not consistent:
            left_out += len(np.unique(triangles.faces[members]))
            continue
        # The coarser side is the master; a node may lie on one side only.
        sides = np.asarray([side[triangle] for triangle in region])
        slave, master = sorted(
            (np.unique(triangles.faces[members[sides == value]]) for value in (0, 1)), key=len, reverse=True)
        slave_nodes = triangles.nodes[np.isin(triangles.faces, slave)]
        shared = triangles.faces[np.isin(triangles.nodes, slave_nodes).any(axis=1)]
        master = np.setdiff1d(master, shared)
        if master.size:
            regions.append(([faces[row] for row in master], [faces[row] for row in slave]))
    return regions, left_out


def _facing_triangles(triangles: _Triangles, tolerance: float) -> set[tuple[int, int]]:
    """Pairs of triangles that lie opposite each other across a gap."""
    import trimesh

    nodes, _faces, corners, normals = triangles
    tree = trimesh.triangles.bounds_tree(corners)
    boxes = np.concatenate([corners.min(axis=1) - tolerance, corners.max(axis=1) + tolerance], axis=1)
    first, second = [], []
    for index, box in enumerate(boxes):
        near = np.fromiter(tree.intersection(box), dtype=int)
        near = near[normals[near] @ normals[index] <= _COSINE_OF_OPPOSED_FACES]
        near = near[~np.isin(nodes[near], nodes[index]).any(axis=1)]
        first.append(np.full(near.size, index, dtype=int))
        second.append(near)
    source, target = np.concatenate(first), np.concatenate(second)
    facing: set[tuple[int, int]] = set()
    if not source.size:
        return facing
    samples = triangles.samples()
    for number in range(samples.shape[1]):
        places = samples[source, number]
        offset = trimesh.triangles.closest_point(corners[target], places) - places
        distance = np.linalg.norm(offset, axis=1)
        outward = np.einsum("ij,ij->i", offset, normals[source]) >= -1e-6
        valid = np.flatnonzero(outward & (distance <= tolerance + 1e-6))
        valid = valid[np.lexsort((distance[valid], source[valid]))]
        _, nearest = np.unique(source[valid], return_index=True)
        facing.update(zip(source[valid[nearest]].tolist(), target[valid[nearest]].tolist()))
    return facing


def _links(triangles: _Triangles, facing: set[tuple[int, int]]) -> dict[int, list[tuple[int, int]]]:
    """Neighbors of each triangle: 1 for one on the opposite side, 0 for a smooth one on the same side."""
    links: dict[int, list[tuple[int, int]]] = {triangle: [] for pair in facing for triangle in pair}
    for a, b in facing:
        links[a].append((b, 1))
        links[b].append((a, 1))
    edges: dict[tuple[int, int], list[int]] = {}
    for triangle in links:
        a, b, c = sorted(triangles.nodes[triangle].tolist())
        for edge in ((a, b), (b, c), (a, c)):
            edges.setdefault(edge, []).append(triangle)
    for shared in edges.values():
        for a, b in zip(shared, shared[1:]):
            if float(triangles.normals[a] @ triangles.normals[b]) > 0.7:
                links[a].append((b, 0))
                links[b].append((a, 0))
    return links


def automatic_tie_nodes(
    master: Any, master_faces: Faces, slave: Any, slave_faces: Faces, tolerance: float,
) -> np.ndarray:
    """The nodes of the slave faces that lie close enough to the master to be tied."""
    import trimesh

    surface = _triangles(master, master_faces, _CURVED_TRIANGLES).surface()
    nodes = np.unique(_triangles(slave, slave_faces, _CURVED_TRIANGLES).nodes)
    _, distance, _ = trimesh.proximity.closest_point(surface, np.asarray(slave.p, dtype=float).T[nodes])
    return nodes[distance <= tolerance + 1e-8]


def largest_gap_and_overlap(
    master: Any, master_faces: Faces, slave: Any, slave_faces: Faces, reach: float,
) -> tuple[float, float]:
    """Largest gap and overlap (mm) between two surfaces, at the slave corners closer than *reach*."""
    import trimesh

    target = _triangles(master, master_faces)
    corners = np.asarray(slave.p, dtype=float).T[np.unique(_triangles(slave, slave_faces).nodes)]
    closest, distance, hit = trimesh.proximity.closest_point(target.surface(), corners)
    near = distance <= reach
    clearance = np.einsum("ij,ij->i", corners[near] - closest[near], target.normals[hit[near]])
    return float(max(clearance.max(initial=0.0), 0.0)), float(max((-clearance).max(initial=0.0), 0.0))
