# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX deck preparation for bonded multi-component solid assemblies."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_deck import (
    _GRAVITY_DIR_MAP,
    _add_cload_map,
    _aggregate_cload_lines,
    _bearing_load_nodal_vectors,
    _el_file_outputs,
    _force_load_nodal_vectors,
    _material_block,
    _moment_load_nodal_vectors,
    _step_header,
    constraint_transform_spec,
    elastic_support_deck_lines,
    elastic_support_reaction,
    elastic_support_springs,
    is_elastic_support,
    node_local_basis_matrices,
    rotate_cloads_for_transforms,
)
from pylcss.cae.solver_backends.calculix_results import (
    brittle_safety_factor,
    compute_moment_equilibrium,
    compute_support_reactions,
)
from pylcss.cae.solver_backends.mesh import (
    id_lines,
    load_vector,
    mesh_to_tet4,
    mesh_to_tet10,
    tet10_connectivity,
)
from pylcss.cae.solver_backends.selection import (
    TET_FACE_CORNERS,
    dict_geometries,
    external_tet_face_data,
    nodes_matching_condition,
    nodes_matching_geometries,
    tet_face_sets_for_geometries,
)
from pylcss.cae.solver_backends.validation import (
    finite_float,
    nonnegative_float,
    validate_isotropic_material,
)

_OPPOSITE_CORNER = np.asarray((3, 2, 0, 1), dtype=int)

class CombinedMesh:
    """Minimal mesh container consumed by result import and the VTK viewer."""

    def __init__(self, points: np.ndarray, connectivity: np.ndarray) -> None:
        self.p = np.ascontiguousarray(points, dtype=float)
        self.t = np.ascontiguousarray(connectivity, dtype=int)


@dataclass(frozen=True)
class PartLayout:
    """Global numbering assigned to one FEA component."""

    name: str
    token: str
    mesh: Any
    material: dict[str, Any]
    node_start: int
    node_count: int
    element_start: int
    element_count: int
    element_set: str
    surface_name: str


@dataclass(frozen=True)
class PreparedAssembly:
    """Deck text and numbering metadata required after the solver run."""

    deck: str
    mesh: CombinedMesh
    parts: tuple[PartLayout, ...]
    connections: tuple[dict[str, Any], ...]
    constrained_node_ids: np.ndarray
    constrained_dofs: np.ndarray
    external_nodal_force: np.ndarray
    assembly_model: str
    support_masks: tuple[tuple[Any, ...], ...] = ()
    analysis_type: str = "Linear"
    static_nodal_force: np.ndarray | None = None
    follower_loads: tuple[dict[str, Any], ...] = ()
    elastic_supports: tuple[dict[str, Any], ...] = ()


def _safe_token(value: str, index: int) -> str:
    token = re.sub(r"[^A-Za-z0-9_]+", "_", str(value).strip()).strip("_")
    if not token:
        token = f"COMPONENT_{index}"
    if token[0].isdigit():
        token = "C_" + token
    return token.upper()[:48]


def _part_for_record(record: dict[str, Any], parts: list[PartLayout], label: str):
    source_mesh = record.get("mesh")
    if source_mesh is not None:
        for part in parts:
            if source_mesh is part.mesh:
                return part
        raise SolverBackendError(
            f"{label} references a mesh that is not connected through an FEA Component."
        )

    # Auto-detect matching part from selected geometry or coordinate condition
    geometries = dict_geometries(record)
    condition = str(record.get("condition", "") or "").strip()
    matching_parts: list[tuple[PartLayout, int]] = []
    for part in parts:
        try:
            if geometries:
                nodes = nodes_matching_geometries(part.mesh, geometries)
            elif condition:
                nodes = nodes_matching_condition(part.mesh, condition, [], label=label)
            else:
                nodes = np.array([])
            if nodes.size > 0:
                matching_parts.append((part, int(nodes.size)))
        except Exception:
            continue

    if matching_parts:
        matching_parts.sort(key=lambda item: item[1], reverse=True)
        return matching_parts[0][0]

    raise SolverBackendError(
        f"{label} is not associated with a component mesh and does not match any connected part mesh. "
        "Connect the component's mesh to the support/load node or select geometry on a connected part."
    )


def _external_tet_faces(mesh: Any) -> list[tuple[int, int]]:
    """Return zero-based element and one-based CalculiX face ids."""
    _, cells = mesh_to_tet4(mesh, [])
    _, owners = external_tet_face_data(cells)
    return [(int(element), int(face)) for element, face in owners]


def _bbox_gap(first: PartLayout, second: PartLayout) -> float:
    a = np.asarray(first.mesh.p, dtype=float)
    b = np.asarray(second.mesh.p, dtype=float)
    a_min, a_max = np.min(a, axis=1), np.max(a, axis=1)
    b_min, b_max = np.min(b, axis=1), np.max(b, axis=1)
    separation = np.maximum(np.maximum(b_min - a_max, a_min - b_max), 0.0)
    return float(np.linalg.norm(separation))


def _faces_near_bbox(
    mesh: Any,
    faces: list[tuple[int, int]],
    other_min: np.ndarray,
    other_max: np.ndarray,
    margin: float,
) -> list[tuple[int, int]]:
    """Keep external tet faces whose bounding box lies within ``margin`` of another part."""
    if not faces:
        return []
    points, cells = mesh_to_tet4(mesh, [])
    face_indices = np.asarray(faces, dtype=int)
    elements, local = face_indices.T
    triangles = points[cells[elements[:, None], TET_FACE_CORNERS[local - 1]]]
    keep = np.all((triangles.max(axis=1) >= other_min - margin)
                  & (triangles.min(axis=1) <= other_max + margin), axis=1)
    return [face for face, included in zip(faces, keep) if included]


def _tie_surface_triangles(mesh, faces):
    """Return tetrahedron surface triangles using the CalculiX face order."""
    quadratic = tet10_connectivity(mesh) is not None
    points, cells = mesh_to_tet10(mesh, [], check_jacobians=False) if quadratic else mesh_to_tet4(mesh, [])
    elements, local = np.asarray(faces, dtype=int).T
    corners = cells[elements[:, None], TET_FACE_CORNERS[local - 1]]
    if not quadratic:
        return points, corners
    sides = np.asarray(((4, 5, 6), (4, 8, 7), (5, 9, 8), (6, 9, 7)))
    a, b, c = corners.T
    ab, bc, ca = cells[elements[:, None], sides[local - 1]].T
    triangles = np.concatenate([
        np.column_stack((a, ab, ca)), np.column_stack((ab, b, bc)),
        np.column_stack((ca, bc, c)), np.column_stack((ab, bc, ca)),
    ])
    return points, triangles


def _outward_tet_face_geometry(
    mesh: Any, faces: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(triangles (M, 3, 3), outward_unit_normals (M, 3))`` for tet faces."""
    points, cells = mesh_to_tet4(mesh, [])
    face_indices = np.asarray(faces, dtype=int)
    elements, local = face_indices.T
    local0 = local - 1
    triangles = points[cells[elements[:, None], TET_FACE_CORNERS[local0]]]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    opposite = points[cells[elements, _OPPOSITE_CORNER[local0]]]
    flip = np.einsum("ij,ij->i", normals, opposite - triangles[:, 0]) > 0.0
    normals[flip] *= -1.0
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-30)
    return triangles, normals


def _matching_contact_faces(first, faces_a, second, faces_b):
    """Find shared CAD facets before the proximity search can pick up edge neighbours."""
    group = getattr(first, "contact_mesh_group", None)
    if group is None or group is not getattr(second, "contact_mesh_group", None):
        return None

    def by_corners(mesh, faces):
        triangles, _ = _outward_tet_face_geometry(mesh, faces)
        # The two local node tables are copies of one mesh. No tolerance or
        # rounding here: a real clearance must never be treated as coincidence.
        return {tuple(sorted(map(tuple, tri))): face for tri, face in zip(triangles, faces)}

    a = by_corners(first, faces_a)
    b = by_corners(second, faces_b)
    shared = [key for key in a if key in b]
    if not shared:
        return None
    return [a[key] for key in shared], [b[key] for key in shared]


def _include_contact_gaps(first, faces_a, second, faces_b, matched, tolerance):
    """Keep distinct near-contact patches even when the same parts touch elsewhere."""
    shared_a, shared_b = matched
    used_a, used_b = set(shared_a), set(shared_b)
    rest_a = [f for f in faces_a if f not in used_a]
    rest_b = [f for f in faces_b if f not in used_b]
    # Search only between unmatched patches. Comparing the remaining faces
    # against the shared patch would also pick up its coplanar neighbours.
    near_a = _filter_opposing_contact_faces(first, rest_a, second, rest_b, tolerance)
    if near_a:
        near_b = _filter_opposing_contact_faces(second, rest_b, first, near_a, tolerance)
        if near_b:
            return shared_a + near_a, shared_b + near_b
    return matched


def _filter_opposing_contact_faces(
    src_mesh: Any,
    src_faces: list[tuple[int, int]],
    dst_mesh: Any,
    dst_faces: list[tuple[int, int]],
    tolerance: float,
    *,
    max_angle_deg: float = 60.0,
) -> list[tuple[int, int]]:
    """Keep only ``src_faces`` whose interior lies within ``tolerance`` of an
    opposing-normal face in ``dst_faces``.

    Sampling interior shrunk-triangle points cleanly rejects perpendicular side
    faces that merely share an edge on the mating plane.
    """
    import trimesh

    if not src_faces or not dst_faces:
        return []
    src_tris, src_normals = _outward_tet_face_geometry(src_mesh, src_faces)
    dst_tris, dst_normals = _outward_tet_face_geometry(dst_mesh, dst_faces)

    dst_surface = trimesh.Trimesh(
        vertices=dst_tris.reshape(-1, 3),
        faces=np.arange(3 * len(dst_tris), dtype=int).reshape(-1, 3),
        process=False,
    )
    # 4 interior sample points per triangle: centroid + 3 vertices shrunk 25% inward.
    centroids = src_tris.mean(axis=1)
    shrunk = 0.75 * src_tris + 0.25 * centroids[:, None, :]
    samples = np.concatenate([centroids[:, None, :], shrunk], axis=1)  # (M, 4, 3)
    flat_samples = samples.reshape(-1, 3)

    _closest, distances, hit_faces = trimesh.proximity.closest_point(
        dst_surface, flat_samples
    )
    n_src = len(src_faces)
    dist_mat = distances.reshape(n_src, 4)
    hit_mat = hit_faces.reshape(n_src, 4)

    cos_limit = -math.cos(math.radians(max_angle_deg))
    matched_normals = dst_normals[hit_mat]  # (M, 4, 3)
    dots = np.einsum("ij,ikj->ik", src_normals, matched_normals)  # (M, 4)

    valid = (dist_mat <= tolerance + 1e-6) & (dots <= cos_limit)
    keep = np.any(valid, axis=1)
    return [face for face, ok in zip(src_faces, keep) if ok]


def _self_contact_sides(
    mesh: Any,
    faces: list[tuple[int, int]],
    tolerance: float,
    *,
    max_angle_deg: float = 60.0,
) -> tuple[list[tuple[list[tuple[int, int]], list[tuple[int, int]]]], int]:
    """Split the facing surfaces of one part into ``(master, slave)`` face lists.

    CalculiX does not resolve a contact pair that names one surface twice: the
    penalty formulations diverge and mortar contact converges without seeing
    the contact. Each gap no wider than ``tolerance`` therefore becomes a pair
    of separate surfaces. Two faces face each other when their outward normals
    oppose and the gap lies outside the material, which rules out the two
    sides of a thin wall. Also returns the number of faces left out because
    their gap has no two distinct sides, as inside a closed bore.
    """
    import trimesh

    if not faces:
        return [], 0
    triangles, normals = _outward_tet_face_geometry(mesh, faces)
    _, cells = mesh_to_tet4(mesh, [])
    elements, local = np.asarray(faces, dtype=int).T
    corners = cells[elements[:, None], TET_FACE_CORNERS[local - 1]]
    tree = trimesh.triangles.bounds_tree(triangles)
    boxes = np.concatenate(
        [triangles.min(axis=1) - tolerance, triangles.max(axis=1) + tolerance], axis=1
    )
    cos_limit = -math.cos(math.radians(max_angle_deg))
    first, second = [], []
    for index, box in enumerate(boxes):
        near = np.fromiter(tree.intersection(box), dtype=int)
        near = near[normals[near] @ normals[index] <= cos_limit]
        near = near[~np.isin(corners[near], corners[index]).any(axis=1)]
        first.append(np.full(near.size, index, dtype=int))
        second.append(near)
    source, target = np.concatenate(first), np.concatenate(second)
    if not source.size:
        return [], 0

    # Nearest facing triangle of the centroid and of three interior points.
    centroids = triangles.mean(axis=1)
    samples = np.concatenate(
        [centroids[:, None, :], 0.75 * triangles + 0.25 * centroids[:, None, :]], axis=1
    )
    facing: set[tuple[int, int]] = set()
    for k in range(samples.shape[1]):
        offset = trimesh.triangles.closest_point(triangles[target], samples[source, k]) - samples[source, k]
        distance = np.linalg.norm(offset, axis=1)
        outward = np.einsum("ij,ij->i", offset, normals[source]) >= -1e-6
        valid = np.flatnonzero(outward & (distance <= tolerance + 1e-6))
        valid = valid[np.lexsort((distance[valid], source[valid]))]
        _, nearest = np.unique(source[valid], return_index=True)
        facing.update(zip(source[valid[nearest]].tolist(), target[valid[nearest]].tolist()))

    # Facing faces lie on opposite sides; smoothly connected neighbours on one side.
    links: dict[int, list[tuple[int, int]]] = {face: [] for pair in facing for face in pair}
    for a, b in facing:
        links[a].append((b, 1))
        links[b].append((a, 1))
    edges: dict[tuple[int, int], list[int]] = {}
    for face in links:
        a, b, c = sorted(corners[face].tolist())
        for edge in ((a, b), (b, c), (a, c)):
            edges.setdefault(edge, []).append(face)
    for shared in edges.values():
        for a, b in zip(shared, shared[1:]):
            if float(normals[a] @ normals[b]) > 0.7:
                links[a].append((b, 0))
                links[b].append((a, 0))

    regions, left_out = [], 0
    side: dict[int, int] = {}
    for start in sorted(links):
        if start in side:
            continue
        side[start] = 0
        region, stack, consistent = [], [start], True
        while stack:
            face = stack.pop()
            region.append(face)
            for other, flip in links[face]:
                if other not in side:
                    side[other] = side[face] ^ flip
                    stack.append(other)
                elif side[other] != side[face] ^ flip:
                    consistent = False
        if not consistent:
            left_out += len(region)
            continue
        # The coarser side is the master; a node may lie on one side only.
        slave, master = sorted(
            (sorted(face for face in region if side[face] == value) for value in (0, 1)),
            key=len, reverse=True,
        )
        slave_nodes = np.unique(corners[slave])
        master = [face for face in master if not np.isin(corners[face], slave_nodes).any()]
        if master:
            regions.append(([faces[face] for face in master], [faces[face] for face in slave]))
    return regions, left_out


def _automatic_tie_nodes(master, master_faces, secondary, secondary_faces, tolerance):
    """Scope an automatic tie to nearby secondary nodes, rather than whole bounding-box faces."""
    import trimesh

    points, triangles = _tie_surface_triangles(master, master_faces)
    surface = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    secondary_points, secondary_triangles = _tie_surface_triangles(secondary, secondary_faces)
    ids = np.unique(secondary_triangles)
    _, distances, _ = trimesh.proximity.closest_point(surface, secondary_points[ids])
    return ids[distances <= tolerance + 1e-8]


def _sample_initial_clearance(master, master_faces, slave, slave_faces, tolerance):
    """Signed nearest-triangle clearance at nearby slave corner nodes."""
    import trimesh

    points, cells = mesh_to_tet4(master, [])
    elements, local = np.asarray(master_faces).T
    local = local - 1
    triangles = points[cells[elements[:, None], TET_FACE_CORNERS[local]]]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    opposite = points[cells[elements, _OPPOSITE_CORNER[local]]]
    flip = np.einsum("ij,ij->i", normal, opposite - triangles[:, 0]) > 0
    normal[flip] *= -1
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    surface = trimesh.Trimesh(triangles.reshape(-1, 3),
                              np.arange(3 * len(triangles)).reshape(-1, 3), process=False)
    slave_points, slave_cells = mesh_to_tet4(slave, [])
    elements, local = np.asarray(slave_faces).T
    samples = slave_points[np.unique(slave_cells[elements[:, None], TET_FACE_CORNERS[local - 1]])]
    closest, distance, face = trimesh.proximity.closest_point(surface, samples)
    keep = distance <= 2.0 * tolerance
    signed = np.einsum("ij,ij->i", samples[keep] - closest[keep], normal[face[keep]])
    return {
        "nearby_sample_count": int(signed.size),
        "sampled_max_gap_mm": float(max(0.0, signed.max())) if signed.size else None,
        "sampled_max_penetration_mm": float(max(0.0, -signed.min())) if signed.size else None,
    }


# Interface types of one component pair, as Ansys names its contact types,
# limited to what CalculiX represents: a tie, penalty contact with or without
# Coulomb friction, or no interface.
PAIR_CONNECTION_TYPES = ("Bonded", "Frictionless", "Frictional", "None")
DEFAULT_PAIR_TYPE = {
    "Automatic Bonded": "Bonded",
    "Frictionless Contact": "Frictionless",
    "Frictional Contact": "Frictional",
    "None (Disconnected)": "None",
}


# CalculiX *CONTACT PAIR type of each formulation name; one input file uses one type.
CONTACT_PAIR_TYPES = {
    "SURFACE TO SURFACE": "SURFACE TO SURFACE",
    "NODE TO SURFACE": "NODE TO SURFACE",
    "MORTAR": "MORTAR",
    "LINMORTAR": "LINMORTAR",
    "PGLINMORTAR": "PGLINMORTAR",
    "SMALL SLIDING": "SURFACE TO SURFACE",
}


# Analysis and step types CalculiX solves with *STATIC, and those with a temperature field.
STATIC_PROCEDURES = frozenset({"Static Structural", "Static", "Submodel"})
THERMAL_PROCEDURES = frozenset({
    "Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical",
})


def contact_pair_type(formulation: Any) -> str:
    """The *CONTACT PAIR type of a formulation name such as ``Node-to-Surface``."""
    name = str(formulation or "Surface-to-Surface").strip().upper().replace("-", " ")
    if name not in CONTACT_PAIR_TYPES:
        raise SolverBackendError(f"Unsupported contact formulation: {formulation!r}.")
    return CONTACT_PAIR_TYPES[name]


@dataclass(frozen=True)
class ContactOptions:
    """Settings of every contact interface; a named pair may override single values.

    ``c0`` (mm) and ``p0`` (MPa) define the Exponential law, ``table`` holds the
    (pressure, overclosure) points of the Tabular law. ``adjust`` closes initial
    gaps up to that size (mm), zero leaves the geometry as it is.
    ``gap_conductance`` (mW/mm²·K) acts only in a thermal analysis.
    ``procedures`` are the analysis type or the step types of the model.
    """

    formulation: str = "Surface-to-Surface"
    behavior: str = "Linear"
    c0: float = 1e-3
    p0: float = 1.0
    table: tuple[tuple[float, float], ...] = ()
    small_sliding: bool = False
    adjust: float = 0.0
    gap_conductance: float = 0.0
    self_contact: bool = False
    procedures: frozenset[str] = frozenset({"Static Structural"})

    @property
    def thermal(self) -> bool:
        return bool(self.procedures & THERMAL_PROCEDURES)

    def problems(self, *, friction: bool) -> list[str]:
        """Combinations CalculiX rejects, ignores or fails to solve (checked with ccx 2.23)."""
        found: list[str] = []
        ccx_type = contact_pair_type(self.formulation)
        mortar = "MORTAR" in ccx_type
        law = str(self.behavior or "Linear").strip().capitalize()
        if law not in {"Linear", "Hard", "Exponential", "Tabular", "Tied"}:
            found.append(f"unsupported pressure-overclosure law {self.behavior!r}.")
        for value, label in (
            (self.adjust, "the initial gap adjust"),
            (self.gap_conductance, "the thermal gap conductance"),
        ):
            if not math.isfinite(value) or value < 0.0:
                found.append(f"{label} cannot be negative.")
        if "Slip Wear" in self.procedures:
            if mortar:
                found.append(
                    "Slip Wear needs another formulation: the slip CalculiX reports for Mortar "
                    "contact is not the sliding distance."
                )
            if law == "Tied":
                found.append("Slip Wear needs surfaces that slide. Choose another law than Tied.")
            if self.adjust > 0.0:
                found.append("the initial gap adjust would close the worn gap again. Turn it off for Slip Wear.")
        elif mortar and not self.procedures <= STATIC_PROCEDURES:
            found.append("Mortar contact works in static analyses only. Choose another formulation.")
        if (
            "Uncoupled Thermo-Mechanical" in self.procedures
            and ccx_type == "SURFACE TO SURFACE"
            and friction and law != "Tied"
        ):
            found.append(
                "CalculiX crashes in an Uncoupled Thermo-Mechanical analysis with frictional "
                "Surface-to-Surface contact. Choose Coupled Thermo-Mechanical or Node-to-Surface."
            )
        if law == "Tied" and ccx_type != "SURFACE TO SURFACE":
            found.append("the Tied law needs the Surface-to-Surface formulation.")
        if law == "Exponential":
            if not all(math.isfinite(v) and v > 0.0 for v in (self.c0, self.p0)):
                found.append("the Exponential law needs a clearance c0 and a pressure p0 above zero.")
            if mortar:
                found.append(
                    "CalculiX does not solve the Exponential law with Mortar contact. "
                    "Choose another law or formulation."
                )
        if law == "Tabular":
            if ccx_type == "SURFACE TO SURFACE":
                found.append(
                    "CalculiX does not solve the Tabular law with the Surface-to-Surface "
                    "formulation. Choose Node-to-Surface or Mortar."
                )
            pressures = [point[0] for point in self.table]
            overclosures = [point[1] for point in self.table]
            if (
                len(self.table) < 2
                or not all(math.isfinite(v) for v in (*pressures, *overclosures))
                or any(b <= a for a, b in zip(overclosures, overclosures[1:]))
                or any(b < a for a, b in zip(pressures, pressures[1:]))
            ):
                found.append(
                    "the Tabular law needs at least two pressure, overclosure points in "
                    "order of rising overclosure and without falling pressure."
                )
            if self.thermal and not self.gap_conductance > 0.0:
                found.append("the Tabular law needs a thermal gap conductance in a thermal analysis.")
        return found


def _pair_key(first: str, second: str) -> frozenset[str]:
    return frozenset((str(first).strip().casefold(), str(second).strip().casefold()))


def _contact_pair_overrides(
    contact_pairs: list[dict[str, Any]] | None,
    part_names: list[str],
) -> dict[frozenset[str], dict[str, Any]]:
    """Validate user-defined pair connections and key them by the part-name pair."""
    known = {name.casefold(): name for name in part_names}
    overrides: dict[frozenset[str], dict[str, Any]] = {}
    for index, entry in enumerate(contact_pairs or [], start=1):
        if not isinstance(entry, dict):
            raise SolverBackendError(f"Contact pair {index} is not a pair definition.")
        names = entry.get("parts")
        if not isinstance(names, (list, tuple)) or len(names) != 2:
            raise SolverBackendError(f"Contact pair {index} must name two components.")
        first, second = (str(name).strip() for name in names)
        for name in (first, second):
            if name.casefold() not in known:
                raise SolverBackendError(
                    f"Contact pair {index} names an unknown component: {name!r}."
                )
        if first.casefold() == second.casefold():
            raise SolverBackendError(f"Contact pair {index} names {first!r} twice.")
        key = _pair_key(first, second)
        if key in overrides:
            raise SolverBackendError(
                f"The pair {first!r} - {second!r} is defined more than once."
            )
        pair_type = str(entry.get("type") or "")
        if pair_type not in PAIR_CONNECTION_TYPES:
            raise SolverBackendError(
                f"The pair {first!r} - {second!r} has an unsupported type: {pair_type!r}."
            )
        friction = 0.0
        if pair_type == "Frictional":
            friction = nonnegative_float(
                entry.get("friction", 0.0),
                label=f"Friction coefficient of {first!r} - {second!r}",
            )
        overrides[key] = {
            "parts": (known[first.casefold()], known[second.casefold()]),
            "type": pair_type,
            "friction": friction,
            "scoped_faces": dict(entry.get("scoped_faces") or {}),
            "formulation": entry.get("formulation"),
            "behavior": entry.get("behavior"),
            "stiffness": entry.get("stiffness"),
            "sinf": entry.get("sinf"),
            "c0": entry.get("c0"),
            "p0": entry.get("p0"),
            "tabular_points": entry.get("tabular_points"),
            "gap_conductance": entry.get("gap_conductance"),
            "stick_slope": entry.get("stick_slope"),
            "adjust": entry.get("adjust"),
            "small_sliding": entry.get("small_sliding"),
        }
    return overrides


def _build_connections(
    parts: list[PartLayout],
    *,
    tolerance: float,
    connection_mode: str,
    warnings: list[str],
    contact_friction: float = 0.0,
    contact_stiffness: float = 0.0,
    contact_pairs: list[dict[str, Any]] | None = None,
    contact_options: ContactOptions | None = None,
    sample_clearance: bool = False,
    contact_sides: list[tuple[PartLayout, PartLayout, list[tuple[int, int]], float]] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Tie or contact every touching component pair.

    ``connection_mode`` sets the type of the pairs that the search finds;
    ``contact_pairs`` overrides the type of named pairs, as Ansys contact
    regions do. A pair named there must touch within ``tolerance``.
    ``contact_options`` holds the settings all contact interfaces share.
    ``contact_sides`` receives the slave part, the master part, the slave
    faces and the friction coefficient of every contact interface.
    """
    if len(parts) < 2:
        return [], []
    options = contact_options or ContactOptions()
    default_type = DEFAULT_PAIR_TYPE.get(connection_mode)
    if default_type is None:
        raise SolverBackendError(
            f"Unsupported assembly connection mode: {connection_mode!r}."
        )
    overrides = _contact_pair_overrides(contact_pairs, [part.name for part in parts])
    disconnected_warning = (
        "The assembly contains no interfaces. Disconnected components can "
        "produce rigid-body modes unless every component is independently supported."
    )
    if default_type == "None" and all(o["type"] == "None" for o in overrides.values()):
        warnings.append(disconnected_warning)
        return [], []
    default_mu = 0.0
    if default_type == "Frictional":
        default_mu = nonnegative_float(contact_friction, label="Contact friction coefficient")
    uses_contact = default_type in ("Frictionless", "Frictional") or any(
        o["type"] in ("Frictionless", "Frictional") for o in overrides.values()
    )
    if uses_contact:
        problems = options.problems(
            friction=default_mu > 0.0 or any(o["friction"] > 0.0 for o in overrides.values())
        )
        if problems:
            raise SolverBackendError("Contact settings: " + " ".join(problems))

    ext_faces = {}
    bboxes = {}
    for part in parts:
        faces = _external_tet_faces(part.mesh)
        if not faces:
            raise SolverBackendError(
                f"Component {part.name!r} has no external tetrahedron faces."
            )
        ext_faces[part.token] = faces
        pts = np.asarray(part.mesh.p, dtype=float)
        bboxes[part.token] = (np.min(pts, axis=1), np.max(pts, axis=1))

    min_e = min(float(p.material.get("E", 210000.0) or 210000.0) for p in parts)
    k_normal = (
        float(contact_stiffness)
        if float(contact_stiffness or 0.0) > 0.0
        else max(50.0 * min_e, 1e3)
    )
    # Surface interaction builder supporting Linear, Hard, Exponential, Tabular, Tied, and Gap Conductance.
    interactions: dict[tuple[Any, ...], str] = {}
    interaction_lines: list[str] = []

    def interaction(
        mu: float,
        *,
        behavior: str = "Linear",
        stiffness: float = 0.0,
        sinf: float = 0.0,
        c0: float = 0.0,
        p0: float = 0.0,
        tabular_points: tuple[tuple[float, float], ...] = (),
        gap_conductance: float = 0.0,
        stick_slope: float = 0.0,
        mortar: bool = False,
    ) -> str:
        k_val = float(stiffness) if float(stiffness or 0.0) > 0.0 else k_normal
        beh = str(behavior or "Linear").strip().upper()
        key_i = (beh, round(mu, 10), round(k_val, 6), round(sinf, 6), round(c0, 10), round(p0, 6),
                 tabular_points, round(gap_conductance, 10), round(stick_slope, 6))
        if key_i not in interactions:
            idx_i = len(interactions) + 1
            if mu > 0.0:
                name = f"PYLCSS_FRICTION_{idx_i}"
            elif idx_i == 1 and beh == "LINEAR":
                name = "PYLCSS_CONTACT"
            else:
                name = f"PYLCSS_INT_{idx_i}"
            interactions[key_i] = name
            interaction_lines.append(f"*SURFACE INTERACTION, NAME={name}")
            if beh == "HARD":
                # Penalty contact replaces HARD by a stiff linear law. Mortar contact
                # is truly hard when the interaction has no law at all.
                if not mortar:
                    interaction_lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD")
            elif beh == "EXPONENTIAL":
                interaction_lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL")
                interaction_lines.append(f"{float(c0) or 1e-3:.12g}, {float(p0) or 1.0:.12g}")
            elif beh == "TABULAR" and tabular_points:
                interaction_lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TABULAR")
                for pressure_pt, overclosure_pt in tabular_points:
                    interaction_lines.append(f"{float(pressure_pt):.12g}, {float(overclosure_pt):.12g}")
            elif beh == "TIED":
                interaction_lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TIED")
                interaction_lines.append(f"{k_val:.12g}")
            else:
                interaction_lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR")
                if float(sinf or 0.0) > 0.0:
                    interaction_lines.append(f"{k_val:.12g}, {float(sinf):.12g}")
                else:
                    interaction_lines.append(f"{k_val:.12g}")
            if mu > 0.0 or beh == "TIED":
                # A Tied law ignores the coefficient but needs the stick slope.
                k_stick = float(stick_slope) if float(stick_slope or 0.0) > 0.0 else max(0.1 * k_val, 1e2)
                interaction_lines.extend(["*FRICTION", f"{mu or 1.0:.12g}, {k_stick:.12g}"])
            if float(gap_conductance or 0.0) > 0.0:
                interaction_lines.extend(["*GAP CONDUCTANCE", f"{float(gap_conductance):.12g}, 0.0"])
        return interactions[key_i]

    surface_lines: list[str] = []
    conn_lines: list[str] = []
    reports: list[dict[str, Any]] = []
    excluded: list[str] = []
    touching: set[frozenset[str]] = set()
    pair_index = 0
    pair_types: set[str] = set()

    def contact_pair(
        surf_a: str, surf_b: str, mu: float, override: dict[str, Any] | None = None,
        *, matched_modulus: float | None = None,
    ) -> dict[str, Any]:
        """Write the contact of slave ``surf_b`` on master ``surf_a``; return its report entries."""

        def setting(name: str, default: Any) -> Any:
            value = (override or {}).get(name)
            return default if value is None else value

        formulation = setting("formulation", options.formulation)
        ccx_form = contact_pair_type(formulation)
        pair_types.add(ccx_form)
        behavior = str(setting("behavior", options.behavior) or "Linear")
        stiffness = float(setting("stiffness", 0.0))
        stick_slope = float(setting("stick_slope", 0.0))
        if (matched_modulus is not None and mu > 0 and ccx_form == "SURFACE TO SURFACE"
                and behavior.upper() == "LINEAR" and not contact_stiffness and not stiffness):
            # Use the low end of the CalculiX penalty range for coincident
            # frictional surfaces. A stiff stick law amplifies stick/slip chatter.
            stiffness = max(5.0 * matched_modulus, 1e3)
            if not stick_slope:
                stick_slope = 0.01 * stiffness
        conductance = setting("gap_conductance", options.gap_conductance if options.thermal else 0.0)
        int_name = interaction(
            mu,
            behavior=behavior,
            stiffness=stiffness,
            sinf=float(setting("sinf", 0.0)),
            c0=float(setting("c0", options.c0)),
            p0=float(setting("p0", options.p0)),
            tabular_points=tuple(tuple(pt) for pt in setting("tabular_points", options.table)),
            gap_conductance=float(conductance),
            stick_slope=stick_slope,
            mortar="MORTAR" in ccx_form,
        )
        header = f"*CONTACT PAIR, INTERACTION={int_name}, TYPE={ccx_form}"
        # Only node-to-face contact distinguishes small from large sliding.
        named_small_sliding = str(formulation or "").strip().upper() == "SMALL SLIDING"
        if named_small_sliding or (
            bool(setting("small_sliding", options.small_sliding)) and ccx_form == "NODE TO SURFACE"
        ):
            header += ", SMALL SLIDING"
        adjust = setting("adjust", options.adjust if options.adjust > 0.0 else False)
        if adjust is not False:
            header += f", ADJUST={tolerance if adjust is True else float(adjust):.12g}"
        conn_lines.append(header)
        conn_lines.append(f"{surf_b}, {surf_a}")
        label = f"Frictional (mu={mu:g})" if mu > 0.0 else "Frictionless"
        if behavior.strip().upper() == "TIED":
            label = "Tied contact"
        return {
            "type": "frictional_contact" if mu > 0.0 else "frictionless_contact",
            "label": label,
            "friction": mu,
            "formulation": ccx_form,
            "matching_mesh": matched_modulus is not None,
            "normal_stiffness": (stiffness or k_normal) if behavior.upper() == "LINEAR" else None,
        }

    for first_index, first in enumerate(parts):
        a_min, a_max = bboxes[first.token]
        for second in parts[first_index + 1 :]:
            gap = _bbox_gap(first, second)
            if gap > tolerance:
                continue
            key = _pair_key(first.name, second.name)
            override = overrides.get(key)
            scoped = override["scoped_faces"] if override else {}
            b_min, b_max = bboxes[second.token]
            margin = max(tolerance * 1.5, 1e-3)
            faces_a = _faces_near_bbox(first.mesh, ext_faces[first.token], b_min, b_max, margin)
            faces_b = _faces_near_bbox(second.mesh, ext_faces[second.token], a_min, a_max, margin)
            if first.name in scoped:
                allowed_faces = set(map(tuple, scoped[first.name]))
                faces_a = [face for face in faces_a if face in allowed_faces]
            if second.name in scoped:
                allowed_faces = set(map(tuple, scoped[second.name]))
                faces_b = [face for face in faces_b if face in allowed_faces]
            if not faces_a or not faces_b:
                continue
            pair_type = override["type"] if override else default_type
            secondary_nodes = None
            matched = None
            if pair_type == "Frictional" and not scoped:
                matched = _matching_contact_faces(first.mesh, faces_a, second.mesh, faces_b)
            if pair_type == "Bonded" and second.name not in scoped:
                secondary_nodes = _automatic_tie_nodes(first.mesh, faces_a, second.mesh, faces_b, tolerance)
                if not secondary_nodes.size:
                    continue
            elif matched:
                faces_a, faces_b = _include_contact_gaps(
                    first.mesh, faces_a, second.mesh, faces_b, matched, tolerance
                )
            elif pair_type in ("Frictionless", "Frictional"):
                # Filter out non-mating perpendicular side faces touching the bbox edge.
                filtered_a = (
                    faces_a
                    if first.name in scoped
                    else _filter_opposing_contact_faces(first.mesh, faces_a, second.mesh, faces_b, tolerance)
                )
                filtered_b = (
                    faces_b
                    if second.name in scoped
                    else _filter_opposing_contact_faces(second.mesh, faces_b, first.mesh, filtered_a or faces_a, tolerance)
                )
                if not filtered_a or not filtered_b:
                    continue
                faces_a, faces_b = filtered_a, filtered_b
            touching.add(key)
            if pair_type == "None":
                if override:
                    excluded.append(f"{first.name} - {second.name}")
                continue
            # Automatic Master/Slave role assignment for unscoped contact: coarser/stiffer -> Master.
            master_part, slave_part = first, second
            master_faces, slave_faces = faces_a, faces_b
            if pair_type in ("Frictionless", "Frictional") and not scoped:
                e_a = float(first.material.get("E", 210000.0) or 210000.0)
                e_b = float(second.material.get("E", 210000.0) or 210000.0)
                # Fewer faces on same interface => coarser mesh => better master surface.
                if (len(faces_b) < len(faces_a) and e_b >= 0.5 * e_a) or (
                    len(faces_b) == len(faces_a) and e_b > e_a * 1.1
                ):
                    master_part, slave_part = second, first
                    master_faces, slave_faces = faces_b, faces_a
            pair_index += 1
            surf_a = f"SA_{pair_index}_{master_part.token}"[:72]
            surf_b = f"SB_{pair_index}_{slave_part.token}"[:72]
            surface_lines.append(f"*SURFACE, NAME={surf_a}, TYPE=ELEMENT")
            surface_lines.extend(
                f"{master_part.element_start + local_el + 1}, S{fid}" for local_el, fid in master_faces
            )
            if secondary_nodes is None:
                surface_lines.append(f"*SURFACE, NAME={surf_b}, TYPE=ELEMENT")
                surface_lines.extend(
                    f"{slave_part.element_start + local_el + 1}, S{fid}" for local_el, fid in slave_faces
                )
            else:
                set_name = f"NS_{surf_b}"
                surface_lines.extend([f"*NSET, NSET={set_name}", *id_lines(secondary_nodes + slave_part.node_start + 1)])
                surface_lines.extend([f"*SURFACE, NAME={surf_b}, TYPE=NODE", set_name])
            report = {
                "component_a": master_part.name,
                "component_b": slave_part.name,
                "search_tolerance_mm": tolerance,
                "bounding_box_gap_mm": gap,
                "faces_a": len(master_faces),
                "faces_b": len(slave_faces),
                "scoped_parts": list(scoped),
                "review_status": "user_defined" if override else "automatic_requires_review",
            }
            if sample_clearance:
                report.update(_sample_initial_clearance(master_part.mesh, master_faces, slave_part.mesh, slave_faces, tolerance))
            if pair_type == "Bonded":
                if secondary_nodes is not None:
                    report["secondary_nodes"] = int(secondary_nodes.size)
                tie_name = f"BOND_{master_part.token}_{slave_part.token}"[:72]
                adjust_opt = "YES" if (override and override.get("adjust")) else "NO"
                conn_lines.append(
                    f"*TIE, NAME={tie_name}, POSITION TOLERANCE={tolerance:.12g}, ADJUST={adjust_opt}"
                )
                conn_lines.append(f"{surf_b}, {surf_a}")
                report.update(name=tie_name, type="bonded_tie", label="Bonded (Tie)")
            else:
                mu = 0.0
                if pair_type == "Frictional":
                    mu = override["friction"] if override else default_mu
                report.update(
                    name=f"CNT_{master_part.token}_{slave_part.token}"[:72],
                    **contact_pair(surf_a, surf_b, mu, override,
                                   matched_modulus=min(e_a, e_b) if matched else None),
                )
                if contact_sides is not None:
                    contact_sides.append((slave_part, master_part, slave_faces, mu))
            reports.append(report)

    for key, override in overrides.items():
        if override["type"] != "None" and key not in touching:
            first, second = override["parts"]
            raise SolverBackendError(
                f"The pair {first!r} - {second!r} has no mating faces within "
                f"{tolerance:g} mm. Move the faces together, increase the search "
                "tolerance, or remove the pair."
            )
    if not touching:
        raise SolverBackendError(
            f"Automatic interface search found no mating component faces within "
            f"{tolerance:g} mm. Move mating faces together or increase the "
            "connection tolerance after checking the intended geometry."
        )
    if excluded:
        warnings.append("No interface, as defined: " + "; ".join(excluded) + ".")
    if uses_contact and options.self_contact:
        left_out: list[str] = []
        found_self_contact = False
        for part in parts:
            regions, skipped = _self_contact_sides(part.mesh, ext_faces[part.token], tolerance)
            if skipped:
                left_out.append(f"{part.name} ({skipped} faces)")
            for master_faces, slave_faces in regions:
                found_self_contact = True
                pair_index += 1
                surf_a = f"SA_{pair_index}_{part.token}"[:72]
                surf_b = f"SB_{pair_index}_{part.token}"[:72]
                for name, faces in ((surf_a, master_faces), (surf_b, slave_faces)):
                    surface_lines.append(f"*SURFACE, NAME={name}, TYPE=ELEMENT")
                    surface_lines.extend(f"{part.element_start + el + 1}, S{fid}" for el, fid in faces)
                report = {
                    "component_a": part.name,
                    "component_b": part.name,
                    "search_tolerance_mm": tolerance,
                    "bounding_box_gap_mm": 0.0,
                    "faces_a": len(master_faces),
                    "faces_b": len(slave_faces),
                    "scoped_parts": [],
                    "review_status": "automatic_requires_review",
                    "name": f"SELF_{pair_index}_{part.token}"[:72],
                }
                report.update(contact_pair(surf_a, surf_b, default_mu))
                if contact_sides is not None:
                    contact_sides.append((part, part, slave_faces, default_mu))
                report["label"] = f"Self-contact, {report['label']}"
                if sample_clearance:
                    report.update(_sample_initial_clearance(part.mesh, master_faces, part.mesh, slave_faces, tolerance))
                reports.append(report)
        if not found_self_contact:
            warnings.append(
                f"Self-contact found no surfaces of one part facing each other within {tolerance:g} mm. "
                "Increase the search tolerance if a wider gap can close."
            )
        if left_out:
            warnings.append(
                "Self-contact left out facing surfaces that have no two separate sides: "
                + ", ".join(left_out) + "."
            )
    if len(pair_types) > 1:
        raise SolverBackendError(
            "CalculiX allows one contact formulation per model, but the pairs use "
            + ", ".join(sorted(pair_types)) + "."
        )
    if not reports:
        warnings.append(disconnected_warning)
        return [], []
    counts: dict[str, int] = {}
    for report in reports:
        counts[report["label"]] = counts.get(report["label"], 0) + 1
    summary = ", ".join(f"{count} {label}" for label, count in counts.items())
    warnings.append(
        f"Created {len(reports)} interface(s): {summary}. Review the connection report."
    )
    if any(report["type"] == "bonded_tie" for report in reports):
        warnings.append(
            "Bonded interfaces do not represent friction, separation, or bolt preload."
        )
    if any(report["type"] != "bonded_tie" for report in reports):
        warnings.append(
            "Contact pairs need every body constrained against rigid-body motion."
        )
    return surface_lines + interaction_lines + conn_lines, reports


def _build_assembly_sets_and_step(
    parts: list[PartLayout],
    total_nodes: int,
    total_elements: int,
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    warnings: list[str],
    analysis_type: str,
    *,
    step_controls: dict[str, Any] | None = None,
    force_incremented: bool = False,
) -> tuple[
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[Any, ...]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    model_lines: list[str] = []
    step_lines: list[str] = _step_header(
        analysis_type,
        step_controls=step_controls,
        force_incremented=force_incremented,
    )

    boundary_lines: list[str] = []
    constrained_dofs = np.zeros((total_nodes, 3), dtype=bool)
    support_masks: list[tuple[Any, ...]] = []
    transformed_nodes: set[int] = set()
    node_transforms: dict[int, np.ndarray] = {}
    elastic_records: list[dict[str, Any]] = []
    next_element = int(total_elements) + 1
    spring_count = 0

    for index, constraint in enumerate(constraints, start=1):
        part = _part_for_record(constraint, parts, f"Constraint {index}")
        geometries = dict_geometries(constraint)
        condition = str(constraint.get("condition", "") or "").strip()
        if is_elastic_support(constraint):
            if not geometries:
                raise SolverBackendError(f"Constraint {index}: Elastic Support needs CAD faces.")
            local_nodes = nodes_matching_geometries(part.mesh, geometries)
            if local_nodes.size == 0:
                raise SolverBackendError(f"Constraint {index} did not match any mesh nodes.")
            set_name = f"BC_{index}_{part.token}"[:72]
            springs = elastic_support_springs(
                part.mesh, local_nodes + 1, geometries, constraint, f"Constraint {index}"
            )
            global_springs = {
                **springs,
                "nodes0": springs["nodes0"] + part.node_start,
            }
            model_lines.extend(
                elastic_support_deck_lines(global_springs, set_name, index, next_element)
            )
            next_element += int(global_springs["nodes0"].size)
            spring_count += int(global_springs["nodes0"].size)
            elastic_records.append(
                {
                    "name": str(constraint.get("name") or f"Support {index}"),
                    "springs": global_springs,
                }
            )
            continue
        if geometries:
            local_nodes = nodes_matching_geometries(part.mesh, geometries)
        elif condition:
            local_nodes = nodes_matching_condition(
                part.mesh,
                condition,
                warnings,
                label=f"Constraint {index}",
            )
        else:
            raise SolverBackendError(
                f"Constraint {index} has no selected geometry or condition."
            )
        if local_nodes.size == 0:
            raise SolverBackendError(
                f"Constraint {index} did not match any mesh nodes. Review the "
                "named selection and component mesh."
            )

        set_name = f"BC_{index}_{part.token}"[:72]
        global_nodes_0 = np.asarray(local_nodes, dtype=int) + part.node_start
        global_nodes = global_nodes_0 + 1
        model_lines.append(f"*NSET, NSET={set_name}")
        model_lines.extend(id_lines(global_nodes))

        fixed_dofs, transform_spec = constraint_transform_spec(
            constraint, geometries, f"Constraint {index}"
        )
        uses_transform = transform_spec is not None
        local_frame = None
        if uses_transform:
            overlap = transformed_nodes.intersection(int(n) for n in global_nodes)
            if overlap:
                raise SolverBackendError(
                    f"Constraint {index} shares {len(overlap)} node(s) with another "
                    "local-coordinate support (*TRANSFORM)."
                )
            transformed_nodes.update(int(n) for n in global_nodes)
            kind, data = transform_spec
            values = ", ".join(f"{float(v):.12g}" for v in data)
            model_lines.extend([f"*TRANSFORM, NSET={set_name}, TYPE={kind}", values])
            part_coords = np.asarray(part.mesh.p, dtype=float).T
            bases = node_local_basis_matrices(transform_spec, part_coords[local_nodes])
            for gid1, basis in zip(global_nodes.tolist(), bases):
                node_transforms[int(gid1)] = basis
            local_frame = (global_nodes_0, bases, list(fixed_dofs))
        mask = np.zeros((total_nodes, 3), dtype=bool)
        if local_frame is not None:
            mask[global_nodes_0, :] = True
            constrained_dofs |= mask
        else:
            rx_dofs = np.asarray([d for d in fixed_dofs if 0 <= d <= 2], dtype=int)
            if rx_dofs.size:
                mask[np.ix_(global_nodes_0, rx_dofs)] = True
                constrained_dofs |= mask
        sname = str(constraint.get("name") or f"Support {index}")
        stype = str(constraint.get("support_type") or constraint.get("type") or "Fixed")
        if local_frame is not None:
            support_masks.append((sname, stype, mask, local_frame))
        else:
            support_masks.append((sname, stype, mask))
        displacement = constraint.get("displacement")
        values = None
        if displacement is not None:
            try:
                values = np.asarray(displacement, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise SolverBackendError(
                    f"Constraint {index} displacement must contain three numbers."
                ) from exc
            if values.size != 3 or not np.all(np.isfinite(values)):
                raise SolverBackendError(
                    f"Constraint {index} displacement must contain three finite numbers."
                )
        for dof in fixed_dofs:
            value = 0.0 if values is None else float(values[dof])
            boundary_lines.append(f"{set_name}, {dof + 1}, {dof + 1}, {value:.12g}")

    if boundary_lines:
        step_lines.append("*BOUNDARY")
        step_lines.extend(boundary_lines)
    elif not spring_count:
        raise SolverBackendError(
            "No boundary constraints were exported to the assembly deck."
        )

    cload_totals: dict[tuple[int, int], float] = {}
    dload_lines: list[str] = []
    external_nodal_force = np.zeros((total_nodes, 3), dtype=float)
    static_nodal_force = np.zeros((total_nodes, 3), dtype=float)
    follower_loads: list[dict[str, Any]] = []
    part_index_by_token = {p.token: i for i, p in enumerate(parts)}
    for index, load in enumerate(loads, start=1):
        load_type = str(load.get("type", "force") or "force").strip().lower()
        if load_type == "gravity":
            direction = str(load.get("direction", "-Y") or "-Y").strip().upper()
            if direction not in _GRAVITY_DIR_MAP:
                raise SolverBackendError(
                    f"Unsupported gravity direction: {direction!r}."
                )
            acceleration = nonnegative_float(
                load.get("accel", 9810.0),
                label="Gravity acceleration",
            )
            dx, dy, dz = _GRAVITY_DIR_MAP[direction]
            accel_vec = acceleration * np.asarray((dx, dy, dz), dtype=float)
            from pylcss.cae.solver_backends.tet10_geometry import tet_nodal_volume_weights

            # Gravity is a global body force acting on every part in the assembly.
            for target_part in parts:
                dload_lines.append(
                    f"{target_part.element_set}, GRAV, {acceleration:.12g}, "
                    f"{dx:.1f}, {dy:.1f}, {dz:.1f}"
                )
                quadratic = tet10_connectivity(target_part.mesh) is not None
                pts, cells = (
                    mesh_to_tet10(target_part.mesh, [])
                    if quadratic
                    else mesh_to_tet4(target_part.mesh, [])
                )
                rho = float(
                    target_part.material.get("rho", target_part.material.get("density", 7.85e-9))
                )
                nodal_vol = tet_nodal_volume_weights(pts, cells)
                node_slice = slice(target_part.node_start, target_part.node_start + target_part.node_count)
                grav_f = (nodal_vol * rho)[:, None] * accel_vec[None, :]
                external_nodal_force[node_slice] += grav_f
                static_nodal_force[node_slice] += grav_f
            continue

        if load_type == "rotational_velocity":
            from pylcss.cae.solver_backends.calculix_deck import centrif_dload_line, rotational_nodal_loads

            # A spinning assembly turns as one body about the same axis.
            for target_part in parts:
                dload_lines.append(centrif_dload_line(target_part.element_set, load))
                rho = float(
                    target_part.material.get("rho", target_part.material.get("density", 7.85e-9))
                )
                node_slice = slice(target_part.node_start, target_part.node_start + target_part.node_count)
                external_nodal_force[node_slice] += rotational_nodal_loads(target_part.mesh, load, rho)
                follower_loads.append(
                    {
                        "type": "rotational_velocity",
                        "part_index": part_index_by_token[target_part.token],
                        "load": dict(load),
                        "rho": rho,
                    }
                )
            continue
        if load_type == "moment" and str(load.get("behavior") or "Deformable") == "Rigid":
            raise SolverBackendError(
                f"{load.get('name') or f'Load {index}'}: a rigid moment works in single-part studies."
            )

        part = _part_for_record(load, parts, f"Load {index}")
        if load_type == "force":
            geometries = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geometries:
                local_nodes = nodes_matching_geometries(part.mesh, geometries)
            elif condition:
                local_nodes = nodes_matching_condition(
                    part.mesh,
                    condition,
                    warnings,
                    label=f"Force load {index}",
                )
            else:
                raise SolverBackendError(
                    f"Force load {index} has no selected geometry or condition."
                )
            if local_nodes.size == 0:
                raise SolverBackendError(
                    f"Force load {index} did not match any mesh nodes. Review the "
                    "named selection and component mesh."
                )
            force = load_vector(load)
            nodal_map, used_area = _force_load_nodal_vectors(
                part.mesh, local_nodes + 1, geometries, force
            )
            _add_cload_map(cload_totals, nodal_map, node_offset=part.node_start)
            for local_node, nodal_force in nodal_map.items():
                external_nodal_force[part.node_start + int(local_node)] += nodal_force
                static_nodal_force[part.node_start + int(local_node)] += nodal_force
            if used_area:
                warnings.append(
                    f"Force load {index} distributed by tributary surface area "
                    f"over {len(nodal_map)} selected mesh nodes on {part.name}."
                )
        elif load_type in ("bearing_load", "bearing"):
            geometries = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geometries:
                local_nodes = nodes_matching_geometries(part.mesh, geometries)
            elif condition:
                local_nodes = nodes_matching_condition(
                    part.mesh,
                    condition,
                    warnings,
                    label=f"Bearing load {index}",
                )
            else:
                raise SolverBackendError(
                    f"Bearing load {index} has no selected cylindrical geometry or condition."
                )
            if local_nodes.size == 0:
                raise SolverBackendError(
                    f"Bearing load {index} did not match any mesh nodes. Review the "
                    "named selection and component mesh."
                )
            force = load_vector(load)
            nodal_map = _bearing_load_nodal_vectors(
                part.mesh, local_nodes + 1, geometries, force, index, warnings=warnings
            )
            _add_cload_map(cload_totals, nodal_map, node_offset=part.node_start)
            for local_node, nodal_force in nodal_map.items():
                external_nodal_force[part.node_start + int(local_node)] += nodal_force
                static_nodal_force[part.node_start + int(local_node)] += nodal_force
        elif load_type == "moment":
            geometries = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geometries:
                local_nodes = nodes_matching_geometries(part.mesh, geometries)
            elif condition:
                local_nodes = nodes_matching_condition(
                    part.mesh,
                    condition,
                    warnings,
                    label=f"Moment load {index}",
                )
            else:
                raise SolverBackendError(
                    f"Moment load {index} has no selected face geometry or condition."
                )
            if local_nodes.size == 0:
                raise SolverBackendError(
                    f"Moment load {index} did not match any mesh nodes. Review the "
                    "named selection and component mesh."
                )
            moment = load_vector(load)
            nodal_map = _moment_load_nodal_vectors(
                part.mesh, local_nodes + 1, geometries, moment, index, warnings=warnings
            )
            _add_cload_map(cload_totals, nodal_map, node_offset=part.node_start)
            for local_node, nodal_force in nodal_map.items():
                external_nodal_force[part.node_start + int(local_node)] += nodal_force
                static_nodal_force[part.node_start + int(local_node)] += nodal_force
        elif load_type == "pressure":
            geometries = dict_geometries(load)
            faces = tet_face_sets_for_geometries(part.mesh, geometries)
            if not faces:
                raise SolverBackendError(
                    f"Pressure load {index} did not match an external face on "
                    f"component {part.name!r}."
                )
            set_name = f"PRESS_{index}_{part.token}"[:72]
            model_lines.append(f"*SURFACE, NAME={set_name}, TYPE=ELEMENT")
            model_lines.extend(
                f"{part.element_start + element_id}, S{face_id}"
                for element_id, face_id in faces
            )
            pressure = finite_float(
                load.get("pressure", load.get("magnitude", 0.0)),
                label=f"Pressure load {index} magnitude",
            )
            dload_lines.append(f"{set_name}, P, {pressure:.12g}")
            if abs(pressure) > 1e-12:
                from pylcss.cae.solver_backends.tet10_geometry import inward_face_quadrature

                nodes, shape_values, vectors = inward_face_quadrature(part.mesh, faces)
                local_p = np.einsum("eqd,qa->ead", vectors, shape_values) * pressure
                np.add.at(external_nodal_force, nodes + part.node_start, local_p)
                follower_loads.append(
                    {
                        "type": "pressure",
                        "part_index": part_index_by_token[part.token],
                        "faces": list(faces),
                        "pressure": pressure,
                    }
                )
        else:
            warnings.append(f"Unsupported CalculiX load type: {load_type}")

    rotate_cloads_for_transforms(cload_totals, node_transforms)
    cload_lines = _aggregate_cload_lines(cload_totals)
    if cload_lines:
        step_lines.append("*CLOAD")
        step_lines.extend(cload_lines)
    if dload_lines:
        step_lines.append("*DLOAD")
        step_lines.extend(dload_lines)
    if not cload_lines and not dload_lines:
        driven = any(
            constraint.get("displacement") is not None
            and any(
                abs(float(constraint["displacement"][dof])) > 1.0e-15
                for dof in constraint.get("fixed_dofs", (0, 1, 2))
            )
            for constraint in constraints
        )
        if not driven:
            raise SolverBackendError(
                "No external loads or non-zero prescribed displacements were "
                "exported to the assembly deck."
            )
    step_lines.extend(
        [
            "*NODE FILE",
            "U, RF",
            "*EL FILE",
            _el_file_outputs(analysis_type),
            "*END STEP",
        ]
    )
    if force_incremented:
        step_lines[-1:-1] = ["*CONTACT FILE", "CDIS, CSTR"]
    constrained_node_ids = np.flatnonzero(constrained_dofs.any(axis=1)).astype(int)
    return (
        model_lines,
        step_lines,
        constrained_node_ids,
        constrained_dofs,
        external_nodal_force,
        static_nodal_force,
        support_masks,
        follower_loads,
        elastic_records,
    )


def prepare_calculix_assembly(
    components: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    warnings: list[str],
    *,
    analysis_type: str,
    connection_mode: str,
    connection_tolerance_mm: float,
    contact_friction: float = 0.0,
    contact_stiffness: float = 0.0,
    contact_pairs: list[dict[str, Any]] | None = None,
    contact_options: ContactOptions | None = None,
    step_controls: dict[str, Any] | None = None,
    sample_clearance: bool = False,
) -> PreparedAssembly:
    """Validate components and build a bonded or contacting CalculiX assembly deck."""
    if len(components) < 2:
        raise SolverBackendError(
            "A multi-component study requires at least two FEA Component inputs."
        )
    try:
        tolerance = float(connection_tolerance_mm)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError("Connection tolerance must be numeric.") from exc
    disconnected = connection_mode == "None (Disconnected)" and not any(
        isinstance(pair, dict) and pair.get("type") != "None" for pair in contact_pairs or []
    )
    if not math.isfinite(tolerance) or (tolerance < 0.0 if disconnected else tolerance <= 0.0):
        raise SolverBackendError(
            "Connection tolerance must be finite and greater than zero."
        )

    layouts: list[PartLayout] = []
    point_blocks: list[np.ndarray] = []
    cell_blocks: list[np.ndarray] = []
    names: set[str] = set()
    tokens: set[str] = set()
    expected_order: int | None = None
    node_start = 0
    element_start = 0
    for index, component in enumerate(components, start=1):
        if not isinstance(component, dict) or component.get("type") != "fea_component":
            raise SolverBackendError(
                f"Component input {index} is not an FEA Component result."
            )
        name = str(component.get("name") or "").strip()
        mesh = component.get("mesh")
        material = component.get("material")
        if not name:
            raise SolverBackendError(f"Component input {index} has no name.")
        if name.casefold() in names:
            raise SolverBackendError(f"Duplicate component name: {name!r}.")
        if not isinstance(material, dict):
            raise SolverBackendError(f"Component {name!r} has no valid material.")
        validate_isotropic_material(
            material,
            require_yield=analysis_type == "Nonlinear (Plastic)" and material.get("plastic", True),
        )
        quadratic = tet10_connectivity(mesh) is not None
        if quadratic:
            points, cells = mesh_to_tet10(mesh, warnings, check_jacobians=True)
            order = 10
        else:
            points, cells = mesh_to_tet4(mesh, warnings)
            order = 4
        if expected_order is None:
            expected_order = order
        elif order != expected_order:
            raise SolverBackendError(
                "All components in one assembly must use the same tetrahedron "
                "order (all Tet or all Tet10)."
            )
        token = _safe_token(name, index)
        base_token = token
        collision = 0
        while token in tokens:
            collision += 1
            suffix = f"_{index}_{collision}"
            token = base_token[: 48 - len(suffix)] + suffix
        tokens.add(token)
        names.add(name.casefold())
        point_blocks.append(points.T)
        cell_blocks.append(cells.T + node_start)
        layouts.append(
            PartLayout(
                name=name,
                token=token,
                mesh=mesh,
                material=material,
                node_start=node_start,
                node_count=points.shape[0],
                element_start=element_start,
                element_count=cells.shape[0],
                element_set=f"EL_{token}"[:72],
                surface_name=f"SURF_{token}"[:72],
            )
        )
        node_start += points.shape[0]
        element_start += cells.shape[0]

    combined = CombinedMesh(
        np.hstack(point_blocks),
        np.hstack(cell_blocks),
    )
    connection_lines, connection_reports = _build_connections(
        layouts,
        tolerance=tolerance,
        connection_mode=connection_mode,
        warnings=warnings,
        contact_friction=contact_friction,
        contact_stiffness=contact_stiffness,
        contact_pairs=contact_pairs,
        contact_options=contact_options,
        sample_clearance=sample_clearance,
    )
    connection_types = {report["type"] for report in connection_reports}
    is_contact = bool(connection_types - {"bonded_tie"})
    (
        model_lines,
        step_lines,
        constrained_node_ids,
        constrained_dofs,
        external_nodal_force,
        static_nodal_force,
        support_masks,
        follower_loads,
        elastic_records,
    ) = _build_assembly_sets_and_step(
        layouts,
        node_start,
        element_start,
        constraints,
        loads,
        warnings,
        analysis_type,
        step_controls=step_controls,
        force_incremented=is_contact,
    )
    if not connection_types:
        assembly_model = "disconnected"
    elif len(connection_types) > 1:
        assembly_model = "mixed_connections"
    else:
        assembly_model = {
            "bonded_tie": "automatic_bonded_tie",
            "frictionless_contact": "frictionless_contact",
            "frictional_contact": "frictional_contact",
        }[next(iter(connection_types))]

    element_type = "C3D10" if expected_order == 10 else "C3D4"
    lines = [
        "*HEADING",
        f"PyLCSS CalculiX assembly ({assembly_model}, {analysis_type})",
        "*NODE",
    ]
    for node_id, xyz in enumerate(combined.p.T, start=1):
        lines.append(f"{node_id}, {xyz[0]:.12g}, {xyz[1]:.12g}, {xyz[2]:.12g}")
    for part, cells in zip(layouts, cell_blocks):
        lines.append(f"*ELEMENT, TYPE={element_type}, ELSET={part.element_set}")
        for local_index, connectivity in enumerate(cells.T, start=1):
            element_id = part.element_start + local_index
            node_ids = ", ".join(str(int(value) + 1) for value in connectivity)
            lines.append(f"{element_id}, {node_ids}")
        lines.extend(
            _material_block(
                part.material,
                include_plasticity=(
                    analysis_type == "Nonlinear (Plastic)" and part.material.get("plastic", True)
                ),
                material_name=f"MAT_{part.token}"[:72],
                element_set=part.element_set,
            )
        )
    lines.extend(connection_lines)
    lines.extend(model_lines)
    lines.extend(step_lines)
    return PreparedAssembly(
        deck="\n".join(lines) + "\n",
        mesh=combined,
        parts=tuple(layouts),
        connections=tuple(connection_reports),
        constrained_node_ids=constrained_node_ids,
        constrained_dofs=constrained_dofs,
        external_nodal_force=external_nodal_force,
        assembly_model=assembly_model,
        support_masks=tuple(support_masks),
        analysis_type=analysis_type,
        static_nodal_force=static_nodal_force,
        follower_loads=tuple(follower_loads),
        elastic_supports=tuple(elastic_records),
    )


def assembly_result_summary(
    result: dict[str, Any],
    prepared: PreparedAssembly,
) -> dict[str, Any]:
    """Add per-component mass, equilibrium, FoS, and peak-response summaries."""
    n_total_nodes = int(prepared.mesh.p.shape[1])
    stress = np.asarray(result.get("stress", []), dtype=float)
    displacement = np.asarray(result.get("displacement", []), dtype=float)
    if displacement.size == 3 * n_total_nodes:
        displacement = displacement.reshape((-1, 3))
    else:
        displacement = np.zeros((n_total_nodes, 3), dtype=float)
    element_volumes = np.asarray(result.get("element_volumes", []), dtype=float)
    nodal_force = np.asarray(result.get("nodal_force", []), dtype=float)
    constrained = np.asarray(prepared.constrained_node_ids, dtype=int)
    constrained_dofs = np.asarray(prepared.constrained_dofs, dtype=bool)
    ext_force = np.asarray(prepared.external_nodal_force, dtype=float)
    coords = np.asarray(prepared.mesh.p, dtype=float).T
    eq_coords = (
        coords + displacement
        if str(prepared.analysis_type) != "Linear"
        else coords
    )
    if (
        str(prepared.analysis_type) != "Linear"
        and prepared.follower_loads
        and prepared.static_nodal_force is not None
        and prepared.static_nodal_force.shape == (n_total_nodes, 3)
    ):
        from pylcss.cae.solver_backends.calculix_deck import rotational_nodal_loads
        from pylcss.cae.solver_backends.tet10_geometry import inward_face_quadrature

        ext_force = np.asarray(prepared.static_nodal_force, dtype=float).copy()
        for fload in prepared.follower_loads:
            fpart = prepared.parts[int(fload["part_index"])]
            ns = slice(fpart.node_start, fpart.node_start + fpart.node_count)
            part_eq = eq_coords[ns]
            if fload["type"] == "pressure":
                nodes, shape_values, vectors = inward_face_quadrature(
                    fpart.mesh, fload["faces"], points_override=part_eq
                )
                local_p = np.einsum("eqd,qa->ead", vectors, shape_values) * float(fload["pressure"])
                np.add.at(ext_force, nodes + fpart.node_start, local_p)
            elif fload["type"] == "rotational_velocity":
                ext_force[ns] += rotational_nodal_loads(
                    fpart.mesh, fload["load"], float(fload["rho"]), coords=part_eq
                )
    applied_force = (
        ext_force.sum(axis=0)
        if ext_force.shape == (n_total_nodes, 3)
        else np.zeros(3, dtype=float)
    )
    support_reactions: list[dict[str, Any]] = []
    reaction_moment = np.zeros(3, dtype=float)
    if nodal_force.shape == (n_total_nodes, 3) and prepared.support_masks:
        support_reactions, reaction_force, reaction_moment, _ = compute_support_reactions(
            eq_coords,
            nodal_force,
            ext_force if ext_force.shape == (n_total_nodes, 3) else None,
            list(prepared.support_masks),
        )
    elif (
        nodal_force.shape == (n_total_nodes, 3)
        and constrained_dofs.shape == (n_total_nodes, 3)
        and constrained_dofs.any()
    ):
        direct_fixed = (
            np.where(constrained_dofs, ext_force, 0.0).sum(axis=0)
            if ext_force.shape == (n_total_nodes, 3)
            else np.zeros(3, dtype=float)
        )
        net_rx = np.where(
            constrained_dofs,
            nodal_force - (ext_force if ext_force.shape == (n_total_nodes, 3) else 0.0),
            0.0,
        )
        reaction_force = np.where(constrained_dofs, nodal_force, 0.0).sum(axis=0) - direct_fixed
        reaction_moment = np.cross(eq_coords, net_rx).sum(axis=0)
    else:
        reaction_force = np.zeros(3, dtype=float)

    for erec in prepared.elastic_supports:
        spring_forces, spring_nodes = elastic_support_reaction(
            erec["springs"], displacement, eq_coords
        )
        f_vec = spring_forces.sum(axis=0)
        m_vec = np.cross(eq_coords, spring_forces).sum(axis=0)
        centroid = eq_coords[spring_nodes].mean(axis=0)
        m_centroid = m_vec - np.cross(centroid, f_vec)
        reaction_force = reaction_force + f_vec
        reaction_moment = reaction_moment + m_vec
        support_reactions.append(
            {
                "name": str(erec["name"]),
                "support_type": "Elastic Support",
                "node_count": int(spring_nodes.size),
                "fx": float(f_vec[0]),
                "fy": float(f_vec[1]),
                "fz": float(f_vec[2]),
                "resultant_n": float(np.linalg.norm(f_vec)),
                "mx": float(m_vec[0]),
                "my": float(m_vec[1]),
                "mz": float(m_vec[2]),
                "resultant_moment_nmm": float(np.linalg.norm(m_vec)),
                "centroid": [float(v) for v in centroid],
                "mx_centroid": float(m_centroid[0]),
                "my_centroid": float(m_centroid[1]),
                "mz_centroid": float(m_centroid[2]),
                "resultant_moment_centroid_nmm": float(np.linalg.norm(m_centroid)),
                "shared_dofs": False,
            }
        )

    applied_magnitude = float(np.linalg.norm(applied_force))
    reaction_magnitude = float(np.linalg.norm(reaction_force))
    residual_force = applied_force + reaction_force
    residual_magnitude = float(np.linalg.norm(residual_force))
    # A pure moment has no resultant force; the sum of the nodal load sizes
    # then scales the residual instead of a near-zero resultant.
    nodal_load_scale = (
        float(np.linalg.norm(ext_force, axis=1).sum())
        if ext_force.ndim == 2 and ext_force.size
        else 0.0
    )
    if nodal_load_scale <= 1e-9:
        nodal_load_scale = sum(row["resultant_n"] for row in support_reactions)
    ref_mag = max(applied_magnitude, reaction_magnitude, nodal_load_scale, 1e-12)
    equilibrium_error_pct = (
        float((residual_magnitude / ref_mag) * 100.0) if ref_mag > 1e-9 else 0.0
    )
    equilibrium_balanced = bool(equilibrium_error_pct < 1.0)
    applied_moment, residual_moment, moment_equilibrium_error_pct = (
        compute_moment_equilibrium(
            eq_coords,
            ext_force if ext_force.shape == (n_total_nodes, 3) else None,
            reaction_moment,
            sum(row["resultant_moment_nmm"] for row in support_reactions),
        )
    )

    summaries: list[dict[str, Any]] = []
    total_mass = 0.0
    minimum_safety_factor: float | None = None
    stress_tensor = np.asarray(result.get("stress_tensor", []), dtype=float)
    has_tensor = stress_tensor.ndim == 2 and stress_tensor.shape == (n_total_nodes, 6)
    any_sf = any(
        float(p.material.get("yield_strength", 0.0) or 0.0) > 0.0
        or (
            str(p.material.get("failure_criterion") or "").endswith("(Brittle)")
            and float(p.material.get("tensile_strength", 0.0) or 0.0) > 0.0
        )
        for p in prepared.parts
    )
    nodal_safety: np.ndarray | None = (
        np.full(n_total_nodes, np.nan, dtype=float)
        if any_sf and stress.size == n_total_nodes
        else None
    )
    for part in prepared.parts:
        node_slice = slice(part.node_start, part.node_start + part.node_count)
        element_slice = slice(
            part.element_start,
            part.element_start + part.element_count,
        )
        volume = (
            float(np.sum(element_volumes[element_slice]))
            if element_volumes.size >= part.element_start + part.element_count
            else 0.0
        )
        density = float(
            part.material.get("rho", part.material.get("density", 0.0)) or 0.0
        )
        mass = volume * density
        total_mass += mass
        part_stress = (
            stress[node_slice]
            if stress.size >= part.node_start + part.node_count
            else np.zeros(part.node_count, dtype=float)
        )
        peak_stress = float(np.max(part_stress)) if part_stress.size else 0.0
        peak_displacement = float(
            np.max(np.linalg.norm(displacement[node_slice], axis=1))
        )
        yield_strength = float(part.material.get("yield_strength", 0.0) or 0.0)
        criterion = str(part.material.get("failure_criterion") or "Von Mises (Ductile)")
        is_brittle = (
            criterion.endswith("(Brittle)")
            and has_tensor
            and float(part.material.get("tensile_strength", 0.0) or 0.0) > 0.0
        )
        if is_brittle:
            part_sf_field, safety_factor = brittle_safety_factor(
                stress_tensor[node_slice], part.material
            )
            if nodal_safety is not None:
                nodal_safety[node_slice] = part_sf_field
        else:
            if nodal_safety is not None and yield_strength > 0.0:
                nodal_safety[node_slice] = np.where(
                    part_stress > 1e-12,
                    np.clip(yield_strength / np.maximum(part_stress, 1e-12), 0.01, 100.0),
                    100.0,
                )
            safety_factor = (
                yield_strength / peak_stress
                if yield_strength > 0.0 and peak_stress > 1e-12
                else None
            )
        if safety_factor is not None:
            minimum_safety_factor = (
                safety_factor
                if minimum_safety_factor is None
                else min(minimum_safety_factor, safety_factor)
            )
        summaries.append(
            {
                "name": part.name,
                "material": str(part.material.get("name") or "Material"),
                "nodes": part.node_count,
                "elements": part.element_count,
                "volume_mm3": volume,
                "mass_tonne": mass,
                "peak_displacement_mm": peak_displacement,
                "peak_stress_mpa": peak_stress,
                "yield_safety_factor": safety_factor,
                "safety_factor_basis": criterion if is_brittle else "Von Mises (Ductile)",
            }
        )
    return {
        "mass": total_mass,
        "applied_force": applied_force,
        "applied_magnitude": applied_magnitude,
        "reaction_force": reaction_force,
        "reaction_magnitude": reaction_magnitude,
        "residual_force": residual_force,
        "residual_magnitude": residual_magnitude,
        "equilibrium_error_pct": equilibrium_error_pct,
        "equilibrium_balanced": equilibrium_balanced,
        "applied_moment": applied_moment,
        "reaction_moment": reaction_moment,
        "residual_moment": residual_moment,
        "moment_residual_nmm": float(np.linalg.norm(residual_moment)),
        "moment_equilibrium_error_pct": moment_equilibrium_error_pct,
        "support_reactions": support_reactions,
        "reaction_node_ids": constrained,
        "components": summaries,
        "connections": list(prepared.connections),
        "component_count": len(prepared.parts),
        "connection_count": len(prepared.connections),
        "safety_factor": nodal_safety,
        "min_safety_factor": minimum_safety_factor,
        "minimum_yield_safety_factor": minimum_safety_factor,
        "assembly_model": prepared.assembly_model,
    }


__all__ = [
    "CombinedMesh",
    "ContactOptions",
    "DEFAULT_PAIR_TYPE",
    "PAIR_CONNECTION_TYPES",
    "PartLayout",
    "PreparedAssembly",
    "assembly_result_summary",
    "prepare_calculix_assembly",
]
