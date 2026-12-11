# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""FreeCAD-free mesh morphing, Jacobian repair, and STL export for Shape & Size Optimization.

All transformations operate directly on Tet4 / Tet10 finite-element meshes using
NumPy and SciPy (BSD-3-Clause), with optional C²-smooth coupling across touching
multi-body assembly interfaces so mated parts stay conformal without unioning.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.mesh import tet10_connectivity
from pylcss.cae.solver_backends.selection import nodes_matching_condition
from pylcss.cae.solver_backends.tet10_geometry import (
    jacobian_ratio_bounds,
    straighten_folded_tet10,
    tet10_geometry_stamp,
    valid_jacobians,
)

from .settings import StudyError


AXES_OPTIONS = ("X", "Y", "Z", "XY", "YZ", "XZ", "XYZ")
DIRECTION_OPTIONS = (
    "±X (Symmetric)",
    "±Y (Symmetric)",
    "±Z (Symmetric)",
    "+X",
    "-X",
    "+Y",
    "-Y",
    "+Z",
    "-Z",
    "Outward Normal",
)
FFD_REGION_OPTIONS = (
    "All",
    "Center",
    "Top (+Z)",
    "Bottom (-Z)",
    "Left (-Y)",
    "Right (+Y)",
    "Front (+X)",
    "Back (-X)",
)
SYMMETRY_OPTIONS = ("None", "X", "Y", "Z")


@dataclass
class SurfaceInfo:
    """Outward-oriented boundary triangles and unit vertex normals of a solid mesh."""

    triangles: np.ndarray  # (F, 3) corner vertex indices
    surface_nodes: np.ndarray  # sorted unique boundary node indices (corners + midside on surface)
    vertex_normals: np.ndarray  # (N, 3) unit outward normals (zero for interior nodes)
    bbox_min: np.ndarray  # (3,)
    bbox_max: np.ndarray  # (3,)
    diag: float


def wendland_c2(distances: np.ndarray, radius: float) -> np.ndarray:
    """Compactly supported C² Wendland kernel in [0, 1]."""
    if radius <= 1e-12:
        return (distances <= 1e-12).astype(float)
    r = np.clip(np.asarray(distances, dtype=float) / float(radius), 0.0, 1.0)
    one_minus = 1.0 - r
    w = (one_minus**4) * (4.0 * r + 1.0)
    w[r >= 1.0] = 0.0
    return w


def mesh_points_nx3(mesh: Any) -> np.ndarray:
    """Return a contiguous ``(N, 3)`` float64 copy of mesh node coordinates."""
    return np.ascontiguousarray(np.asarray(mesh.p, dtype=float).T, dtype=np.float64)


def mesh_corner_cells(mesh: Any) -> np.ndarray:
    """Return ``(E, 4)`` integer corner tetrahedron connectivity."""
    t = np.asarray(mesh.t, dtype=int)
    if t.ndim != 2 or t.shape[0] < 4:
        raise StudyError("Shape & Size Optimization requires tetrahedral solid meshes (Tet4 or Tet10).")
    return np.ascontiguousarray(t[:4].T, dtype=int)


def clone_mesh_with_points(base_mesh: Any, points_nx3: np.ndarray) -> Any:
    """Clone *base_mesh* with updated ``(N, 3)`` node coordinates while preserving node IDs."""
    new_p = np.ascontiguousarray(np.asarray(points_nx3, dtype=np.float64).T)
    if new_p.shape != np.asarray(base_mesh.p).shape:
        raise StudyError(
            f"Morphed coordinate shape {new_p.shape} does not match base mesh {np.asarray(base_mesh.p).shape}."
        )
    clone = copy.copy(base_mesh)
    # skfem MeshTet / MeshTet2 store coordinates in ``doflocs`` and expose ``p`` as a property.
    if hasattr(clone, "doflocs"):
        object.__setattr__(clone, "doflocs", new_p)
    else:
        setattr(clone, "p", new_p)
    # Clear stale CAD projection & Jacobian caches so morphed coordinates are validated cleanly.
    for stale_attr in (
        "_geometry_selection_cache",
        "tet10_jacobians_verified",
        "quality_report",
    ):
        if hasattr(clone, stale_attr):
            try:
                setattr(clone, stale_attr, None)
            except Exception:
                pass
    try:
        setattr(clone, "cad_face_selection_by_facets", False)
    except Exception:
        pass
    try:
        setattr(clone, "enable_geometry_selection_cache", False)
    except Exception:
        pass
    return clone


def extract_surface_info(mesh: Any) -> SurfaceInfo:
    """Extract outward-oriented boundary triangles and smooth outward vertex normals."""
    pts = mesh_points_nx3(mesh)
    cells4 = mesh_corner_cells(mesh)
    n_nodes = pts.shape[0]

    # Each tet (a, b, c, d) has 4 triangular faces and an opposite 4th vertex.
    face_specs = ((0, 1, 2, 3), (0, 3, 1, 2), (1, 3, 2, 0), (2, 3, 0, 1))
    all_faces = np.vstack([cells4[:, [i, j, k]] for i, j, k, _ in face_specs])
    all_opp = np.concatenate([cells4[:, opp] for _, _, _, opp in face_specs])

    sorted_faces = np.sort(all_faces, axis=1)
    _, first_idx, counts = np.unique(
        sorted_faces, axis=0, return_index=True, return_counts=True
    )
    boundary_idx = first_idx[counts == 1]
    tris = all_faces[boundary_idx].copy()
    opp = all_opp[boundary_idx]

    # Orient every boundary triangle outward (away from the opposite interior vertex).
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    to_opp = pts[opp] - v0
    inward = np.einsum("ij,ij->i", cross, to_opp) > 0.0
    if np.any(inward):
        tris[inward, 1], tris[inward, 2] = tris[inward, 2], tris[inward, 1].copy()
        cross[inward] = -cross[inward]

    # Area-weighted outward unit vertex normals on corner vertices.
    normals = np.zeros((n_nodes, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(normals, tris[:, col], cross)

    # Propagate surface membership and normals to Tet10 edge midside nodes lying on boundary edges.
    surface_mask = np.zeros(n_nodes, dtype=bool)
    surface_mask[tris.ravel()] = True
    tet10 = tet10_connectivity(mesh)
    if tet10 is not None:
        cells10 = tet10.T
        edges = ((0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9))
        # Build hashable sorted boundary edge set from boundary triangles.
        e0 = np.sort(tris[:, [0, 1]], axis=1)
        e1 = np.sort(tris[:, [1, 2]], axis=1)
        e2 = np.sort(tris[:, [2, 0]], axis=1)
        bedges = np.unique(np.vstack([e0, e1, e2]), axis=0)
        stride = int(n_nodes) + 1
        bedge_keys = bedges[:, 0].astype(np.int64) * stride + bedges[:, 1].astype(np.int64)
        bedge_keys.sort()
        for a, b, mid in edges:
            lo = np.minimum(cells10[:, a], cells10[:, b]).astype(np.int64)
            hi = np.maximum(cells10[:, a], cells10[:, b]).astype(np.int64)
            keys = lo * stride + hi
            pos = np.searchsorted(bedge_keys, keys)
            on_surface = (pos < bedge_keys.size) & (bedge_keys[np.minimum(pos, bedge_keys.size - 1)] == keys)
            if np.any(on_surface):
                mid_nodes = cells10[on_surface, mid]
                surface_mask[mid_nodes] = True
                avg_n = normals[cells10[on_surface, a]] + normals[cells10[on_surface, b]]
                np.add.at(normals, mid_nodes, avg_n)

    norms = np.linalg.norm(normals, axis=1)
    nonzero = norms > 1e-12
    normals[nonzero] /= norms[nonzero, None]

    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    return SurfaceInfo(
        triangles=tris,
        surface_nodes=np.flatnonzero(surface_mask).astype(int),
        vertex_normals=normals,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        diag=max(diag, 1e-6),
    )


def evaluate_region_mask(points_nx3: np.ndarray, region_filter: str) -> np.ndarray:
    """Return a boolean ``(N,)`` node mask for a coordinate expression like ``'z > -60'``."""
    expr = str(region_filter or "").strip()
    n = points_nx3.shape[0]
    if not expr:
        return np.ones(n, dtype=bool)
    proxy = SimpleNamespace(p=points_nx3.T)
    ids = nodes_matching_condition(proxy, expr, label="Shape region filter")
    mask = np.zeros(n, dtype=bool)
    mask[ids] = True
    return mask


def _default_blend_radius(surface: SurfaceInfo, blend_radius_mm: float) -> float:
    val = float(blend_radius_mm or 0.0)
    if val > 0.0:
        return val
    return max(0.18 * surface.diag, 5.0)


def compute_region_weights(
    base_coords_list: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    target_idx: int,
    *,
    region_filter: str = "",
    blend_radius_mm: float = 0.0,
    coupled: bool = False,
    rigid_neighbors: bool = False,
) -> list[np.ndarray]:
    """Compute smooth C² ``[0, 1]`` influence weights across all components.

    With *rigid_neighbors*, bodies touching a fully weighted target get weight 1 everywhere so
    an affine morph (scaling) moves them as a whole instead of shearing them with a falloff.
    """
    n_parts = len(base_coords_list)
    weights = [np.zeros(pts.shape[0], dtype=np.float64) for pts in base_coords_list]
    pts_target = base_coords_list[target_idx]
    radius = _default_blend_radius(surfaces[target_idx], blend_radius_mm)

    seed_mask = evaluate_region_mask(pts_target, region_filter)
    if not np.any(seed_mask):
        return weights

    if np.all(seed_mask):
        weights[target_idx][:] = 1.0
        seed_pts = pts_target
    else:
        weights[target_idx][seed_mask] = 1.0
        seed_pts = pts_target[seed_mask]
        outside = ~seed_mask
        if np.any(outside):
            tree = cKDTree(seed_pts)
            dist, _ = tree.query(pts_target[outside], workers=1)
            weights[target_idx][outside] = wendland_c2(dist, radius)

    if coupled and n_parts > 1:
        # Use boundary nodes of the active target region so coupling radiates cleanly from the interface.
        surf_target = surfaces[target_idx].surface_nodes
        active_surf = surf_target[weights[target_idx][surf_target] > 0.5]
        ref_pts = pts_target[active_surf] if active_surf.size > 0 else seed_pts
        tree = cKDTree(ref_pts)
        touch_tol = max(0.02 * surfaces[target_idx].diag, 0.5)
        for j in range(n_parts):
            if j == target_idx:
                continue
            dist, _ = tree.query(base_coords_list[j], workers=1)
            if rigid_neighbors and np.all(seed_mask) and float(dist.min()) <= touch_tol:
                weights[j][:] = 1.0
            else:
                weights[j] = wendland_c2(dist, radius)
    return weights


def _axes_indices(axes: str) -> list[int]:
    token = str(axes or "XYZ").strip().upper()
    out = [idx for idx, ch in enumerate("XYZ") if ch in token]
    return out or [0, 1, 2]


def _apply_symmetry_delta(
    coords: np.ndarray,
    delta: np.ndarray,
    symmetry_plane: str,
    center: np.ndarray,
) -> np.ndarray:
    """Enforce zero normal shift on a symmetry plane when requested."""
    sym = str(symmetry_plane or "None").strip().upper()
    if sym not in {"X", "Y", "Z"}:
        return delta
    axis = "XYZ".index(sym)
    out = delta.copy()
    span = max(float(np.ptp(coords[:, axis])), 1.0)
    on_plane = np.abs(coords[:, axis] - center[axis]) <= 1e-4 * span
    out[on_plane, axis] = 0.0
    return out


def morph_region_scale(
    base_coords_list: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    target_idx: int,
    scale_factor: float,
    *,
    axes: str = "YZ",
    region_filter: str = "",
    blend_radius_mm: float = 0.0,
    coupled: bool = True,
    frozen_masks: Sequence[np.ndarray] | None = None,
    freeze_untargeted_bc: bool = False,
) -> list[np.ndarray]:
    """Return displacement deltas scaling *target_idx* (and coupled neighbors) along *axes*."""
    deltas = [np.zeros_like(pts) for pts in base_coords_list]
    if abs(float(scale_factor) - 1.0) <= 1e-12:
        return deltas

    protected = None
    if freeze_untargeted_bc and frozen_masks is not None:
        fixed_points = [pts[mask] for pts, mask in zip(base_coords_list, frozen_masks) if np.any(mask)]
        if fixed_points:
            protected = cKDTree(np.concatenate(fixed_points))
    radius = _default_blend_radius(surfaces[target_idx], blend_radius_mm)
    weights = compute_region_weights(
        base_coords_list,
        surfaces,
        target_idx,
        region_filter=region_filter,
        blend_radius_mm=blend_radius_mm,
        coupled=coupled,
        rigid_neighbors=not freeze_untargeted_bc,
    )
    w_target = weights[target_idx]
    w_sum = float(np.sum(w_target))
    if w_sum <= 1e-12:
        return deltas

    # Weighted centroid of the scaled region so scaling expands symmetrically around its center.
    centroid = np.sum(base_coords_list[target_idx] * w_target[:, None], axis=0) / w_sum
    ax_ids = _axes_indices(axes)
    factor_minus_one = float(scale_factor) - 1.0

    for j, (pts, w) in enumerate(zip(base_coords_list, weights)):
        if protected is not None:
            distance, _ = protected.query(pts, workers=1)
            # Use the same attenuation field on both sides of a mating interface.
            w = w * (1.0 - wendland_c2(distance, radius))
        active = w > 1e-12
        if not np.any(active):
            continue
        d = np.zeros_like(pts)
        for ax in ax_ids:
            d[active, ax] = factor_minus_one * w[active] * (pts[active, ax] - centroid[ax])
        deltas[j] = d
    return deltas


def morph_face_offset(
    base_coords_list: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    target_idx: int,
    offset_mm: float,
    *,
    direction: str = "±X (Symmetric)",
    region_filter: str = "",
    blend_radius_mm: float = 0.0,
    coupled: bool = False,
    frozen_masks: Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Push/pull exterior faces of *target_idx* along *direction* with smooth volume propagation."""
    deltas = [np.zeros_like(pts) for pts in base_coords_list]
    offset = float(offset_mm)
    if abs(offset) <= 1e-12:
        return deltas

    pts_t = base_coords_list[target_idx]
    surf = surfaces[target_idx]
    radius = _default_blend_radius(surf, blend_radius_mm)
    region_w = compute_region_weights(
        base_coords_list,
        surfaces,
        target_idx,
        region_filter=region_filter,
        blend_radius_mm=radius,
        coupled=coupled,
    )
    wt = region_w[target_idx]
    if float(np.max(wt)) <= 1e-12:
        return deltas

    dir_key = str(direction or "±X (Symmetric)").strip()
    center = 0.5 * (surf.bbox_min + surf.bbox_max)
    s_nodes = surf.surface_nodes
    normals = surf.vertex_normals

    # Symmetric axis thickening/thinning (e.g. "±X (Symmetric)") smoothly offsets +X and -X faces
    # symmetrically about the active region's midplane, preserving interior linear interpolation.
    sym_map = {"±X (Symmetric)": 0, "±Y (Symmetric)": 1, "±Z (Symmetric)": 2}
    if dir_key in sym_map:
        ax = sym_map[dir_key]
        active_pts = pts_t[wt > 0.5]
        if active_pts.size == 0:
            return deltas
        lo = float(active_pts[:, ax].min())
        hi = float(active_pts[:, ax].max())
        half_span = max(0.5 * (hi - lo), 1e-6)
        mid = 0.5 * (lo + hi)
        # Offset of +offset_mm moves each outer face outward by +offset_mm (total thickness +2*offset_mm).
        for j, (pts, w) in enumerate(zip(base_coords_list, region_w)):
            if not np.any(w > 1e-12):
                continue
            rel = np.clip((pts[:, ax] - mid) / half_span, -1.0, 1.0)
            deltas[j][:, ax] = offset * w * rel
        if frozen_masks is not None:
            for j, fmask in enumerate(frozen_masks):
                if j != target_idx and np.any(fmask):
                    deltas[j][fmask] = 0.0
        return deltas

    # Directional face push/pull ("+X", "-X", ..., or "Outward Normal").
    dir_vecs = {
        "+X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
        "+Y": np.array([0.0, 1.0, 0.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "+Z": np.array([0.0, 0.0, 1.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    if dir_key in dir_vecs:
        vec = dir_vecs[dir_key]
        align = normals[s_nodes] @ vec
        face_nodes = s_nodes[(align > 0.55) & (wt[s_nodes] > 0.1)]
        if frozen_masks is not None and np.any(frozen_masks[target_idx]):
            # Do not shift frozen support/load nodes if non-frozen face nodes exist.
            unfrozen = face_nodes[~frozen_masks[target_idx][face_nodes]]
            if unfrozen.size > 0:
                face_nodes = unfrozen
        if face_nodes.size == 0:
            return deltas
        tree = cKDTree(pts_t[face_nodes])
        for j, pts in enumerate(base_coords_list):
            if j != target_idx and not coupled:
                continue
            dist, _ = tree.query(pts, workers=1)
            falloff = wendland_c2(dist, radius)
            if j == target_idx:
                falloff = falloff * wt
            else:
                falloff = falloff * region_w[j]
            deltas[j] = (offset * falloff)[:, None] * vec[None, :]
        if frozen_masks is not None:
            for j, fmask in enumerate(frozen_masks):
                if np.any(fmask):
                    deltas[j][fmask] = 0.0
        return deltas

    # Outward Normal offset on non-frozen surface nodes, smoothed into the volume.
    free_s = s_nodes[wt[s_nodes] > 0.1]
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        free_s = free_s[~frozen_masks[target_idx][free_s]]
    if free_s.size == 0:
        return deltas

    # Compute distance to nearest frozen node so displacement smoothly goes to zero at BCs.
    bc_attenuation = np.ones(pts_t.shape[0], dtype=np.float64)
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        ftree = cKDTree(pts_t[frozen_masks[target_idx]])
        fdist, _ = ftree.query(pts_t, workers=1)
        bc_attenuation = 1.0 - wendland_c2(fdist, max(0.35 * radius, 2.0))

    tree = cKDTree(pts_t[free_s])
    dist, nearest = tree.query(pts_t, workers=1)
    falloff = wendland_c2(dist, radius) * wt * bc_attenuation
    disp_dir = normals[free_s[nearest]]
    deltas[target_idx] = (offset * falloff)[:, None] * disp_dir
    if coupled and len(base_coords_list) > 1:
        for j in range(len(base_coords_list)):
            if j == target_idx:
                continue
            d_other, n_other = tree.query(base_coords_list[j], workers=1)
            f_other = wendland_c2(d_other, radius) * region_w[j]
            deltas[j] = (offset * f_other)[:, None] * normals[free_s[n_other]]
            if frozen_masks is not None and np.any(frozen_masks[j]):
                deltas[j][frozen_masks[j]] = 0.0
    _ = center
    return deltas


def morph_ffd_axis(
    base_coords_list: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    target_idx: int,
    offset_mm: float,
    *,
    axes: str = "X",
    ffd_region: str = "Top (+Z)",
    symmetry_plane: str = "None",
    coupled: bool = False,
    blend_radius_mm: float = 0.0,
    frozen_masks: Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """3D Bernstein/FFD control-box morphing along *axes* over *ffd_region*."""
    deltas = [np.zeros_like(pts) for pts in base_coords_list]
    offset = float(offset_mm)
    if abs(offset) <= 1e-12:
        return deltas

    surf = surfaces[target_idx]
    bmin = surf.bbox_min
    bmax = surf.bbox_max
    span = np.maximum(bmax - bmin, 1e-6)
    mid = 0.5 * (bmin + bmax)
    ax_ids = _axes_indices(axes)
    region = str(ffd_region or "All").strip()

    def _ffd_weight(pts: np.ndarray) -> np.ndarray:
        u = np.clip((pts - bmin) / span, 0.0, 1.0)
        # Quadratic Bernstein basis envelopes along X, Y, Z.
        if region == "Top (+Z)":
            w = u[:, 2] ** 2
        elif region == "Bottom (-Z)":
            w = (1.0 - u[:, 2]) ** 2
        elif region == "Right (+Y)":
            w = u[:, 1] ** 2
        elif region == "Left (-Y)":
            w = (1.0 - u[:, 1]) ** 2
        elif region == "Front (+X)":
            w = u[:, 0] ** 2
        elif region == "Back (-X)":
            w = (1.0 - u[:, 0]) ** 2
        elif region == "Center":
            w = 64.0 * (u[:, 0] * (1.0 - u[:, 0])) * (u[:, 1] * (1.0 - u[:, 1])) * (u[:, 2] * (1.0 - u[:, 2]))
            w = np.clip(w, 0.0, 1.0)
        else:
            w = np.ones(pts.shape[0], dtype=np.float64)
        return w

    pts_t = base_coords_list[target_idx]
    radius = _default_blend_radius(surf, blend_radius_mm)
    bc_att = np.ones(pts_t.shape[0], dtype=np.float64)
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        ftree = cKDTree(pts_t[frozen_masks[target_idx]])
        fdist, _ = ftree.query(pts_t, workers=1)
        bc_att = 1.0 - wendland_c2(fdist, max(0.35 * radius, 2.0))

    wt = _ffd_weight(pts_t) * bc_att
    d_t = np.zeros_like(pts_t)
    for ax in ax_ids:
        # Expand symmetrically outward from part midplane along each selected axis.
        sign_coord = np.clip(2.0 * (pts_t[:, ax] - mid[ax]) / span[ax], -1.0, 1.0)
        d_t[:, ax] = offset * wt * sign_coord
    d_t = _apply_symmetry_delta(pts_t, d_t, symmetry_plane, mid)
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        d_t[frozen_masks[target_idx]] = 0.0
    deltas[target_idx] = d_t

    if coupled and len(base_coords_list) > 1:
        tree = cKDTree(pts_t)
        for j in range(len(base_coords_list)):
            if j == target_idx:
                continue
            pts_j = base_coords_list[j]
            dist, nearest = tree.query(pts_j, workers=1)
            w_j = wendland_c2(dist, radius)
            d_j = w_j[:, None] * d_t[nearest]
            if frozen_masks is not None and np.any(frozen_masks[j]):
                d_j[frozen_masks[j]] = 0.0
            deltas[j] = d_j
    return deltas


def build_free_shape_mode_field(
    base_coords_list: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    target_idx: int,
    *,
    mode_index: int = 0,
    baseline_stress: np.ndarray | None = None,
    target_stress_mpa: float = 0.0,
    blend_radius_mm: float = 0.0,
    symmetry_plane: str = "None",
    coupled: bool = False,
    frozen_masks: Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Compute a unit-amplitude (max 1.0 mm) smooth Free-Shape displacement basis field.

    ``mode_index == 0`` builds a **stress-guided normal growth mode** from
    *baseline_stress* (growing high-stress zones outward and thinning low-stress
    zones inward). ``mode_index >= 1`` builds smooth low-frequency orthogonal
    surface normal modes along the part's bounding box axes.
    """
    pts_t = base_coords_list[target_idx]
    surf = surfaces[target_idx]
    radius = _default_blend_radius(surf, blend_radius_mm)
    s_nodes = surf.surface_nodes
    normals = surf.vertex_normals
    n_t = pts_t.shape[0]
    basis = [np.zeros_like(pts) for pts in base_coords_list]
    if s_nodes.size == 0:
        return basis

    bmin = surf.bbox_min
    bmax = surf.bbox_max
    span = np.maximum(bmax - bmin, 1e-6)
    mid = 0.5 * (bmin + bmax)
    u = np.clip((pts_t[s_nodes] - bmin) / span, 0.0, 1.0)

    if int(mode_index) == 0 and baseline_stress is not None and baseline_stress.size == n_t:
        s_stress = np.asarray(baseline_stress[s_nodes], dtype=np.float64)
        ref = float(target_stress_mpa) if float(target_stress_mpa) > 0.0 else float(np.percentile(s_stress, 75))
        ref = max(ref, 1e-6)
        raw_amp = np.clip((s_stress - 0.85 * ref) / ref, -0.6, 2.0)
        # Smooth the surface stress signal over blend_radius_mm so growth forms smooth bosses/fillets.
        stree = cKDTree(pts_t[s_nodes])
        neighbors = stree.query_ball_point(pts_t[s_nodes], r=max(0.5 * radius, 2.0))
        smooth_amp = np.empty_like(raw_amp)
        for i, nbrs in enumerate(neighbors):
            if len(nbrs) <= 1:
                smooth_amp[i] = raw_amp[i]
            else:
                d = np.linalg.norm(pts_t[s_nodes[nbrs]] - pts_t[s_nodes[i]], axis=1)
                w = wendland_c2(d, max(0.5 * radius, 2.0))
                w_sum = float(np.sum(w))
                smooth_amp[i] = float(np.dot(w, raw_amp[nbrs]) / w_sum) if w_sum > 1e-12 else raw_amp[i]
        amp_surf = smooth_amp
    else:
        # Smooth low-frequency cosine spatial modes on the surface.
        idx = max(int(mode_index), 1)
        patterns = (
            np.ones(s_nodes.size),
            np.cos(np.pi * u[:, 2]),
            np.cos(np.pi * u[:, 1]),
            np.cos(np.pi * u[:, 0]),
            np.cos(2.0 * np.pi * u[:, 2]),
            np.cos(np.pi * u[:, 1]) * np.cos(np.pi * u[:, 2]),
            np.cos(2.0 * np.pi * u[:, 1]),
            np.cos(2.0 * np.pi * u[:, 0]),
        )
        amp_surf = patterns[(idx - 1) % len(patterns)].astype(np.float64)

    # Zero smoothly near frozen support/load nodes.
    bc_att = np.ones(n_t, dtype=np.float64)
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        ftree = cKDTree(pts_t[frozen_masks[target_idx]])
        fdist, _ = ftree.query(pts_t, workers=1)
        bc_att = 1.0 - wendland_c2(fdist, max(0.4 * radius, 2.0))
        amp_surf = amp_surf * bc_att[s_nodes]

    surf_disp = amp_surf[:, None] * normals[s_nodes]
    peak = float(np.max(np.linalg.norm(surf_disp, axis=1)))
    if peak <= 1e-12:
        return basis
    surf_disp /= peak

    # Propagate surface field smoothly into interior volume nodes using local Wendland averaging.
    stree = cKDTree(pts_t[s_nodes])
    k = min(8, s_nodes.size)
    dists, idxs = stree.query(pts_t, k=k, workers=1)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    w_vol = wendland_c2(dists, radius)
    # Decay strictly into interior based on nearest surface distance.
    near_decay = wendland_c2(dists[:, 0], radius)
    w_sum = np.sum(w_vol, axis=1, keepdims=True)
    safe = w_sum[:, 0] > 1e-12
    vol_disp = np.zeros((n_t, 3), dtype=np.float64)
    if np.any(safe):
        weighted = np.einsum("ij,ijk->ik", w_vol[safe], surf_disp[idxs[safe]]) / w_sum[safe]
        vol_disp[safe] = weighted * (near_decay[safe] * bc_att[safe])[:, None]
    # Keep exact surface values on boundary nodes.
    vol_disp[s_nodes] = surf_disp
    vol_disp = _apply_symmetry_delta(pts_t, vol_disp, symmetry_plane, mid)
    if frozen_masks is not None and np.any(frozen_masks[target_idx]):
        vol_disp[frozen_masks[target_idx]] = 0.0

    final_peak = float(np.max(np.linalg.norm(vol_disp, axis=1)))
    if final_peak > 1e-12:
        vol_disp /= final_peak
    basis[target_idx] = vol_disp

    if coupled and len(base_coords_list) > 1:
        for j in range(len(base_coords_list)):
            if j == target_idx:
                continue
            pts_j = base_coords_list[j]
            d_j, idx_j = stree.query(pts_j, workers=1)
            w_j = wendland_c2(d_j, radius)
            disp_j = w_j[:, None] * surf_disp[idx_j]
            if frozen_masks is not None and np.any(frozen_masks[j]):
                disp_j[frozen_masks[j]] = 0.0
            basis[j] = disp_j
    return basis


def validate_and_repair_morphed_mesh(
    base_mesh: Any,
    morphed_points_nx3: np.ndarray,
    *,
    min_jacobian: float = 0.05,
) -> tuple[Any | None, float, int]:
    """Validate (and straighten folded Tet10 edges of) a morphed tetrahedral mesh.

    Returns ``(morphed_mesh_or_None, min_mean_ratio, n_invalid)`` for the
    shape-quality check. Failed determinant checks return the determinant ratio.
    """
    pts = np.ascontiguousarray(morphed_points_nx3, dtype=np.float64).copy()
    if not np.all(np.isfinite(pts)):
        return None, -1.0, 1

    base_pts = mesh_points_nx3(base_mesh)
    cells4 = mesh_corner_cells(base_mesh)

    def _signed_vols(p: np.ndarray) -> np.ndarray:
        v0, v1, v2, v3 = (p[cells4[:, i]] for i in range(4))
        return np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)

    base_vol = _signed_vols(base_pts)
    new_vol = _signed_vols(pts)
    # Corner element must keep the same orientation as baseline and avoid collapse.
    base_sign = np.where(base_vol >= 0.0, 1.0, -1.0)
    signed_ratio = (new_vol * base_sign) / np.maximum(np.abs(base_vol), 1e-18)
    inverted = signed_ratio <= max(float(min_jacobian) * 0.2, 1e-4)
    if np.any(inverted):
        return None, float(np.min(signed_ratio)), int(np.count_nonzero(inverted))

    def _shape_quality(p: np.ndarray, abs_six_vol: np.ndarray) -> np.ndarray:
        v0, v1, v2, v3 = (p[cells4[:, i]] for i in range(4))
        edge_sq = (
            np.sum((v1 - v0) ** 2, axis=1)
            + np.sum((v2 - v0) ** 2, axis=1)
            + np.sum((v3 - v0) ** 2, axis=1)
            + np.sum((v2 - v1) ** 2, axis=1)
            + np.sum((v3 - v1) ** 2, axis=1)
            + np.sum((v3 - v2) ** 2, axis=1)
        )
        abs_vol = abs_six_vol / 6.0
        return 12.0 * np.cbrt((3.0 * abs_vol) ** 2) / np.maximum(edge_sq, 1e-18)

    shape_q = _shape_quality(pts, np.abs(new_vol))
    min_q = float(np.min(shape_q))
    bad_q = shape_q < float(min_jacobian)
    if np.any(bad_q):
        return None, min_q, int(np.count_nonzero(bad_q))

    tet10 = tet10_connectivity(base_mesh)
    if tet10 is not None:
        cells10 = tet10.T.copy()
        # Straighten any curved midside nodes folded by strong local morphing.
        straighten_folded_tet10(pts, cells10)
        bounds = jacobian_ratio_bounds(pts, cells10)
        # Match CalculiX's exact positive-Jacobian validity criterion (valid_jacobians).
        ok = valid_jacobians(bounds)
        if not np.all(ok):
            return None, float(np.nanmin(bounds)), int(np.count_nonzero(~ok))
        morphed = clone_mesh_with_points(base_mesh, pts)
        try:
            setattr(morphed, "tet10_jacobians_verified", tet10_geometry_stamp(pts, cells10))
        except Exception:
            pass
        return morphed, min_q, 0

    return clone_mesh_with_points(base_mesh, pts), min_q, 0


def export_morphed_meshes_stl(
    meshes: Sequence[Any],
    filepath: str | Path,
) -> Path:
    """Export the outward boundary surface of one or more morphed solid meshes as binary STL."""
    import trimesh

    target = Path(filepath)
    if target.suffix.lower() != ".stl":
        target = target.with_suffix(".stl")
    target.parent.mkdir(parents=True, exist_ok=True)

    parts: list[trimesh.Trimesh] = []
    for mesh in meshes:
        pts = mesh_points_nx3(mesh)
        info = extract_surface_info(mesh)
        if info.triangles.size == 0:
            continue
        parts.append(trimesh.Trimesh(vertices=pts, faces=info.triangles, process=False))
    if not parts:
        raise StudyError("No boundary surface triangles are available to export.")
    combined = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    combined.export(str(target), file_type="stl")
    return target


def _subsample_spatial_indices(points_nx3: np.ndarray, max_points: int = 600) -> np.ndarray:
    """Deterministically select up to *max_points* spatially spread indices across all 3 axes."""
    n = points_nx3.shape[0]
    if n <= max_points:
        return np.arange(n, dtype=int)
    bmin = points_nx3.min(axis=0)
    bmax = points_nx3.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    # Normalize each axis to [0, 1] independently so thin plates sample both opposing faces evenly.
    norm = (points_nx3 - bmin) / span
    grid = int(np.clip(round((max_points * 2.5) ** (1.0 / 3.0)), 6, 32))
    ijk = np.floor(np.clip(norm, 0.0, 0.999999) * float(grid)).astype(np.int64)
    _, first_idx = np.unique(ijk, axis=0, return_index=True)
    # Always include bounding-box extrema along every axis for full 3-D rank coverage.
    extrema = np.unique(np.concatenate([np.argmin(points_nx3, axis=0), np.argmax(points_nx3, axis=0)]))
    idx = np.unique(np.concatenate([first_idx, extrema]))
    if idx.size > max_points:
        rest = np.setdiff1d(idx, extrema, assume_unique=True)
        keep_rest = max(0, max_points - extrema.size)
        if keep_rest > 0 and rest.size > 0:
            pick = np.linspace(0, rest.size - 1, keep_rest, dtype=int)
            idx = np.unique(np.concatenate([extrema, rest[pick]]))
        else:
            idx = extrema[:max_points]
    return idx


def build_rbf_displacement_field(
    base_points_nx3: np.ndarray,
    morphed_points_nx3: np.ndarray,
    *,
    surface_nodes: np.ndarray | None = None,
    max_control_points: int = 600,
):
    """Fit a smooth C² thin-plate-spline RBF interpolator ``u(pts) -> du`` from mesh morphing."""
    from scipy.interpolate import RBFInterpolator

    base_pts = np.asarray(base_points_nx3, dtype=np.float64)
    morphed_pts = np.asarray(morphed_points_nx3, dtype=np.float64)
    du_all = morphed_pts - base_pts
    if float(np.max(np.abs(du_all))) <= 1e-9:
        return lambda query: np.zeros_like(np.asarray(query, dtype=np.float64))

    if surface_nodes is not None and surface_nodes.size >= 8:
        src_pts = base_pts[surface_nodes]
        src_du = du_all[surface_nodes]
    else:
        src_pts = base_pts
        src_du = du_all

    sel = _subsample_spatial_indices(src_pts, max_points=max_control_points)
    ctrl_pts = src_pts[sel]
    ctrl_du = src_du[sel]
    try:
        rbf = RBFInterpolator(
            ctrl_pts,
            ctrl_du,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=1e-3,
        )
    except np.linalg.LinAlgError:
        rbf = RBFInterpolator(
            ctrl_pts,
            ctrl_du,
            kernel="linear",
            degree=0,
            smoothing=1e-3,
        )
    return lambda query: np.asarray(rbf(np.asarray(query, dtype=np.float64)), dtype=np.float64)


def _flat_knots(bs: Any, along_u: bool) -> np.ndarray:
    if along_u:
        n, knot, mult = bs.NbUKnots(), bs.UKnot, bs.UMultiplicity
    else:
        n, knot, mult = bs.NbVKnots(), bs.VKnot, bs.VMultiplicity
    return np.repeat(
        np.array([knot(i) for i in range(1, n + 1)], dtype=np.float64),
        np.array([mult(i) for i in range(1, n + 1)], dtype=int),
    )


def _bspline_basis(params: np.ndarray, flat_knots: np.ndarray, degree: int) -> np.ndarray:
    from scipy.interpolate import BSpline

    lo, hi = flat_knots[degree], flat_knots[-degree - 1]
    x = np.clip(np.asarray(params, dtype=np.float64), lo, hi)
    return BSpline.design_matrix(x, flat_knots, degree).toarray()


def _direction_bases(bs: Any, along_u: bool, params: np.ndarray, n_poles: int) -> list[np.ndarray]:
    """Candidate basis matrices ``(n_params, n_poles)`` for one parametric direction.

    Non-periodic directions have one exact candidate. Periodic directions are
    unrolled into an open knot vector and folded modulo *n_poles*; every cyclic
    pole shift is returned and the caller keeps the one reproducing the surface.
    """
    degree = bs.UDegree() if along_u else bs.VDegree()
    periodic = bs.IsUPeriodic() if along_u else bs.IsVPeriodic()
    flat = _flat_knots(bs, along_u)
    if not periodic:
        if flat.size != n_poles + degree + 1:
            return []
        return [_bspline_basis(params, flat, degree)]
    seq0 = flat[:-1] if flat.size > n_poles else flat
    if seq0.size != n_poles or n_poles <= degree:
        return []
    period = float(flat[-1] - flat[0])
    ext = np.concatenate([seq0[n_poles - degree:] - period, seq0, seq0[: degree + 1] + period])
    b_ext = _bspline_basis(params, ext, degree)  # (n_params, n_poles + degree)
    cands = []
    for shift in range(n_poles):
        folded = np.zeros((b_ext.shape[0], n_poles), dtype=np.float64)
        for j in range(b_ext.shape[1]):
            folded[:, (j + shift) % n_poles] += b_ext[:, j]
        cands.append(folded)
    return cands


def _fit_pole_displacements(
    bs: Any,
    poles: np.ndarray,
    weights: np.ndarray,
    disp_fn: Any,
) -> np.ndarray:
    """Pole offsets that make the (rational) B-Spline surface follow *disp_fn*.

    Displacing poles directly is only exact for affine fields; for curved fields
    adjacent faces then disagree along their shared edges and the shell will not
    close. Instead, the displaced surface is least-squares fitted on a dense UV
    sample grid with the knots and weights kept fixed:
    ``sum N_i N_j w_ij dP_ij = d(u, v) * W(u, v)`` which is separable in u and v.
    The basis is verified against OpenCASCADE's own evaluation first; if it does
    not reproduce the surface, the pole-wise displacement is used instead.
    """
    from itertools import product

    nu, nv = poles.shape[:2]

    def _polewise() -> np.ndarray:
        return disp_fn(poles.reshape(-1, 3)).reshape(poles.shape)

    u1, u2, v1, v2 = bs.Bounds()
    su, sv = max(2 * nu, nu + 4), max(2 * nv, nv + 4)
    us = np.linspace(u1, u2, su)
    vs = np.linspace(v1, v2, sv)
    samples = np.empty((su, sv, 3), dtype=np.float64)
    for a, u in enumerate(us):
        for b, v in enumerate(vs):
            p = bs.Value(float(u), float(v))
            samples[a, b] = (p.X(), p.Y(), p.Z())

    cands_u = _direction_bases(bs, True, us, nu)
    cands_v = _direction_bases(bs, False, vs, nv)
    if not cands_u or not cands_v:
        return _polewise()
    scale = max(float(np.ptp(samples.reshape(-1, 3), axis=0).max()), 1.0)
    wp = poles * weights[:, :, None]
    best = None
    for bu, bv in product(cands_u, cands_v):
        w_grid = bu @ weights @ bv.T
        if np.any(np.abs(w_grid) < 1e-12):
            continue
        recon = np.einsum("ia,abk,jb->ijk", bu, wp, bv) / w_grid[:, :, None]
        err = float(np.max(np.abs(recon - samples)))
        if best is None or err < best[0]:
            best = (err, bu, bv, w_grid)
        if err <= 1e-7 * scale:
            break
    if best is None or best[0] > 1e-5 * scale:
        return _polewise()
    _err, bu, bv, w_grid = best

    disp = disp_fn(samples.reshape(-1, 3)).reshape(su, sv, 3)
    q = np.einsum(
        "ia,abk,jb->ijk",
        np.linalg.pinv(bu),
        disp * w_grid[:, :, None],
        np.linalg.pinv(bv),
    )
    return q / weights[:, :, None]


def morph_brep_solid(
    cad_shape: Any,
    disp_fn: Any,
    *,
    max_knot_span_mm: float = 18.0,
) -> tuple[Any, bool]:
    """Deform an OpenCASCADE B-Rep solid directly via NURBS pole morphing.

    Converts each face to a cubic B-Spline surface, refines knots proportionally
    to face size, displaces every control pole with *disp_fn*, rebuilds each
    face's wires and 3-D edge curves directly from the original 2-D UV trim
    PCurves evaluated on the deformed surface, and sews the result into a
    watertight ``TopoDS_Solid``. Returns ``(occt_shape, is_valid_solid)``.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeVertex,
        BRepBuilderAPI_NurbsConvert,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomConvert import GeomConvert
    from OCP.gp import gp_Pnt
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape, ShapeFix_Solid
    from OCP.TopAbs import (
        TopAbs_FACE,
        TopAbs_FORWARD,
        TopAbs_REVERSED,
        TopAbs_SHELL,
        TopAbs_WIRE,
    )
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Wire

    def _pcurve_and_range(edge: Any, face: Any) -> tuple[Any, float, float]:
        pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        pf, pl = BRep_Tool.Range_s(edge, face)
        return pc, float(pf), float(pl)

    raw = cad_shape.val().wrapped if hasattr(cad_shape, "val") else cad_shape.wrapped
    conv = BRepBuilderAPI_NurbsConvert(raw, True)
    nurbs = conv.Shape()

    builder = BRep_Builder()
    ident = TopLoc_Location()
    deformed_faces = []
    exp = TopExp_Explorer(nurbs, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRep_Tool.Surface_s(face)
        bs = GeomConvert.SurfaceToBSplineSurface_s(surf)
        # Copy so pole updates never alias a surface shared by another face.
        bs = GeomConvert.SurfaceToBSplineSurface_s(bs.Copy())
        if bs.UDegree() < 3:
            bs.IncreaseDegree(3, bs.VDegree())
        if bs.VDegree() < 3:
            bs.IncreaseDegree(bs.UDegree(), 3)

        u1, u2, v1, v2 = bs.Bounds()
        p00, p10 = bs.Value(u1, v1), bs.Value(u2, v1)
        p01, p11 = bs.Value(u1, v2), bs.Value(u2, v2)
        span_u = max(p00.Distance(p10), p01.Distance(p11))
        span_v = max(p00.Distance(p01), p10.Distance(p11))
        n_u = int(np.clip(np.ceil(span_u / max(float(max_knot_span_mm), 2.0)), 2, 12))
        n_v = int(np.clip(np.ceil(span_v / max(float(max_knot_span_mm), 2.0)), 2, 12))
        if n_u > 1:
            for ku in np.linspace(u1, u2, n_u + 1)[1:-1]:
                bs.InsertUKnot(float(ku), 1, 1e-6, False)
        if n_v > 1:
            for kv in np.linspace(v1, v2, n_v + 1)[1:-1]:
                bs.InsertVKnot(float(kv), 1, 1e-6, False)

        nu, nv = bs.NbUPoles(), bs.NbVPoles()
        poles = np.empty((nu, nv, 3), dtype=np.float64)
        weights = np.ones((nu, nv), dtype=np.float64)
        for i in range(1, nu + 1):
            for j in range(1, nv + 1):
                pt = bs.Pole(i, j)
                poles[i - 1, j - 1] = (pt.X(), pt.Y(), pt.Z())
                weights[i - 1, j - 1] = bs.Weight(i, j)
        new_poles = poles + _fit_pole_displacements(bs, poles, weights, disp_fn)
        for i in range(1, nu + 1):
            for j in range(1, nv + 1):
                p = new_poles[i - 1, j - 1]
                bs.SetPole(i, j, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))

        # Rebuild the face's trim wires directly from the exact 2-D UV PCurves on the
        # deformed B-Spline surface (recomputing every 3-D edge curve and vertex position).
        new_face = TopoDS_Face()
        builder.MakeFace(new_face, bs, 1e-4)
        seam_cache: list[tuple[Any, Any]] = []
        wexp = TopExp_Explorer(face, TopAbs_WIRE)
        while wexp.More():
            wire = TopoDS.Wire_s(wexp.Current())
            new_wire = TopoDS_Wire()
            builder.MakeWire(new_wire)
            we = BRepTools_WireExplorer(wire, face)
            while we.More():
                edge = we.Current()
                orient = edge.Orientation()
                if BRep_Tool.Degenerated_s(edge):
                    pc, pf, pl = _pcurve_and_range(edge, face)
                    if pc is not None:
                        uv = pc.Value(0.5 * (pf + pl))
                        vtx = BRepBuilderAPI_MakeVertex(bs.Value(uv.X(), uv.Y())).Vertex()
                        ne = TopoDS_Edge()
                        builder.MakeEdge(ne)
                        builder.UpdateEdge(ne, pc, bs, ident, 1e-4)
                        builder.Range(ne, bs, ident, pf, pl)
                        builder.Degenerated(ne, True)
                        builder.Add(ne, vtx.Oriented(TopAbs_FORWARD))
                        builder.Add(ne, vtx.Oriented(TopAbs_REVERSED))
                        builder.Add(new_wire, ne.Oriented(orient))
                elif BRep_Tool.IsClosed_s(edge, face):
                    reused = None
                    for oe, ne in seam_cache:
                        if oe.IsSame(edge):
                            reused = ne
                            break
                    if reused is None:
                        ef = TopoDS.Edge_s(edge.Oriented(TopAbs_FORWARD))
                        er = TopoDS.Edge_s(edge.Oriented(TopAbs_REVERSED))
                        pcf, pf, pl = _pcurve_and_range(ef, face)
                        pcr, _, _ = _pcurve_and_range(er, face)
                        if pcf is not None and pcr is not None:
                            uv0, uv1 = pcf.Value(pf), pcf.Value(pl)
                            p0 = bs.Value(uv0.X(), uv0.Y())
                            p1 = bs.Value(uv1.X(), uv1.Y())
                            v0 = BRepBuilderAPI_MakeVertex(p0).Vertex()
                            v1 = v0 if p0.Distance(p1) < 1e-6 else BRepBuilderAPI_MakeVertex(p1).Vertex()
                            reused = TopoDS_Edge()
                            builder.MakeEdge(reused)
                            builder.UpdateEdge(reused, pcf, pcr, bs, ident, 1e-4)
                            builder.Range(reused, bs, ident, pf, pl)
                            builder.Add(reused, v0.Oriented(TopAbs_FORWARD))
                            builder.Add(reused, v1.Oriented(TopAbs_REVERSED))
                            BRepLib.BuildCurve3d_s(reused, 1e-4)
                            seam_cache.append((edge, reused))
                    if reused is not None:
                        builder.Add(new_wire, reused.Oriented(orient))
                else:
                    pc, pf, pl = _pcurve_and_range(edge, face)
                    if pc is not None:
                        me = BRepBuilderAPI_MakeEdge(pc, bs, pf, pl)
                        if me.IsDone():
                            ne = me.Edge()
                            BRepLib.BuildCurve3d_s(ne, 1e-4)
                            builder.Add(new_wire, ne.Oriented(orient))
                we.Next()
            new_wire.Orientation(wire.Orientation())
            builder.Add(new_face, new_wire)
            wexp.Next()
        new_face.Orientation(face.Orientation())
        BRepLib.BuildCurves3d_s(new_face, 1e-4)
        sff = ShapeFix_Face(new_face)
        sff.Perform()
        deformed_faces.append(sff.Face())
        exp.Next()

    # Sew deformed NURBS faces into ONE closed shell and build a valid solid.
    # A result only counts when every face ended up in a single shell without
    # free edges and the solid has positive volume.
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID

    def _count(shape: Any, kind: Any) -> int:
        ex = TopExp_Explorer(shape, kind)
        n = 0
        while ex.More():
            n += 1
            ex.Next()
        return n

    def _volume(shape: Any) -> float:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        return float(props.Mass())

    n_faces = len(deformed_faces)
    best_shape = None
    for tol in (0.02, 0.1, 0.5, 1.0):
        sew = BRepBuilderAPI_Sewing(tol)
        for f in deformed_faces:
            sew.Add(f)
        sew.Perform()
        sewed = sew.SewedShape()
        if best_shape is None:
            best_shape = sewed
        if sew.NbFreeEdges() > 0 or _count(sewed, TopAbs_SHELL) != 1:
            continue
        sh_exp = TopExp_Explorer(sewed, TopAbs_SHELL)
        shell = TopoDS.Shell_s(sh_exp.Current())
        if _count(shell, TopAbs_FACE) != n_faces:
            continue
        ms = BRepBuilderAPI_MakeSolid(shell)
        if not ms.IsDone():
            continue
        fixer = ShapeFix_Solid(ms.Solid())
        fixer.Perform()
        candidate = fixer.Solid()
        if not BRepCheck_Analyzer(candidate).IsValid():
            sfix = ShapeFix_Shape(candidate)
            sfix.Perform()
            candidate = sfix.Shape()
        if (
            BRepCheck_Analyzer(candidate).IsValid()
            and _count(candidate, TopAbs_SOLID) == 1
            and _volume(candidate) > 0.0
        ):
            return candidate, True
        best_shape = candidate
    if best_shape is None:
        raise StudyError("Could not build a deformed B-Rep solid for STEP export.")
    return best_shape, False


def _faceted_step_solid(mesh: Any) -> Any:
    """Build a solid from the analyzed mesh boundary, including Tet10 midside nodes."""
    import cadquery as cq
    import trimesh
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeVertex,
    )
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Wire
    from OCP.gp import gp_Pnt

    points = mesh_points_nx3(mesh)
    triangles = extract_surface_info(mesh).triangles
    tet10 = tet10_connectivity(mesh)
    if tet10 is not None:
        cells = tet10.T
        midsides = {}
        for i, j, mid in ((0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9)):
            midsides.update(zip(map(tuple, np.sort(cells[:, [i, j]], axis=1)), cells[:, mid]))
        a, b, c = triangles.T
        ab, bc, ca = [
            np.asarray([midsides[min(i, j), max(i, j)] for i, j in zip(first, second)])
            for first, second in ((a, b), (b, c), (c, a))
        ]
        triangles = np.concatenate([
            np.column_stack((a, ab, ca)), np.column_stack((ab, b, bc)),
            np.column_stack((ca, bc, c)), np.column_stack((ab, bc, ca)),
        ])
    skin = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    if not skin.is_volume:
        raise StudyError("The analyzed mesh boundary does not enclose a consistently oriented volume.")

    # The mesh already has exact shared topology. Preserve that topology without
    # building coincident duplicate edges and asking a tolerance-based sewer to merge them.
    vertices = {int(i): BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex() for i in np.unique(triangles)}
    edges = {}
    topology = BRep_Builder()
    solid_builder = BRepBuilderAPI_MakeSolid()
    for group in trimesh.graph.connected_components(skin.face_adjacency, nodes=np.arange(len(triangles))):
        shell = TopoDS_Shell()
        topology.MakeShell(shell)
        for i, j, k in triangles[group].tolist():
            wire = TopoDS_Wire()
            topology.MakeWire(wire)
            for first, last in ((i, j), (j, k), (k, i)):
                a, b = min(first, last), max(first, last)
                edge = edges.get((a, b))
                if edge is None:
                    edge = edges[a, b] = BRepBuilderAPI_MakeEdge(vertices[a], vertices[b]).Edge()
                topology.Add(wire, edge if first == a else edge.Reversed())
            wire.Closed(True)
            topology.Add(shell, BRepBuilderAPI_MakeFace(wire, True).Face())
        shell.Closed(True)
        solid_builder.Add(shell)
    if not solid_builder.IsDone():
        raise StudyError("Could not build a solid from the analyzed mesh boundary.")
    solid = solid_builder.Solid()
    BRepLib.OrientClosedSolid_s(solid)
    body = cq.Shape.cast(solid)
    if not body.isValid() or not np.isclose(body.Volume(), skin.volume, rtol=1e-5, atol=1e-6):
        raise StudyError("The faceted STEP solid failed geometry or volume validation.")
    return body


def export_optimized_study_step(
    study: Any,
    shape_opt_report: dict[str, Any],
    filepath: str | Path,
    *,
    details: dict[str, Any] | None = None,
) -> Path:
    """Export the optimized Shape or Size Optimization geometry as a watertight B-Rep STEP file.

    * Pure parametric runs rebuild exact analytical CAD solids with optimal parameter values.
    * Mesh-morphed runs (imported STEP/IGES/BREP or hybrid) deform the source OpenCASCADE
      B-Rep solid(s) directly via NURBS pole morphing while keeping multi-body assemblies
      separate. Use the analyzed boundary as a faceted solid for mesh sources or failed surface fitting.
    """
    import cadquery as cq
    from tempfile import TemporaryDirectory

    from .geometry import build_part_geometry, cad_solid_names, cad_solids
    from .model import Study
    from .shape_optimization import _apply_cad_param_values

    target = Path(filepath)
    if target.suffix.lower() not in {".step", ".stp"}:
        target = target.with_suffix(".step")
    target.parent.mkdir(parents=True, exist_ok=True)

    cloned = Study.from_dict(study.to_dict(), study.project_dir)
    best_cad_vars = [
        v for v in shape_opt_report.get("best_variables") or [] if v.get("kind") == "cad_param"
    ]
    if best_cad_vars:
        _apply_cad_param_values(cloned, best_cad_vars, [float(v["optimal"]) for v in best_cad_vars])

    # Collect (name, cq_solid_workplane) for every solid body in the study (preserving multi-body split).
    source_solids: list[tuple[str, Any]] = []
    for part in cloned.parts:
        if part.geometry.is_mesh_source():
            source_solids.append((part.name, None))
            continue
        shape = build_part_geometry(part.geometry)
        sols = cad_solids(shape)
        if len(sols) <= 1:
            source_solids.append((part.name, shape))
        else:
            resolved = part.geometry.resolved_path() if part.geometry.source == "CAD File" else None
            names = (
                cad_solid_names(resolved, len(sols))
                if resolved is not None
                else [f"{part.name} - Body {i + 1}" for i in range(len(sols))]
            )
            for sname, sol in zip(names, sols):
                source_solids.append((sname, cq.Workplane("XY").newObject([sol])))

    if not source_solids:
        raise StudyError("No solid CAD bodies are available to export as STEP.")

    has_morph = bool(shape_opt_report.get("has_morphed_meshes"))
    comp_entries = shape_opt_report.get("morphed_component_meshes") or []
    entry_by_name = {str(e.get("name") or ""): e for e in comp_entries if isinstance(e, dict)}

    exported_solids: list[tuple[str, Any]] = []
    faceted_parts = []
    for idx, (sname, src_wp) in enumerate(source_solids):
        if not has_morph and src_wp is not None:
            exported_solids.append((sname, src_wp.val() if hasattr(src_wp, "val") else src_wp))
            continue
        entry = entry_by_name.get(sname)
        if entry is None and idx < len(comp_entries):
            entry = comp_entries[idx]
        if entry is None or entry.get("mesh") is None:
            raise StudyError(
                f"No optimized mesh is available for '{sname}'; exporting the original geometry "
                "would not match the result. Use Export STL for this result."
            )
        mesh = entry["mesh"]
        body = None
        if src_wp is not None:
            morphed_pts = mesh_points_nx3(mesh)
            base_pts = np.asarray(entry.get("base_points"), dtype=np.float64)
            if base_pts.shape != morphed_pts.shape:
                raise StudyError(
                    f"The optimized mesh of '{sname}' does not match its CAD body. "
                    "Use Export STL for this result."
                )
            surf_info = extract_surface_info(mesh)
            disp_fn = build_rbf_displacement_field(
                base_pts, morphed_pts, surface_nodes=surf_info.surface_nodes
            )
            occt_solid, valid = morph_brep_solid(src_wp, disp_fn)
            if valid:
                body = cq.Shape.cast(occt_solid)
        if body is None:
            try:
                body = _faceted_step_solid(mesh)
            except Exception as exc:
                raise StudyError(f"{sname}: STEP export failed. {exc}") from exc
            faceted_parts.append(sname)
        exported_solids.append((sname, body))

    with TemporaryDirectory(prefix="pylcss-step-", dir=target.parent) as folder:
        staged = Path(folder) / target.name
        if len(exported_solids) == 1:
            cq.exporters.export(exported_solids[0][1], str(staged), exportType="STEP")
        else:
            assy = cq.Assembly()
            for sname, solid in exported_solids:
                assy.add(solid, name=sname)
            assy.export(str(staged), exportType="STEP")
        transferred = cad_solids(cq.importers.importStep(str(staged)))
        if len(transferred) != len(exported_solids) or any(
            not solid.isValid() or solid.Volume() <= 0.0 for solid in transferred
        ):
            raise StudyError("The written STEP failed solid validation on reimport.")
        staged.replace(target)
    if details is not None:
        details["faceted_parts"] = faceted_parts
    return target
