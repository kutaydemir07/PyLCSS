# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Additive manufacturing printability, geometric, and heat-exchanger diagnostics for lattices.

Computes:
- Specific Surface Area (SSA), surface-area-to-volume ratio, porosity, hydraulic diameter
- Overhang angle distribution relative to any build direction (unsupported area & %)
- 3-D medial-axis wall thickness & pore diameter distributions (via EDT)
- Trapped powder / enclosed void detection (6-neighbour flood-fill drainage check)
- Dual-channel fluid-domain separation for sheet TPMS heat exchangers
  (leakage check, per-channel volumes/areas/hydraulic diameters, optional fluid mesh export)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi


def _unit_build_vector(build_direction: str | tuple[float, float, float]) -> np.ndarray:
    if isinstance(build_direction, str):
        mapping = {
            "+X": (1.0, 0.0, 0.0),
            "-X": (-1.0, 0.0, 0.0),
            "+Y": (0.0, 1.0, 0.0),
            "-Y": (0.0, -1.0, 0.0),
            "+Z": (0.0, 0.0, 1.0),
            "-Z": (0.0, 0.0, -1.0),
        }
        vec = np.asarray(mapping.get(build_direction.strip().upper(), (0.0, 0.0, 1.0)), dtype=float)
    else:
        vec = np.asarray(build_direction, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=float)


def analyze_lattice_diagnostics(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    solid_volume: float | None = None,
    envelope_volume: float | None = None,
    build_direction: str | tuple[float, float, float] = "+Z",
    overhang_limit_deg: float = 45.0,
    occupancy_field: np.ndarray | None = None,
    envelope_mask: np.ndarray | None = None,
    spacing: tuple[float, float, float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute geometric, printability, and flow KPIs for a generated lattice mesh."""
    verts = np.asarray(vertices, dtype=float).reshape((-1, 3))
    tris = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    if not len(tris):
        return {"surface_area_mm2": 0.0, "overhang_fraction": 0.0}

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    total_area = float(areas.sum())

    if solid_volume is None:
        solid_volume = abs(float(np.einsum("ij,ij->i", v0, cross).sum() / 6.0))
    solid_vol = max(float(solid_volume), 0.0)

    env_vol = float(envelope_volume) if envelope_volume is not None and envelope_volume > 0.0 else 0.0
    rel_density = solid_vol / env_vol if env_vol > 0.0 else 0.0
    porosity = max(0.0, 1.0 - rel_density) if env_vol > 0.0 else 0.0
    void_vol = max(0.0, env_vol - solid_vol) if env_vol > 0.0 else 0.0
    ssa = total_area / env_vol if env_vol > 0.0 else 0.0
    sav = total_area / solid_vol if solid_vol > 1e-12 else 0.0
    hydraulic_d = (4.0 * void_vol / total_area) if total_area > 1e-12 and void_vol > 0.0 else 0.0

    # Overhang angle is measured from the build plate: a down-facing face with
    # unit normal n has elevation arccos(-n . b); 0 deg is a horizontal
    # ceiling, 90 deg a vertical wall. Faces resting on the lowest build plane
    # sit on the plate and are excluded.
    bvec = _unit_build_vector(build_direction)
    normals = cross / np.maximum(dbl_area[:, None], 1e-30)
    dot_b = normals @ bvec
    centroids = (v0 + v1 + v2) / 3.0
    proj_b = centroids @ bvec
    b_min = float((verts @ bvec).min())
    b_span = max(float((verts @ bvec).max()) - b_min, 1e-6)
    on_build_plate = proj_b <= b_min + max(1e-3 * b_span, 1e-4)

    downward = (dot_b < -1e-4) & ~on_build_plate & (areas > 1e-12)
    limit = float(np.clip(overhang_limit_deg, 1.0, 89.0))
    # Unsupported: elevation below the limit, i.e. -n . b > cos(limit).
    thresh_cos = math.cos(math.radians(limit))
    unsupported = downward & ((-dot_b) > thresh_cos)
    overhang_area = float(areas[unsupported].sum())
    overhang_frac = overhang_area / max(total_area, 1e-12)
    if np.any(downward):
        elev_deg = np.degrees(np.arccos(np.clip(-dot_b[downward], 0.0, 1.0)))
        min_self_support_angle = float(elev_deg.min())
    else:
        min_self_support_angle = 90.0

    report: dict[str, Any] = {
        "surface_area_mm2": total_area,
        "solid_volume_mm3": solid_vol,
        "envelope_volume_mm3": env_vol,
        "void_volume_mm3": void_vol,
        "relative_density": rel_density,
        "porosity": porosity,
        "specific_surface_area_inv_mm": ssa,
        "surface_to_volume_ratio_inv_mm": sav,
        "hydraulic_diameter_mm": hydraulic_d,
        "build_direction": [float(v) for v in bvec],
        "overhang_limit_deg": limit,
        "overhang_area_mm2": overhang_area,
        "overhang_fraction": overhang_frac,
        "unsupported_face_count": int(np.count_nonzero(unsupported)),
        "minimum_overhang_angle_deg": min_self_support_angle,
    }

    # Optional 3-D volumetric wall-thickness, pore-diameter & trapped-powder drainage check
    if occupancy_field is not None and spacing is not None:
        occ = np.asarray(occupancy_field, dtype=bool)
        sp = tuple(float(s) for s in spacing)
        if occ.ndim == 3 and occ.size:
            env = np.asarray(envelope_mask, dtype=bool) if envelope_mask is not None else np.ones_like(occ, dtype=bool)
            # Wall thickness on solid phase via local maxima of EDT
            if np.any(occ):
                edt_solid = ndi.distance_transform_edt(np.pad(occ, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
                ridge = occ & (edt_solid >= ndi.maximum_filter(edt_solid, size=3) - 1e-9) & (edt_solid > 0.0)
                wall_d = 2.0 * edt_solid[ridge] if np.any(ridge) else 2.0 * edt_solid[occ]
                report["min_wall_thickness_mm"] = float(np.percentile(wall_d, 2.0))
                report["median_wall_thickness_mm"] = float(np.median(wall_d))
                report["max_wall_thickness_mm"] = float(np.max(wall_d))

            # Pore diameter & powder drainage on interior void phase
            interior_void = env & ~occ
            if np.any(interior_void):
                edt_void = ndi.distance_transform_edt(np.pad(interior_void, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
                vridge = interior_void & (edt_void >= ndi.maximum_filter(edt_void, size=3) - 1e-9) & (edt_void > 0.0)
                pore_d = 2.0 * edt_void[vridge] if np.any(vridge) else 2.0 * edt_void[interior_void]
                report["min_pore_diameter_mm"] = float(np.percentile(pore_d, 2.0))
                report["median_pore_diameter_mm"] = float(np.median(pore_d))

                # 6-neighbour flood-fill of void connected to outside of envelope (powder evacuation)
                all_void = ~occ
                v_labels, _ = ndi.label(all_void)  # 6-neighbour default in scipy.ndimage
                # Exterior void labels are those present outside the envelope (or on array border)
                outside_mask = ~env
                border = np.zeros_like(all_void, dtype=bool)
                border[0, :, :] = border[-1, :, :] = True
                border[:, 0, :] = border[:, -1, :] = True
                border[:, :, 0] = border[:, :, -1] = True
                escape_labels = set(np.unique(v_labels[(outside_mask | border) & all_void]).tolist())
                escape_labels.discard(0)

                interior_labels = np.unique(v_labels[interior_void])
                trapped_labels = [int(lbl) for lbl in interior_labels if lbl > 0 and int(lbl) not in escape_labels]
                if trapped_labels:
                    trapped_mask = np.isin(v_labels, trapped_labels) & interior_void
                    trapped_vox = int(np.count_nonzero(trapped_mask))
                else:
                    trapped_vox = 0
                vox_vol = float(np.prod(sp))
                total_int_void_vox = int(np.count_nonzero(interior_void))
                report["trapped_void_count"] = len(trapped_labels)
                report["trapped_void_volume_mm3"] = float(trapped_vox * vox_vol)
                report["trapped_void_fraction"] = float(trapped_vox / max(total_int_void_vox, 1))
                report["powder_drainable"] = len(trapped_labels) == 0
            else:
                report["trapped_void_count"] = 0
                report["trapped_void_volume_mm3"] = 0.0
                report["trapped_void_fraction"] = 0.0
                report["powder_drainable"] = True

    return report


def analyze_tpms_dual_channels(
    implicit_field: np.ndarray,
    envelope_sdf: np.ndarray,
    band: float | np.ndarray,
    spacing: tuple[float, float, float] | np.ndarray,
    *,
    origin: tuple[float, float, float] | np.ndarray | None = None,
    extract_meshes: bool = False,
) -> dict[str, Any]:
    """Verify two non-communicating fluid domains (Channel A & B) for a sheet TPMS heat exchanger.

    Channel A occupies ``(envelope > 0) & (f > +band)`` and Channel B occupies
    ``(envelope > 0) & (f < -band)``. Checks 6-neighbour face adjacency across
    the separating solid wall ``|f| <= band`` to verify zero cross-leakage.
    """
    f = np.asarray(implicit_field, dtype=np.float32)
    env = np.asarray(envelope_sdf, dtype=np.float32)
    if f.shape != env.shape or f.ndim != 3:
        raise ValueError("Dual-channel analysis requires matching 3-D implicit and envelope fields.")
    sp = tuple(float(s) for s in spacing)
    vox_vol = float(np.prod(sp))

    inside = env > 0.0
    chan_a = inside & (f > band)
    chan_b = inside & (f < -band)

    # Check if Channel A and Channel B touch across any 6-neighbour face (wall pinch-off / leakage!)
    struct6 = ndi.generate_binary_structure(3, 1)
    a_dilated = ndi.binary_dilation(chan_a, structure=struct6)
    leak_voxels = int(np.count_nonzero(a_dilated & chan_b))

    _, n_comp_a = ndi.label(chan_a)
    _, n_comp_b = ndi.label(chan_b)
    vol_a = float(np.count_nonzero(chan_a) * vox_vol)
    vol_b = float(np.count_nonzero(chan_b) * vox_vol)

    result: dict[str, Any] = {
        "channels_separated": leak_voxels == 0 and vol_a > 0.0 and vol_b > 0.0,
        "leakage_contact_voxels": leak_voxels,
        "channel_a_volume_mm3": vol_a,
        "channel_b_volume_mm3": vol_b,
        "channel_a_components": int(n_comp_a),
        "channel_b_components": int(n_comp_b),
        "volume_balance_ratio": min(vol_a, vol_b) / max(vol_a, vol_b, 1e-12),
    }

    if extract_meshes and origin is not None:
        from skimage.measure import marching_cubes

        org = np.asarray(origin, dtype=np.float64)[:3]
        for key, signed_chan in (
            ("channel_a_mesh", np.minimum(env, f - band)),
            ("channel_b_mesh", np.minimum(env, -f - band)),
        ):
            if np.any(signed_chan > 0.0) and np.any(signed_chan < 0.0):
                verts, faces, _, _ = marching_cubes(signed_chan, level=0.0, spacing=sp, allow_degenerate=False)
                result[key] = {
                    "vertices": verts.astype(np.float64) + org[None, :],
                    "faces": faces.astype(np.int64),
                }
    return result


__all__ = [
    "analyze_lattice_diagnostics",
    "analyze_tpms_dual_channels",
]
