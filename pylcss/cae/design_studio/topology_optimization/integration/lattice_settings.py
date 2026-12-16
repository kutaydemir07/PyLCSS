# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Resolve physical dimensions for uniform infill or a solid topology result."""

from __future__ import annotations

from typing import Any

import numpy as np
from pylcss.input_values import as_bool

from ..manufacturing.lattice_families import family_for
from ..manufacturing.structures import ManufacturingStructureOptions
from .voxelization import voxel_size_from_bounds


def _characteristic_bounds_span(bounds: Any) -> float:
    try:
        lower, upper = (np.asarray(value, dtype=float)[:3] for value in bounds)
        span = upper - lower
    except (TypeError, ValueError):
        return 0.0
    if span.shape != (3,) or not np.all(np.isfinite(span)) or np.any(span <= 0.0):
        return 0.0
    return float(np.cbrt(np.prod(span)))


def infill_structure_options(node, mode, voxel_size, cell_physical):
    if voxel_size is None or not np.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError("Lattice infill needs a positive physical voxel size.")
    cell_physical = float(cell_physical)
    if not np.isfinite(cell_physical) or cell_physical <= 0.0:
        raise ValueError("Lattice cell pitch must be finite and positive.")
    cell = cell_physical / voxel_size
    raw_thickness = node.get_property("infill_skin_thickness_mm")
    skin_mode = node.get_property("infill_skin_mode")
    if skin_mode is None:
        thickness = float(raw_thickness or 0.0)
        skin_mode = "Manual" if thickness != 0 else "None"
    if skin_mode == "None":
        skin = 0.0
    elif skin_mode == "Automatic":
        skin = max(1.5, cell / 40.0)
    elif skin_mode == "Manual":
        thickness = float(raw_thickness or 0.0)
        if not np.isfinite(thickness) or thickness <= 0.0:
            raise ValueError("Enter a positive skin thickness or choose None.")
        skin = thickness / voxel_size
    else:
        raise ValueError("Skin mode must be None, Automatic, or Manual.")
    def _opt(name: str, default: Any) -> Any:
        val = node.get_property(name)
        return default if val is None else val

    cell_y_mm = float(_opt("infill_cell_size_y_mm", 0.0) or 0.0)
    cell_z_mm = float(_opt("infill_cell_size_z_mm", 0.0) or 0.0)
    cell_end_mm = float(_opt("infill_cell_size_end_mm", 0.0) or 0.0)

    return ManufacturingStructureOptions(
        mode=str(mode),
        cell_size_voxels=cell,
        member_thickness_voxels=max(0.5, cell / 24.0),
        skin_thickness_voxels=skin,
        variable_density=False,
        target_relative_density=float(
            node.get_property("lattice_target_relative_density") or 0.0
        ),
        repair_connections=as_bool(node.get_property("repair_lattice_connections")),
        coordinate_system=str(_opt("infill_coordinate_system", "Cartesian")),
        cell_size_y_voxels=cell_y_mm / voxel_size if cell_y_mm > 0.0 else 0.0,
        cell_size_z_voxels=cell_z_mm / voxel_size if cell_z_mm > 0.0 else 0.0,
        rotation_x_deg=float(_opt("infill_rotation_x_deg", 0.0)),
        rotation_y_deg=float(_opt("infill_rotation_y_deg", 0.0)),
        rotation_z_deg=float(_opt("infill_rotation_z_deg", 0.0)),
        phase_offset_x=float(_opt("infill_phase_offset_x", 0.0)),
        phase_offset_y=float(_opt("infill_phase_offset_y", 0.0)),
        phase_offset_z=float(_opt("infill_phase_offset_z", 0.0)),
        cylindrical_axis=str(_opt("infill_cylindrical_axis", "Z")),
        cylindrical_circumferential_cells=int(_opt("infill_cylindrical_circumferential_cells", 12)),
        extrusion_axis=str(_opt("infill_extrusion_axis", "Z")),
        grading_mode=str(_opt("infill_grading_mode", "Uniform")),
        grading_min_density=float(_opt("infill_grading_min_density", 0.15)),
        grading_max_density=float(_opt("infill_grading_max_density", 0.55)),
        grading_formula=str(_opt("infill_grading_formula", "")),
        grading_attractors=str(_opt("infill_grading_attractors", "")),
        grading_field_path=str(_opt("infill_grading_field_path", "")),
        grading_field_invert=as_bool(_opt("infill_grading_field_invert", False)),
        cell_size_grading_mode=str(_opt("infill_cell_size_grading_mode", "Uniform")),
        cell_size_end_voxels=cell_end_mm / voxel_size if cell_end_mm > 0.0 else 0.0,
        cell_size_formula=str(_opt("infill_cell_size_formula", "")),
        cell_size_field_path=str(_opt("infill_cell_size_field_path", "")),
        hybrid_second_family=str(_opt("infill_hybrid_second_family", "")),
        hybrid_blend_axis=str(_opt("infill_hybrid_blend_axis", "Z")),
        hybrid_transition_width=float(_opt("infill_hybrid_transition_width", 0.15)),
        smooth_blend_radius_mm=float(_opt("infill_smooth_blend_radius_mm", 0.0)),
        normalize_tpms_thickness=as_bool(_opt("infill_normalize_tpms_thickness", False)),
        spinodoid_theta_x=float(_opt("infill_spinodoid_theta_x", 90.0)),
        spinodoid_theta_y=float(_opt("infill_spinodoid_theta_y", 90.0)),
        spinodoid_theta_z=float(_opt("infill_spinodoid_theta_z", 90.0)),
        voronoi_seed_count=int(_opt("infill_voronoi_seed_count", 0)),
        mesh_lattice_file=str(_opt("infill_mesh_lattice_file", "")),
        mesh_lattice_cell=str(_opt("infill_mesh_lattice_cell", "Mesh edges") or "Mesh edges"),
        surface_remesh=as_bool(_opt("infill_surface_remesh", False)),
        build_direction=str(_opt("infill_build_direction", "+Z")),
        overhang_limit_deg=float(_opt("infill_overhang_limit_deg", 45.0)),
    )


def resolve_lattice_structure_options(
    node, shape, bounds
) -> ManufacturingStructureOptions:
    resolve_cell_size = getattr(node, "resolve_infill_cell_size", None)
    if not callable(resolve_cell_size):
        return ManufacturingStructureOptions()
    mode = node.get_property("structure_mode")
    if family_for(mode) is None:
        raise ValueError("Choose a supported lattice family.")
    return infill_structure_options(
        node,
        mode,
        voxel_size_from_bounds(shape, bounds),
        resolve_cell_size(_characteristic_bounds_span(bounds)),
    )
