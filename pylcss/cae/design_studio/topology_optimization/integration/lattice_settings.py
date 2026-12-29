# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Read the cell definition of a lattice infill from its settings."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.input_values import as_bool

from ..manufacturing.lattice_families import family_for
from ..manufacturing.structures import ManufacturingStructureOptions

#: Thickness of an automatic skin, as a share of the smallest cell edge.
AUTOMATIC_SKIN = 0.1


def infill_structure_options(node, sizes, voxel_size: float) -> ManufacturingStructureOptions:
    """Cell definition with its lengths in voxels; a ``voxel_size`` of 1 gives mm.

    ``sizes`` are the :class:`CellSizes` that are built.
    """
    mode = node.get_property("structure_mode")
    if family_for(mode) is None:
        raise ValueError("Choose a supported lattice family.")
    if not np.isfinite(sizes).all() or min(sizes[:3]) <= 0.0:
        raise ValueError("The cell size must be finite and positive.")
    raw_thickness = node.get_property("infill_skin_thickness_mm")
    skin_mode = node.get_property("infill_skin_mode")
    if skin_mode is None:
        thickness = float(raw_thickness or 0.0)
        skin_mode = "Manual" if thickness != 0 else "None"
    if skin_mode == "None":
        skin = 0.0
    elif skin_mode == "Automatic":
        skin = AUTOMATIC_SKIN * min(sizes[:3]) / voxel_size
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

    def _file(name: str) -> str:
        # A file that is not there keeps its name for the message about it.
        return str(node.file_path(name) or node.get_property(name) or "")

    return ManufacturingStructureOptions(
        mode=str(mode),
        cell_size_voxels=sizes.x / voxel_size,
        member_thickness_voxels=0.0,
        skin_thickness_voxels=skin,
        variable_density=False,
        target_relative_density=float(
            node.get_property("lattice_target_relative_density") or 0.0
        ),
        repair_connections=as_bool(node.get_property("repair_lattice_connections")),
        coordinate_system=str(_opt("infill_coordinate_system", "Cartesian")),
        cell_size_y_voxels=sizes.y / voxel_size,
        cell_size_z_voxels=sizes.z / voxel_size,
        rotation_x_deg=float(_opt("infill_rotation_x_deg", 0.0)),
        rotation_y_deg=float(_opt("infill_rotation_y_deg", 0.0)),
        rotation_z_deg=float(_opt("infill_rotation_z_deg", 0.0)),
        cylindrical_axis=str(_opt("infill_cylindrical_axis", "Z")),
        cylindrical_circumferential_cells=int(_opt("infill_cylindrical_circumferential_cells", 12)),
        extrusion_axis=str(_opt("infill_extrusion_axis", "Z")),
        grading_mode=str(_opt("infill_grading_mode", "Uniform")),
        grading_min_density=float(_opt("infill_grading_min_density", 0.15)),
        grading_max_density=float(_opt("infill_grading_max_density", 0.55)),
        grading_formula=str(_opt("infill_grading_formula", "")),
        grading_attractors=str(_opt("infill_grading_attractors", "")),
        grading_field_path=_file("infill_grading_field_path"),
        grading_field_invert=as_bool(_opt("infill_grading_field_invert", False)),
        cell_size_grading_mode=str(_opt("infill_cell_size_grading_mode", "Uniform")),
        cell_size_end_voxels=sizes.end / voxel_size,
        cell_size_formula=str(_opt("infill_cell_size_formula", "")),
        cell_size_field_path=_file("infill_cell_size_field_path"),
        hybrid_second_family=str(_opt("infill_hybrid_second_family", "")),
        hybrid_blend_axis=str(_opt("infill_hybrid_blend_axis", "Z")),
        hybrid_transition_width=float(_opt("infill_hybrid_transition_width", 0.15)),
        smooth_blend_radius_mm=float(_opt("infill_smooth_blend_radius_mm", 0.0)),
        normalize_tpms_thickness=as_bool(_opt("infill_normalize_tpms_thickness", False)),
        spinodoid_theta_x=float(_opt("infill_spinodoid_theta_x", 90.0)),
        spinodoid_theta_y=float(_opt("infill_spinodoid_theta_y", 90.0)),
        spinodoid_theta_z=float(_opt("infill_spinodoid_theta_z", 90.0)),
        mesh_lattice_file=_file("infill_mesh_lattice_file"),
        mesh_lattice_cell=str(_opt("infill_mesh_lattice_cell", "Mesh edges") or "Mesh edges"),
        build_direction=str(_opt("infill_build_direction", "+Z")),
        overhang_limit_deg=float(_opt("infill_overhang_limit_deg", 45.0)),
    )
