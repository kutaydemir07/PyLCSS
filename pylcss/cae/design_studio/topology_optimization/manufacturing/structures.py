# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Definition of a lattice: the cells, their sizes, orientation, grading and skin."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .lattice_families import FAMILIES, LatticeFamily, normalize_family_key

#: Settings that are stored in analysis voxels
_LENGTHS = ("cell_size_voxels", "cell_size_y_voxels", "cell_size_z_voxels", "cell_size_end_voxels",
            "member_thickness_voxels", "skin_thickness_voxels")


@dataclass(frozen=True)
class ManufacturingStructureOptions:
    """Settings of the lattice geometry."""

    mode: str = "solid"
    cell_size_voxels: float = 8.0
    # Thinnest wall or strut that may be built; 0 for no limit
    member_thickness_voxels: float = 1.0
    skin_thickness_voxels: float = 0.0
    variable_density: bool = True
    minimum_relative_density: float = 0.15
    maximum_relative_density: float = 0.60
    # Relative density of the cells
    target_relative_density: float = 0.0
    # Extra struts change the geometry, so they are off by default
    repair_connections: bool = False
    # Coordinates and orientation; a Y or Z edge of zero is as long as X
    coordinate_system: str = "Cartesian"
    cell_size_y_voxels: float = 0.0
    cell_size_z_voxels: float = 0.0
    rotation_x_deg: float = 0.0
    rotation_y_deg: float = 0.0
    rotation_z_deg: float = 0.0
    cylindrical_axis: str = "Z"
    cylindrical_circumferential_cells: int = 12
    extrusion_axis: str = "Z"
    # Grading of density and cell size
    grading_mode: str = "Uniform"
    grading_min_density: float = 0.15
    grading_max_density: float = 0.55
    grading_formula: str = ""
    # "x, y, z, radius; ..." in model units, for Attractor grading.
    grading_attractors: str = ""
    # Point cloud (x, y, z, value) for Field File grading; invert maps high values to low density.
    grading_field_path: str = ""
    grading_field_invert: bool = False
    cell_size_grading_mode: str = "Uniform"
    cell_size_end_voxels: float = 0.0
    cell_size_formula: str = ""
    cell_size_field_path: str = ""
    # Transition between two TPMS cells
    hybrid_second_family: str = ""
    hybrid_blend_axis: str = "Z"
    hybrid_transition_width: float = 0.15
    # Fillets at the skin and constant wall thickness of TPMS cells
    smooth_blend_radius_mm: float = 0.0
    normalize_tpms_thickness: bool = False
    # Spinodoid and Voronoi settings
    spinodoid_theta_x: float = 90.0
    spinodoid_theta_y: float = 90.0
    spinodoid_theta_z: float = 90.0
    spinodoid_seed: int = 42
    voronoi_seed: int = 42
    mesh_lattice_file: str = ""
    mesh_lattice_cell: str = "Mesh edges"
    # Additive manufacturing build direction and overhang limit.
    build_direction: str = "+Z"
    overhang_limit_deg: float = 45.0

    def __post_init__(self) -> None:
        mode = normalize_family_key(self.mode)
        if not mode:
            raise ValueError(
                "Structure mode must be Solid Envelope or one of: "
                + ", ".join(family.display_name for family in FAMILIES.values())
                + "."
            )
        object.__setattr__(self, "mode", mode)
        for name in (
            "cell_size_voxels",
            "member_thickness_voxels",
            "skin_thickness_voxels",
            "minimum_relative_density",
            "maximum_relative_density",
            "target_relative_density",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "variable_density", bool(self.variable_density))
        object.__setattr__(self, "repair_connections", bool(self.repair_connections))
        if self.mode == "solid":
            return
        if self.cell_size_voxels <= 0.0:
            raise ValueError("A lattice cell size must be positive.")
        if self.target_relative_density > 1.0:
            raise ValueError("The relative density must be between 0 and 1.")
        if self.variable_density and not (
            0.0
            < self.minimum_relative_density
            <= self.maximum_relative_density
            <= 1.0
        ):
            raise ValueError("The densities of a lattice need 0 < minimum <= maximum <= 1.")

    @property
    def family(self) -> LatticeFamily | None:
        """Registry entry for this mode; ``None`` for the solid envelope."""
        return FAMILIES.get(self.mode)

    @property
    def display_name(self) -> str:
        family = self.family
        return family.display_name if family is not None else "Solid Envelope"

    @property
    def cell_sizes(self) -> tuple[float, float, float]:
        """X, Y and Z edge of a cell; a Y or Z edge of zero is as long as X."""
        x = self.cell_size_voxels
        return x, self.cell_size_y_voxels or x, self.cell_size_z_voxels or x

    @property
    def proportions(self) -> tuple[float, float, float]:
        """Edges of a cell over its X edge. Curved coordinates have no fixed proportions."""
        if self.coordinate_system != "Cartesian":
            return 1.0, 1.0, 1.0
        x, y, z = self.cell_sizes
        return 1.0, y / x, z / x

    def in_mm(self, voxel: float) -> ManufacturingStructureOptions:
        """Same cells with all lengths in mm, for analysis voxels of this size."""
        return replace(self, **{name: getattr(self, name) * voxel for name in _LENGTHS})
