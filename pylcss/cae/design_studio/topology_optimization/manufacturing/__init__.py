# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Manufacturing constraints and explicit lattice representations."""

from .cell_material import (
    HOMOGENIZED_CELL_FAMILIES,
    CellMaterialLaw,
    cell_material_law,
)
from .homogenization import (
    CubicElasticity,
    OrthotropicElasticity,
    ThermalConductivityResult,
    directional_youngs_modulus,
    homogenize_cell,
    homogenize_cell_orthotropic,
    homogenize_thermal_conductivity,
)
from .lattice_families import (
    ALL_INFILL_FAMILY_KEYS,
    ALL_INFILL_FAMILY_NAMES,
    FAMILIES,
    PRISMATIC_FAMILIES,
    PUBLIC_FAMILIES,
    PUBLIC_FAMILY_KEYS,
    PUBLIC_LATTICE_FAMILY_NAMES,
    STRUT_FAMILIES,
    TPMS_FAMILIES,
    LatticeFamily,
    family_for,
    normalize_family_key,
)
from .member_sizing import (
    OptimizedMemberPlan,
    rasterize_member_plan,
)
from .structures import (
    ManufacturingStructureOptions,
    build_manufacturing_field,
    cell_fit_warning,
    cell_resolution_warning,
    passive_region_masks,
)

__all__ = [
    "ALL_INFILL_FAMILY_KEYS",
    "ALL_INFILL_FAMILY_NAMES",
    "FAMILIES",
    "HOMOGENIZED_CELL_FAMILIES",
    "PRISMATIC_FAMILIES",
    "PUBLIC_FAMILIES",
    "PUBLIC_FAMILY_KEYS",
    "PUBLIC_LATTICE_FAMILY_NAMES",
    "STRUT_FAMILIES",
    "TPMS_FAMILIES",
    "CellMaterialLaw",
    "CubicElasticity",
    "OrthotropicElasticity",
    "ThermalConductivityResult",
    "LatticeFamily",
    "ManufacturingStructureOptions",
    "OptimizedMemberPlan",
    "build_manufacturing_field",
    "cell_material_law",
    "cell_fit_warning",
    "cell_resolution_warning",
    "directional_youngs_modulus",
    "family_for",
    "homogenize_cell",
    "homogenize_cell_orthotropic",
    "homogenize_thermal_conductivity",
    "normalize_family_key",
    "passive_region_masks",
    "rasterize_member_plan",
]
