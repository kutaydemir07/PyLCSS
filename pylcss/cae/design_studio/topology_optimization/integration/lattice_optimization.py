# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Create the graded cells of a lattice optimization.

The optimization already solved where the part has material and the relative density of the cells
in it. Here the finished body is filled with cells of that density. The densest parts are solid, as
in the lattice optimization of Ansys Mechanical and OptiStruct, and the volume stays the optimized
one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..geometry.geometry_lattice import recover_geometry_lattice
from ..geometry.export_formats import topopt_export_formats
from ..manufacturing.cell_geometry import thinnest_member
from ..manufacturing.lattice_families import FAMILIES, HOMOGENIZED_FAMILIES
from ..manufacturing.structures import ManufacturingStructureOptions
from ..verification.fea_limits import judge_fea
from .lattice_check import generated_stiffness
from .lattice_fit import fit_cell_size
from .lattice_sampling import DEFAULT_LATTICE_QUALITY, resolve_lattice_quality
from .lattice_zones import LatticeZones, lattice_zones
from .voxelization import voxel_size_from_bounds

#: Names of the cells with a table of their stiffness
LATTICE_OPTIMIZATION_FAMILIES = tuple(FAMILIES[key].display_name for key in HOMOGENIZED_FAMILIES)

# Settings of the cells; the optimization stays valid when they change
LATTICE_GEOMETRY_DEFAULTS = {
    "lattice_quality": DEFAULT_LATTICE_QUALITY,
    "lattice_cell_size_mm": 0.0,
    "lattice_min_thickness_mm": 0.0,
    "lattice_skin_thickness_mm": 0.0,
}


def topology_source(result: dict[str, Any]) -> dict[str, Any]:
    """Build the cells from the result of the optimization, also after opening a file."""
    return result.get("topology_source") or result


def lattice_generation_unavailable_reason(result):
    """Return what is still missing before the cells can be built."""
    source = topology_source(result)
    if source.get("lattice_cell_density") is None:
        return "Run lattice optimization first."
    if source.get("cad_shape") is None and source.get("shape") is None:
        surface = source.get("recovered_shape")
        if not isinstance(surface, dict) or not all(
            surface.get(key) is not None and len(surface[key]) for key in ("vertices", "faces")
        ):
            return "Recover the optimized surface before you generate cells."
    return ""


def lattice_base_geometry(source: dict[str, Any]):
    """Return the finished surface of the optimized body."""
    seen = set()
    for key in ("cad_shape", "shape"):
        body = source.get(key)
        if body is None or id(body) in seen:
            continue
        seen.add(id(body))
        # Cells can only be cut off at a closed surface. If the CAD body is open, use the closed mesh.
        candidate = body.val() if callable(getattr(body, "val", None)) else body
        try:
            if candidate.Solids() and candidate.isValid():
                return body, {"kind": "CAD", "name": "Optimized CAD body"}
        except (AttributeError, RuntimeError, ValueError):
            continue
    surface = source.get("recovered_shape")
    if (
        isinstance(surface, dict)
        and surface.get("vertices") is not None
        and surface.get("faces") is not None
        and len(surface["vertices"])
        and len(surface["faces"])
    ):
        return surface, {"kind": "STL", "name": "Recovered STL surface"}
    raise ValueError(
        "Recover a closed surface or build a CAD solid first. The cells are trimmed to it."
    )


def copy_containers(value):
    """Copy the dictionaries, lists and tuples of a result, but not the data in them."""
    if isinstance(value, dict):
        return {key: copy_containers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(copy_containers(item) for item in value)
    return value


#: What a generated lattice does not take over from the optimization, because the geometry is new.
#: It stays in the saved result of the optimization.
REPLACED_BY_THE_CELLS = (
    "cad_shape", "shape", "cad_preview_mesh", "lattice_preview_mesh", "_lattice_display_error", "cad_reconstruction",
    "cad_error", "validation", "validation_error", "member_plan",
    "_beam_lattice_surface", "_cad_preview", "compliance", "stress_pnorm", "max_stress", "peak_displacement",
    "density_equivalent_volume", "density_equivalent_mass", "recovery_volume_delta_pct", "structural_cases", "quality",
    "thermal_cases", "case_max_displacements", "case_compliances", "thermal_compliance", "fea_analysis_status",
    "fea_analysis_error",
)


def _cell_settings(settings: dict[str, Any]) -> dict[str, Any]:
    values = {name: settings.get(name, default) for name, default in LATTICE_GEOMETRY_DEFAULTS.items()}
    values["lattice_quality"] = resolve_lattice_quality(values["lattice_quality"])
    for name in ("lattice_cell_size_mm", "lattice_min_thickness_mm", "lattice_skin_thickness_mm"):
        values[name] = float(values[name] or 0.0)
        if not np.isfinite(values[name]) or values[name] < 0.0:
            raise ValueError("The sizes of a lattice must be zero or positive.")
    return values


def _cell_options(zones: LatticeZones, body, values: dict[str, Any]) -> tuple[ManufacturingStructureOptions, float]:
    """Return the cells, with their sizes in voxels, and the cell size in mm."""
    thinnest, skin = values["lattice_min_thickness_mm"], values["lattice_skin_thickness_mm"]
    cell = fit_cell_size(
        body, zones.family, zones.minimum_density, requested=values["lattice_cell_size_mm"],
        thinnest=thinnest, skin=skin, quality=values["lattice_quality"])
    voxel = voxel_size_from_bounds(zones.density.shape, zones.bounds)
    options = ManufacturingStructureOptions(
        mode=zones.family.key,
        cell_size_voxels=cell / voxel,
        member_thickness_voxels=thinnest / voxel,
        skin_thickness_voxels=skin / voxel,
        variable_density=True,
        minimum_relative_density=zones.minimum_density,
        maximum_relative_density=zones.maximum_density,
    )
    return options, cell


def _stiffness(source: dict[str, Any], recovered: dict[str, Any]) -> dict[str, Any] | None:
    """Stiffness of the finished cells; older results have not stored their loads."""
    member = recovered["lattice_sizing"]["built_member"].get("value")
    if not (source.get("lattice_loading") and member):
        return None
    bounds = source["bounds"]
    return generated_stiffness(
        source["lattice_loading"], recovered["manufactured_density"], recovered["surface_recovery_report"]["part_box"],
        (bounds["min"], bounds["max"]), member)


def generate_lattice_geometry(result: dict[str, Any], settings: dict[str, Any], *,
                              progress_callback: Callable | None = None) -> dict[str, Any]:
    """Build the graded cells inside the optimized body and return the new result."""

    def stage(label: str) -> None:
        if progress_callback is not None:
            progress_callback({"status_only": True, "stage": label}, None, 0, 0)

    stage("Reading the optimized density")
    source = topology_source(result)
    values = _cell_settings(settings)
    body, body_report = lattice_base_geometry(source)
    zones = lattice_zones(source, body)
    options, cell = _cell_options(zones, body, values)
    # The cells fill the original part, without the round edges of the optimized design.
    regions = {name: value for name, value in (source.get("passive_regions") or {}).items() if name != "part"}
    solid_shapes = regions.get("explicit_solid_shapes") or ()
    optimized_volume = float(source.get("density_equivalent_volume") or 0.0)
    recovered = recover_geometry_lattice(
        zones.density, zones.bounds, options, source_geometry=body, source_cad_shape=source.get("source_cad_shape"),
        solid_shapes=solid_shapes, solid_mask=None if solid_shapes else zones.preserved, dense_zone=zones.dense,
        target_volume=optimized_volume or None, quality=values["lattice_quality"], stage=stage)

    stage("Calculating the stiffness of the cells")
    stiffness = _stiffness(source, recovered)
    stage("Checking the lattice geometry")
    volume = float(recovered["volume"])
    source_volume = float(source.get("source_volume") or 0.0)
    optimized_mass = float(source.get("mass") or 0.0)
    mass = volume * optimized_mass / float(source["volume"]) if source.get("volume") else 0.0
    output = {name: value for name, value in source.items()
              if name not in REPLACED_BY_THE_CELLS and not name.endswith("_history")}
    output.update(
        topology_source=copy_containers(source),
        study_kind="lattice_optimization",
        source_lattice_geometry=recovered["source_lattice_geometry"],
        passive_regions=regions,
        recovered_shape=recovered,
        density=zones.graded_density,
        density_cutoff=0.5 * zones.minimum_density,
        recovery_density=zones.graded_density,
        recovery_cutoff=0.5 * zones.minimum_density,
        design_domain=zones.body,
        manufactured_density=recovered["manufactured_density"],
        passive_solid_mask=zones.solid,
        structure_options=options,
        visualization_mode="Lattice",
        volume=volume,
        mass=mass,
        recovered_design_volume=volume,
        recovered_design_mass=mass,
        final_vol_frac=volume / source_volume if source_volume > 0.0 else None,
        quality_gate={},
        generated_lattice={
            "base_geometry": body_report,
            "settings": values,
            "cell_family": options.display_name,
            "cell_size_mm": cell,
            "minimum_member_thickness_mm": cell * thinnest_member(zones.family, zones.minimum_density),
            "stiffness": stiffness,
            "optimized_material_volume": optimized_volume or None,
            "material_volume_change_pct": (
                100.0 * (volume / optimized_volume - 1.0) if optimized_volume > 0.0 else None),
        },
        warnings=[],
    )
    output["export_formats"] = list(topopt_export_formats(output))
    return judge_fea(output)


__all__ = [
    "LATTICE_GEOMETRY_DEFAULTS",
    "LATTICE_OPTIMIZATION_FAMILIES",
    "copy_containers",
    "generate_lattice_geometry",
    "lattice_base_geometry",
    "lattice_generation_unavailable_reason",
    "topology_source",
]
