# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Explicit graded cells from a homogenized lattice optimization result.

The optimization (``optimization_type`` Lattice) already solved where the
part has material, as a projected existence, and the cell density inside it
with the family's homogenized stiffness. Building the geometry maps nothing:
outside the recovered body is void, inside it a cell of the optimized relative
density, above the maximum density solid, as in Ansys Mechanical's lattice
optimization and OptiStruct's lattice bounds. The cell pitch keeps the
wall or strut at the minimum density no thinner than the minimum member, so
the cells carry the optimized density rather than a thicker printable floor.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..manufacturing import HOMOGENIZED_CELL_FAMILIES, PUBLIC_FAMILIES, PUBLIC_FAMILY_KEYS, family_for
from ..manufacturing import lattice_families
from ..manufacturing.structures import (
    ManufacturingStructureOptions,
    passive_region_masks,
)
from .lattice_fit import (
    DEFAULT_LATTICE_QUALITY,
    LATTICE_QUALITY_BUDGETS,
    fit_lattice_dimensions,
    resolve_lattice_quality,
)
from .voxelization import voxel_size_from_bounds

# Families with a homogenized cubic law; honeycomb is prismatic and has none.
LATTICE_OPTIMIZATION_FAMILIES = tuple(
    PUBLIC_FAMILIES[key].display_name
    for key in PUBLIC_FAMILY_KEYS
    if key in HOMOGENIZED_CELL_FAMILIES
)

# Geometry of the cells only; changing these never invalidates the solve.
LATTICE_GEOMETRY_DEFAULTS = {
    "lattice_quality": DEFAULT_LATTICE_QUALITY,
    "lattice_cell_size_mm": 0.0,
    "lattice_min_thickness_mm": 0.0,
    "lattice_skin_thickness_mm": 0.0,
}


def topology_source(result: dict[str, Any]) -> dict[str, Any]:
    """Always regenerate from the original solve, including after reopening."""
    return result.get("topology_source") or result


def lattice_generation_unavailable_reason(result):
    """Describe the next prerequisite for building optimized cells."""
    source = topology_source(result)
    if source.get("lattice_cell_density") is None:
        return "Run lattice optimization first."
    if source.get("cad_shape") is None and source.get("shape") is None:
        surface = source.get("recovered_shape")
        if not isinstance(surface, dict) or not all(
            surface.get(key) is not None and len(surface[key]) for key in ("vertices", "faces")
        ):
            return "Recover the lattice envelope before generating cells."
    return ""


def lattice_base_geometry(source: dict[str, Any]):
    """Use the completed envelope geometry, never re-threshold its analysis grid."""
    seen = set()
    for key in ("cad_shape", "shape"):
        body = source.get(key)
        if body is None or id(body) in seen:
            continue
        seen.add(id(body))
        # Open surface patches are useful for display/export, but cannot
        # trim lattice cells. An open CAD result must not hide a closed STL.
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
        "Generate a closed STL surface or build a solid CAD body before generating the lattice. "
        "The completed envelope is required to trim the cells."
    )


def _copy_containers(value):
    """Give the archived solve independent containers for sidecar persistence."""
    if isinstance(value, dict):
        return {key: _copy_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_containers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_containers(item) for item in value)
    return value


def lattice_design_mask(geometry, shape, bounds, geometry_cache=None):
    """Measure the completed geometry on the solved grid, independently of the cutoff."""
    from ..geometry.geometry_lattice import geometry_triangle_mesh, mesh_signed_distance_grid

    lower, upper = map(lambda value: np.asarray(value, dtype=float), bounds)
    spacing = (upper - lower) / np.asarray(shape)
    axes = tuple(
        lower[axis] + (np.arange(size) + .5) * spacing[axis]
        for axis, size in enumerate(shape)
    )
    def build():
        mesh = geometry_triangle_mesh(geometry, max(0.1, float(np.min(spacing)) * 0.35))
        return mesh_signed_distance_grid(mesh, axes) > 0.
    if geometry_cache is None:
        return build()
    return geometry_cache.get(('design_mask', geometry_cache.source_key(geometry),
                               tuple(shape), tuple(lower), tuple(upper)), build)


def density_consistent_pitch(family, thickness: float, minimum_density: float,
                             member_scale: float = 1.0) -> float:
    """Smallest cell pitch whose wall or strut at the minimum density is ``thickness``.

    The generator never builds a member thinner than the minimum member, so a
    smaller pitch would make every cell near the minimum density denser than
    optimized.
    """
    if family.is_tpms:
        area = lattice_families.tpms_specific_surface_area(family.key)
        if family.wall_mode == "skeletal":
            area *= 0.5
        return area * thickness / minimum_density
    if family.is_strut:
        from ..geometry.geometry_lattice import _radius_for_density

        radius = float(_radius_for_density(family.key, minimum_density)) * member_scale
        return thickness / (2.0 * radius)
    raise ValueError(f"{family.display_name} has no homogenized lattice optimization.")


def lattice_zone_field(result: dict[str, Any], settings: dict[str, Any], *, base_geometry=None,
                       geometry_cache=None):
    """Split the optimized design into void, graded cells and solid.

    The completed body, recovered from the projected existence, is the
    envelope. Inside it the optimized cell density grades the cells; values
    above the maximum density become solid, and non-design material stays
    solid.
    """
    source = topology_source(result)
    lattice = source.get("lattice_optimization")
    if not isinstance(lattice, dict):
        raise ValueError("Run TopOpt with Optimization type Lattice before generating cells.")
    values = {**LATTICE_GEOMETRY_DEFAULTS, **settings}
    values["lattice_quality"] = resolve_lattice_quality(values["lattice_quality"])
    family = family_for(str(lattice.get("family") or ""))
    if family is None or family.key not in HOMOGENIZED_CELL_FAMILIES:
        raise ValueError("The lattice result names no supported cell family.")
    minimum = float(lattice.get("minimum_density", np.nan))
    maximum = float(lattice.get("maximum_density", np.nan))
    if not np.isfinite([minimum, maximum]).all() or not 0.0 < minimum < maximum < 1.0:
        raise ValueError("The lattice result has no valid density bounds.")
    cell_density = source.get("lattice_cell_density")
    if cell_density is None:
        raise ValueError(
            "This lattice result has no cell density field. Run TopOpt again with "
            "Optimization type Lattice."
        )
    field = np.asarray(cell_density, dtype=float)
    if field.ndim != 3 or not np.all(np.isfinite(field)):
        raise ValueError("The lattice result has no finite 3-D cell density field.")
    bounds_data = source.get("bounds") or {}
    lower = np.asarray(bounds_data.get("min"), dtype=float)
    upper = np.asarray(bounds_data.get("max"), dtype=float)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(np.isfinite([lower, upper]))
        or np.any(upper <= lower)
    ):
        raise ValueError("The lattice result needs valid physical bounds.")
    bounds = (lower, upper)
    if base_geometry is None:
        base_geometry, _ = lattice_base_geometry(source)
    envelope = lattice_design_mask(base_geometry, field.shape, bounds, geometry_cache)
    solid = np.zeros(field.shape, dtype=bool)
    void = np.zeros(field.shape, dtype=bool)
    for key, mask in (("passive_solid_mask", solid), ("passive_void_mask", void)):
        saved = source.get(key)
        if saved is not None:
            if np.shape(saved) != field.shape:
                raise ValueError("Preserved-region masks do not match the solved grid.")
            mask |= np.asarray(saved, dtype=bool)
    regions = source.get("passive_regions") or {}
    analytic_solid, analytic_void = passive_region_masks(
        field.shape,
        **{
            key: regions.get(key) or ()
            for key in ("solid_boxes", "void_boxes", "solid_cylinders", "void_cylinders")
        },
    )
    solid |= analytic_solid
    void |= analytic_void
    solid &= ~void
    envelope = (envelope | solid) & ~void
    solid_zone = envelope & ~solid & (field > maximum)
    cells = envelope & ~solid & ~solid_zone
    if not np.any(cells):
        raise ValueError(
            "The optimized design has no cells between the minimum and maximum density. "
            "Lower the minimum density or raise the maximum density and run TopOpt again."
        )
    lengths = [
        float(values[key])
        for key in ("lattice_cell_size_mm", "lattice_min_thickness_mm", "lattice_skin_thickness_mm")
    ]
    if not np.isfinite(lengths).all() or min(lengths) < 0:
        raise ValueError("Lattice dimensions must be finite and non-negative.")
    cell, member, skin, _solid_features, fit_report = fit_lattice_dimensions(
        cells,
        bounds,
        family,
        requested_cell=lengths[0],
        requested_member=lengths[1],
        requested_skin=lengths[2],
        surface_quality=values["lattice_quality"],
        max_recovery_voxels=LATTICE_QUALITY_BUDGETS[values["lattice_quality"]],
        # Smaller boundary cells with the same minimum member are denser
        # than the optimized cells they replace.
        boundary_adaptation=False,
    )
    voxel = voxel_size_from_bounds(field.shape, bounds)
    required = density_consistent_pitch(family, member * voxel, minimum)
    if cell * voxel < required * (1.0 - 1e-9):
        if lengths[0] > 0:
            raise ValueError(
                f"With a {member * voxel:.3g} mm minimum wall/strut, {family.display_name} cells at the "
                f"optimized minimum density {minimum:.2f} need a pitch of at least {required:.3g} mm. "
                f"{lengths[0]:.3g} mm cells would be denser, and heavier, than the optimized design. "
                "Increase the cell size, reduce the minimum wall/strut, or optimize with a higher "
                "minimum density."
            )
        cell = required / voxel
        fit_report["selected_cell_size_mm"] = required
        fit_report["cell_size_basis"] = "Minimum wall/strut at the optimized minimum density"
    fit_report["density_consistent_minimum_cell_mm"] = required
    fit_report["non_design_solid_voxels"] = int(np.count_nonzero(solid))
    fit_report["solid_zone_voxels"] = int(np.count_nonzero(solid_zone))
    fit_report["cell_zone_voxels"] = int(np.count_nonzero(cells))
    values["_fit_report"] = fit_report
    options = ManufacturingStructureOptions(
        mode=family.key,
        cell_size_voxels=cell,
        member_thickness_voxels=member,
        skin_thickness_voxels=skin,
        variable_density=True,
        minimum_relative_density=minimum,
        maximum_relative_density=maximum,
        solid_transition_density=1.0,
    )
    solid_all = solid | solid_zone
    graded = np.where(envelope, np.clip(field, minimum, maximum), 0.0)
    graded[solid_all] = 1.0
    return source, values, graded, bounds, minimum * 0.5, envelope, solid_all, void, options


def generate_lattice_geometry(
    result: dict[str, Any],
    settings: dict[str, Any],
    *,
    cancel_callback=None,
    progress_callback=None,
    geometry_cache=None,
) -> dict[str, Any]:
    """Build the optimized graded cells inside the completed envelope."""
    from ..geometry.lattice_cad import topopt_export_formats
    from ..geometry.surface_recovery import _recover_voxel_shape
    from ..geometry.cad_features import source_bore_cylinders

    def stage(label):
        if callable(cancel_callback) and cancel_callback():
            raise InterruptedError("Lattice generation cancelled.")
        if callable(progress_callback):
            progress_callback({"status_only": True, "stage": label}, None, 0, 0)

    stage("Reading the optimized density")
    base_geometry, base_report = lattice_base_geometry(topology_source(result))
    source, values, field, bounds, cutoff, envelope, solid, void, options = lattice_zone_field(
        result, settings, base_geometry=base_geometry, geometry_cache=geometry_cache)
    stage("Generating lattice cells inside the part")
    regions = dict(source.get("passive_regions") or {})
    regions['void_cylinders'] = list(regions.get('void_cylinders') or ()) + source_bore_cylinders(source)
    recovered = _recover_voxel_shape(
        field,
        bounds,
        cutoff,
        source_mask=envelope,
        include_manufacturing_field=True,
        cubic_lattice_grid=True,
        max_recovery_voxels=LATTICE_QUALITY_BUDGETS[values["lattice_quality"]],
        surface_quality=values["lattice_quality"],
        boundary_adaptation=False,
        geometry_cache=geometry_cache,
        raise_errors=True,
        progress_stage_callback=stage,
        passive_solid_mask=solid,
        passive_void_mask=void,
        structure_options=options,
        explicit_solid_shapes=regions.get("explicit_solid_shapes") or (),
        explicit_void_shapes=regions.get("explicit_void_shapes") or (),
        source_cad_shape=source.get("source_cad_shape"),
        source_lattice_geometry=base_geometry,
        **{
            key: regions.get(key) or ()
            for key in ("solid_boxes", "void_boxes", "solid_cylinders", "void_cylinders",
                        "joint_pin_cylinders")
        },
    )
    stage("Checking the lattice geometry")
    if not recovered or not len(recovered.get("faces", [])):
        raise ValueError(
            "Lattice generation produced no surface. Increase cell size or minimum thickness."
        )
    volume = float(recovered.get("volume") or 0.)
    winding = recovered.get("is_winding_consistent")
    if not recovered.get("is_watertight") or not winding or not np.isfinite(volume) or volume <= 0:
        raise ValueError(
            "The generated lattice surface is not closed and consistently oriented with positive volume. "
            "Choose a higher lattice quality or revise cell size/minimum thickness and regenerate. "
            "No surface was healed or accepted for export."
        )
    manufactured = recovered.pop("manufactured_density", None)
    resolved = recovered.get("resolved_structure_options")
    if isinstance(resolved, dict):
        options = replace(options, **resolved)
    saved_regions = dict(source.get("passive_regions") or {})
    # Its triangles never replace the original CAD selection; export
    # certifies the preserved regions against that CAD.
    for key, value in (recovered.get("preserved_lattice_geometry") or {}).items():
        saved_regions.setdefault(key, value)
    archived_source = _copy_containers(source)
    output = dict(source)
    # Invalidate all geometry-dependent analysis and CAD results.
    for key in (
        "cad_shape",
        "shape",
        "cad_preview_mesh",
        "lattice_preview_mesh",
        "_lattice_display_error",
        "cad_reconstruction",
        "cad_error",
        "validation",
        "validation_summary",
        "validation_error",
        "surface_layout",
        "member_plan",
        "manufactured_density",
        "manufacturing",
        "_beam_lattice_surface",
        "_cad_preview",
    ):
        output.pop(key, None)
    cell_mm = voxel_size_from_bounds(field.shape, bounds)
    output.update(
        topology_source=archived_source,
        study_kind="lattice_optimization",
        source_lattice_geometry=recovered.get("source_lattice_geometry", base_geometry),
        passive_regions=saved_regions,
        recovered_shape=recovered,
        recovery_density=field,
        recovery_cutoff=cutoff,
        density=field,
        density_cutoff=cutoff,
        design_domain=envelope,
        manufactured_density=manufactured,
        passive_solid_mask=solid,
        passive_void_mask=void,
        structure_options=options,
        requested_structure_options=options,
        visualization_mode="Lattice",
        export_formats=list(topopt_export_formats(options)),
        release_ready=False,
        verification_passed=False,
        quality_gate={
            "status": "independent lattice validation required",
            "release_ready": False,
            "verification_passed": False,
            "independent_validation_completed": False,
        },
        generated_lattice={
            "base_geometry": base_report,
            "settings": {key: value for key, value in values.items() if key in LATTICE_GEOMETRY_DEFAULTS},
            "fit": values["_fit_report"],
            "cell_family": options.display_name,
            "cell_size_mm": options.cell_size_voxels * cell_mm,
            "minimum_member_thickness_mm": options.member_thickness_voxels * cell_mm,
            "method": "Graded cells from homogenized lattice optimization",
            "independent_validation_required": True,
            "lattice_sizing": recovered.get("lattice_sizing") or {},
        },
        warnings=[
            "Compliance of the lattice optimization is a homogenized prediction. "
            "Validate the generated cells with FEA."
        ],
    )
    old_volume = float(source.get("volume") or 0.0)
    material_density = float(source.get("mass") or 0.0) / old_volume if old_volume > 0 else 0.0
    optimized_volume = float(source.get("density_equivalent_volume") or 0.0)
    if optimized_volume > 0:
        output["generated_lattice"]["optimized_material_volume"] = optimized_volume
        output["generated_lattice"]["material_volume_change_pct"] = (
            100.0 * (volume - optimized_volume) / optimized_volume)
    output.update(
        volume=volume,
        mass=volume * material_density,
        recovered_design_volume=volume,
        recovered_design_mass=volume * material_density,
        recovered_assembly_volume=volume,
        recovered_assembly_mass=volume * material_density,
    )
    source_volume = float(source.get("source_volume") or 0.0)
    output["final_vol_frac"] = volume / source_volume if source_volume > 0 else None
    # The solve's fields describe the homogenized design. The archived source
    # keeps them; the generated cells are validated separately.
    for key in (
        "compliance",
        "stress_pnorm",
        "max_stress",
        "peak_displacement",
        "density_equivalent_volume",
        "density_equivalent_mass",
        "recovery_volume_delta_pct",
        "structural_cases",
        "quality",
        "thermal_cases",
        "case_max_displacements",
        "case_compliances",
        "thermal_compliance",
        "fea_analysis_status",
        "fea_analysis_error",
    ):
        output.pop(key, None)
    for key in list(output):
        if key.endswith("_history"):
            output.pop(key)
    output["manufacturing"] = {
        "surface_quality": recovered.get("surface_quality") or {},
        "requires_independent_reanalysis": True,
    }
    output["export_formats"] = list(topopt_export_formats(output))
    from ..verification.quality_gate import update_verification_status

    return update_verification_status(output)
