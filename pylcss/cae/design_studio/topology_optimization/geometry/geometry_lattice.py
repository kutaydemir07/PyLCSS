# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Fill a CAD or STL part with lattice cells.

The cells, the part, its non-design regions and its bores are level fields on one sampling grid,
positive inside. Their combination is contoured once, so the cells are cut at the surface of the
part and not at its voxels. The density only sets the thickness of walls and struts; it never makes
a region solid.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage as ndi

from ..integration.lattice_sampling import cell_dimensions, plan_lattice_sampling
from ..manufacturing.structures import ManufacturingStructureOptions
from .analytic_shapes import _voxel_origin_cell
from .bore_constraints import bore_clearance_field, source_bore_records
from .cell_field import CellField
from .density_grading import graded_density
from .lattice_boundary import geometry_triangle_mesh
from .lattice_cells import lattice_cells
from .lattice_connectivity import close_small_pockets, join_loose_pieces, remove_loose_material
from .lattice_density import CellDensity, filled_volume
from .lattice_edges import squared_edges
from .lattice_grid import LatticeGrid, resample
from .lattice_measure import measure_channels, measure_lattice
from .lattice_surface import (
    contour_lattice,
    enclosed_volume,
    is_closed,
    signed_shell_volumes,
)
from .strut_network import NetworkCells
from .triangle_distance import TriangleDistance

#: Largest error of the relative density of the cells, as a share of it, and rounds to reach it.
DENSITY_TOLERANCE = 0.003
DENSITY_ROUNDS = 4
#: Thinner material is not left over at the surface of the part, as a share of the wall or strut there. Half of
#: one that lies in the surface stays.
FILM_SHARE = 0.35
#: Limits of the factor on the cell densities that corrects the volume of an optimized lattice.
VOLUME_CORRECTION = 0.8, 1.25
REGION_TOO_SMALL = "A non-design region is too small for the lattice grid. Use a finer resolution."


def _voxel_centers(shape, lower, cell) -> tuple[np.ndarray, ...]:
    return tuple(lower[d] + (np.arange(shape[d]) + 0.5) * cell[d] for d in range(3))


def _union(first: np.ndarray, second: np.ndarray, fillet: float) -> np.ndarray:
    """Union of two level fields, with a fillet of this radius where their surfaces meet."""
    if fillet <= 0.0:
        return np.maximum(first, second, out=first)
    with np.errstate(invalid="ignore", over="ignore"):
        share = np.clip(0.5 + 0.5 * (second - first) / fillet, 0.0, 1.0)
        blended = second * share + first * (1.0 - share) + fillet * share * (1.0 - share)
    # Far from a strut the level of an irregular network is minus infinity.
    return np.where(np.isfinite(blended), blended, np.maximum(first, second)).astype(np.float32)


def _voxel_mask_distance(mask, grid: LatticeGrid, lower, cell, *, smooth: bool = False) -> np.ndarray:
    """Signed distance to the material of a voxel mask, without the steps of the voxels if ``smooth``."""
    padded = np.pad(np.asarray(mask, dtype=bool), 2)
    distance = (ndi.distance_transform_edt(padded, sampling=cell)
                - ndi.distance_transform_edt(~padded, sampling=cell))
    # The two transforms measure to voxel centers, half a voxel beyond the border between them.
    distance -= 0.5 * float(np.mean(cell)) * np.sign(distance)
    if smooth:
        distance = ndi.gaussian_filter(distance, 1.0)
    return resample(distance, _voxel_centers(padded.shape, lower - 2.0 * cell, cell), grid.axes)


@dataclass
class PartFields:
    """Distance fields of the part and its regions on the sampling grid."""

    grid: LatticeGrid
    part: np.ndarray
    solid: np.ndarray | None = None
    void: np.ndarray | None = None
    #: Samples in the non-design regions, which the lattice has to connect
    anchors: np.ndarray | None = None

    def inside(self) -> np.ndarray:
        """Samples that may hold material."""
        inside = self.part > 0.0
        return inside if self.void is None else inside & (self.void < 0.0)

    def allowed(self) -> np.ndarray:
        """Level field of the space that may hold material."""
        return self.part if self.void is None else np.minimum(self.part, -self.void)

    def core(self, skin: float) -> np.ndarray:
        """Level field of the space for the cells: without the skin and the non-design regions."""
        core = np.minimum(self.allowed(), self.part - np.float32(skin)) if skin > 0.0 else self.allowed()
        return core if self.solid is None else np.minimum(core, -self.solid)

    def add_solid(self, level: np.ndarray) -> None:
        self.solid = level if self.solid is None else np.maximum(self.solid, level, out=self.solid)

    def add_void(self, level: np.ndarray) -> None:
        self.void = level if self.void is None else np.maximum(self.void, level, out=self.void)


@dataclass
class Lattice:
    """Samples that hold material, their surface, and what the clean-up changed."""

    material: np.ndarray
    mesh: trimesh.Trimesh
    connectivity: dict[str, Any]


@dataclass
class CellFit:
    """Offset of the cell walls that gives the requested relative density."""

    cells: CellDensity
    #: Half the wall or strut thickness in mm, one value or a field
    half_thickness: np.ndarray
    #: Volume of the skin and the non-design regions
    fixed_volume: float = 0.0
    requested: float = 1.0
    offset: float = 0.0

    def density_of(self, solid_volume: float) -> float:
        """Relative density of the cells in a lattice of this volume."""
        return (solid_volume - self.fixed_volume) / self.cells.volume


class _LatticeBuild:
    """One run from the cell definition to the triangle surface."""

    def __init__(self, density, bounds, options, source_geometry, *, quality, stage):
        self.density = np.asarray(density, dtype=float)
        if self.density.ndim != 3 or not self.density.size or not np.isfinite(self.density).all():
            raise ValueError("The lattice needs a 3D density field with finite values.")
        self.voxel_origin, self.voxel = _voxel_origin_cell(self.density.shape, bounds)
        self.options = options
        self.design = options.in_mm(float(np.mean(self.voxel)))
        self.stage = stage
        self.source = source_geometry
        # The cells are laid out in the box of the part. A rough mesh gives its size.
        rough = self.triangles(source_geometry, 0.35 * float(np.min(self.voxel)))
        box = rough.bounds.astype(float)
        smallest_cell, self.thinnest = cell_dimensions(self.design, box)
        self.intervals, spacing, self.sampling = plan_lattice_sampling(
            box[1] - box[0], smallest_cell, self.thinnest, options.family, quality)
        # No sample lies on the box, where a whole plane of zero distances would give flat triangles.
        axes = tuple(box[0][d] + (np.arange(-1, self.intervals[d] + 2) + 0.5) * spacing[d] for d in range(3))
        self.grid, self.spacing = LatticeGrid(axes, *box), spacing
        self.tolerance = float(np.clip(0.35 * np.min(spacing), 1e-6, 0.1))

    # -- part and regions --------------------------------------------------------

    def triangles(self, source, tolerance=None) -> trimesh.Trimesh:
        tolerance = float(np.clip(tolerance, 1e-6, 0.1)) if tolerance else self.tolerance
        return geometry_triangle_mesh(source, tolerance)

    def distance(self, mesh) -> np.ndarray:
        # Farther inside only a grading by the distance reads the values, and it needs no exact ones.
        band = 3.0 * float(np.max(self.spacing)) + self.thinnest + self.design.skin_thickness_voxels + self.design.smooth_blend_radius_mm
        return TriangleDistance(mesh.vertices, mesh.faces).on_grid(self.grid.axes, band)

    def part_fields(self, original, solids, solid_mask, dense_zone) -> PartFields:
        """Sample the part, its solid regions and its bores."""
        self.stage("Measuring the distance to the part")
        self.part_mesh = self.triangles(self.source)
        level = self.distance(self.part_mesh)
        limit = None
        if original is not None and original is not self.source:
            limit = self.distance(self.triangles(original))
            level = np.minimum(level, limit)
        if not np.any(level > 0.0):
            raise ValueError("The body is thinner than the lattice grid, or it is not closed. Use a finer resolution.")
        fields = PartFields(self.grid, level)
        bores = source_bore_records(original) or source_bore_records(self.source)
        if bores:
            fields.add_void(bore_clearance_field(self.grid.axes, bores, self.spacing))
        regions = [self.distance(self.triangles(shape)) for shape in solids]
        if solid_mask is not None and np.any(solid_mask):
            regions.append(self.mask_distance(solid_mask))
        for region in regions:
            # A non-design layer can reach out of the part.
            np.minimum(region, level if limit is None else limit, out=region)
            if not np.any(region > 0.0 if fields.void is None else (region > 0.0) & (fields.void < 0.0)):
                raise ValueError(REGION_TOO_SMALL)
            fields.add_solid(region)
        if fields.solid is not None:
            fields.anchors = fields.solid > 0.0
            # The surface of an optimized part only comes close to a non-design region.
            np.maximum(fields.part, fields.solid, out=fields.part)
        if dense_zone is not None and np.any(dense_zone):
            fields.add_solid(self.mask_distance(dense_zone, smooth=True))
        return fields

    def mask_distance(self, mask, *, smooth: bool = False) -> np.ndarray:
        return _voxel_mask_distance(mask, self.grid, self.voxel_origin, self.voxel, smooth=smooth)

    # -- cells -------------------------------------------------------------------

    def relative_density(self, fields: PartFields):
        """Return the relative density of the cells, and a report if it is graded."""
        design = self.design
        if design.variable_density:
            sampled = resample(self.density, _voxel_centers(self.density.shape, self.voxel_origin, self.voxel),
                               self.grid.axes)
            return np.clip(sampled, design.minimum_relative_density, design.maximum_relative_density), None
        if design.grading_mode == "Uniform":
            return design.target_relative_density, None
        graded = graded_density(design, self.grid, fields.part)
        return graded, {"mode": design.grading_mode, "minimum_density": design.grading_min_density,
                        "maximum_density": design.grading_max_density,
                        "mean_requested_density": float(np.mean(graded[fields.part > 0.0]))}

    def volume_correction(self, fields: PartFields, density, allowed_volume: float, target_volume: float) -> float:
        """Factor on the cell densities that gives the lattice, without its skin, the target volume.

        The voxels of the optimization and the smooth body enclose slightly different volumes.
        """
        core = fields.core(0.0)
        room = filled_volume(core, self.spacing)
        mean = float(np.mean(density[core > 0.0])) if np.any(core > 0.0) else 0.0
        if room <= 0.0 or mean <= 0.0:
            return 1.0
        wanted = (target_volume - (allowed_volume - room)) / room
        return float(np.clip(wanted / mean, *VOLUME_CORRECTION))

    def fit(self, cells: CellField, fields: PartFields, density, target_volume=None) -> tuple[Lattice, CellFit]:
        """Return the lattice whose cells have the requested mean density.

        The cut at the part, the fillets and the straight edges of the triangles change the volume
        of the cells. So the density is measured on the surface, and the walls are moved until it is
        right. The skin and the non-design regions do not count as cells.
        """
        half, thinnest = cells.half_thickness(density), cells.half_thickness(None)
        core = fields.core(self.design.skin_thickness_voxels)
        allowed_volume = filled_volume(fields.allowed(), self.spacing)
        fit = CellFit(CellDensity(cells.level(half), core, self.spacing), half)
        if self.design.skin_thickness_voxels > 0.0 or fields.solid is not None:
            fit.fixed_volume = max(allowed_volume - fit.cells.volume, 0.0)
        if not fit.cells.samples:
            return self.finish(cells.level(half), fields, half), fit
        fit.requested = float(density) if np.ndim(density) == 0 else float(np.mean(density[core > 0.0]))
        if target_volume is not None:
            fit.requested *= self.volume_correction(fields, density, allowed_volume, target_volume)
        del core
        if fit.requested >= 1.0 - 1e-6:
            return self.finish(fields.part.copy(), fields, 0.0), fit
        share = fit.requested
        for attempt in range(DENSITY_ROUNDS):
            fit.offset = fit.cells.offset_for(share)
            fit.half_thickness = half + np.float32(fit.offset)
            if fit.offset < 0.0:
                fit.half_thickness = np.maximum(fit.half_thickness, thinnest)
            # The first round only finds the size of the error, so it skips the loose pieces.
            lattice = self.finish(cells.level(fit.half_thickness), fields, fit.half_thickness, clean=attempt > 0)
            built = fit.density_of(enclosed_volume(lattice.mesh))
            if built <= 0.0 or attempt and abs(built / fit.requested - 1.0) < DENSITY_TOLERANCE:
                break
            share = min(share * fit.requested / built, 1.0 - 1e-6)
        return lattice, fit

    def finish(self, level: np.ndarray, fields: PartFields, half_thickness, *, clean: bool = True) -> Lattice:
        """Add the skin and the regions, clean up loose pieces and pockets, and contour the surface."""
        level = self.combine(level, fields, half_thickness)
        added, connectivity = 0, {}
        if clean:
            if self.options.repair_connections:
                added = join_loose_pieces(level, fields, self.thinnest, self.spacing)
            connectivity = remove_loose_material(level, fields, self.spacing)
            close_small_pockets(level, fields, self.thinnest**3, self.spacing)
        return Lattice(level > 0.0, contour_lattice(level, self.spacing, self.grid.origin),
                       {**connectivity, "repaired_samples": added})

    def film(self, half_thickness):
        """Depth below the surface in which the cells continue straight, one value or a field."""
        family = self.options.family
        if not (family.has_walls or family.has_struts):  # the "half thickness" of a network is only a level
            half_thickness = 0.5 * self.thinnest
        return np.minimum(2.0 * FILM_SHARE * np.asarray(half_thickness, dtype=np.float32), np.float32(self.thinnest))

    def combine(self, level: np.ndarray, fields: PartFields, half_thickness) -> np.ndarray:
        """Add the skin and the solid regions, and cut the cells at the part and the bores, in place."""
        fillet = self.design.smooth_blend_radius_mm
        if self.design.skin_thickness_voxels <= 0.0:
            level = squared_edges(level, fields.allowed(), self.spacing, self.film(half_thickness))
        else:
            level = _union(level, self.design.skin_thickness_voxels - fields.part, fillet)
        if fields.solid is not None:
            level = _union(level, fields.solid, fillet)
        if fields.void is not None:
            np.minimum(level, -fields.void, out=level)
        return np.minimum(level, fields.part, out=level)

def _wall_label(family) -> str:
    return "Strut diameter" if family.has_struts else "Wall thickness"


def recover_geometry_lattice(density, bounds, options: ManufacturingStructureOptions, *, source_geometry,
                             source_cad_shape=None, solid_shapes: Iterable = (), solid_mask=None, dense_zone=None, target_volume: float | None = None,
                             quality: str, stage: Callable[[str], None] = lambda label: None) -> dict[str, Any]:
    """Fill ``source_geometry`` with cells and return the surface with its measured values.

    ``density`` holds the relative density of a lattice optimization in its analysis voxels; an
    infill only takes the size of the voxels from it. ``solid_shapes`` or the voxels of
    ``solid_mask`` are non-design regions, and the voxels of ``dense_zone`` are built solid too. An
    optimized lattice gets the ``target_volume``, and its skin comes on top.
    """
    build = _LatticeBuild(density, bounds, options, source_geometry, quality=quality, stage=stage)
    fields = build.part_fields(source_cad_shape, tuple(solid_shapes), solid_mask, dense_zone)

    build.stage("Generating lattice cells")
    relative, grading = build.relative_density(fields)
    cells = lattice_cells(build.design, build.grid, fields.part)
    lattice, fit = build.fit(cells, fields, relative, target_volume)
    size_grading = cells.report.pop("cell_size_grading", None)
    material = lattice.material
    built = int(np.count_nonzero(material))
    if not built:
        raise ValueError("The lattice has no material. Use smaller cells or a higher relative density.")
    build.stage("Checking the lattice surface")
    mesh = lattice.mesh
    if not is_closed(mesh.faces):
        raise ValueError("The lattice surface is not closed. Use a finer resolution.")
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)

    build.stage("Measuring the lattice")
    shells, _ = signed_shell_volumes(vertices, faces)
    volume = float(shells.sum())
    outer, cavities = int(np.count_nonzero(shells > 0.0)), int(np.count_nonzero(shells < 0.0))
    inside = fields.part > 0.0
    sample_volume = float(np.prod(build.spacing))
    same_part = fields.solid is None and (source_cad_shape is None or source_cad_shape is source_geometry)
    part_volume = (abs(float(build.part_mesh.volume)) if same_part
                   else int(np.count_nonzero(inside)) * sample_volume)
    part_distance = TriangleDistance(build.part_mesh.vertices, build.part_mesh.faces)
    measured = measure_lattice(
        vertices, faces, distance_to_part=part_distance.at_points, material=material, inside=inside,
        spacing=build.spacing, solid_volume=volume, part_volume=part_volume,
        build_direction=options.build_direction, overhang_limit_deg=options.overhang_limit_deg)
    family = options.family
    channels: dict[str, Any] = {}
    if family.is_tpms and family.wall_mode == "sheet":
        channels = measure_channels(cells.values, material, inside, build.spacing)

    member = measured.get("median_wall_thickness_mm")
    return {
        "vertices": vertices,
        "faces": faces,
        "volume": volume,
        "is_watertight": True,
        "is_winding_consistent": True,
        "lattice_diagnostics": measured,
        "dual_channel_report": channels,
        "lattice_network": cells.beams(fit.half_thickness) if isinstance(cells, NetworkCells) else None,
        "source_lattice_geometry": {"vertices": np.asarray(build.part_mesh.vertices),
                                    "faces": np.asarray(build.part_mesh.faces, dtype=np.int64)},
        "surface_backend": "Level fields of the cells cut at the CAD or STL surface",
        "surface_quality_preset": quality,
        "manufacturing_structure": options.display_name,
        "manufacturing_reference_volume": built * sample_volume,
        "effective_recovery_cutoff": 0.5,
        "structure_resolution_scale": float(np.mean(build.voxel) / np.mean(build.spacing)),
        "resolved_structure_options": asdict(options),
        "recovery_grid_shape": [int(count) for count in build.intervals],
        "mesh_reduction": {"reduced": False, "reason": "Contour of the exact geometry kept"},
        "lattice_sizing": {
            "requested_cell_density": fit.requested,
            "cell_relative_density": fit.density_of(volume) if fit.cells.samples else None,
            "mesh_relative_density": volume / part_volume,
            "achieved_relative_density": built / max(int(np.count_nonzero(inside)), 1),
            "target_relative_density": options.target_relative_density,
            "fixed_material_fraction": fit.fixed_volume / part_volume,
            "built_member": {"label": _wall_label(family), "value": member} if member else {},
            "member_thickness_model_units": build.design.member_thickness_voxels,
            "cell_level_offset_model_units": fit.offset,
            "grading": grading,
            "cell_size_grading": size_grading,
            "stochastic_cell": cells.report or None,
        },
        "lattice_connectivity": {**lattice.connectivity, "component_count": outer},
        "surface_quality": {
            "self_intersecting_faces": 0,
            "faces": len(faces),
            "connected_components": len(shells),
            "positive_outer_shell_count": outer,
            "negative_cavity_shell_count": cavities,
            "is_watertight": True,
        },
        "surface_recovery_report": {
            "analysis_occupancy_used_for_boundary": False,
            "sampling_spacing": build.spacing.tolist(),
            "sampling_plan": build.sampling,
            "source_tessellation_tolerance": build.tolerance,
            "envelope_accuracy": {"contour_cell_half_diagonal": 0.5 * float(np.linalg.norm(build.spacing))},
            "part_box": [build.grid.lower.tolist(), build.grid.upper.tolist()],
            "source_envelope_mesh_volume": abs(float(build.part_mesh.volume)),
        },
        "manufactured_density": material[1:-2, 1:-2, 1:-2].astype(np.uint8),
    }


__all__ = ["recover_geometry_lattice"]
