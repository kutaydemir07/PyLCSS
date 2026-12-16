# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings and run entry of lattice infill without optimization."""

from __future__ import annotations

import logging
import math
from typing import Any

from pylcss.input_values import as_bool
from ..geometry.lattice_fields import CELL_SIZE_GRADING_MODES, FIELD_CELL_SIZE_MODES
from ..manufacturing.lattice_families import family_for
from .lattice_definition import LatticeDefinitionMixin
from .study_settings import DensityStudySettings

logger = logging.getLogger(__name__)

# Requested pitch as a fraction of the body's characteristic span. The actual
# integer grid and any pitch adjustment are resolved against the build budget.
AUTOMATIC_FINENESS_FRACTIONS: dict[str, float] = {
    "Coarse": 1.0 / 3.0,
    "Medium": 1.0 / 4.0,
    "Fine": 1.0 / 5.0,
    "Very Fine": 1.0 / 6.0,
}
DEFAULT_FINENESS = "Medium"

# Rasterization budgets; these are application resource presets.
BUILD_VOXEL_BUDGET: dict[str, int] = {
    "Standard": 1_000_000,
    "High": 2_000_000,
    "Professional": 3_500_000,
}
DEFAULT_BUILD_QUALITY = "High"

# Empirical raster-resolution allowances, checked against the delivered mesh.
# They are not printer capabilities or constants established by the AMR paper.
MINIMUM_BUILD_WALL_VOXELS = 1.5

#: Revision of the geometry definitions saved with each infill study.
LATTICE_GEOMETRY_REVISION = 2

# Conservative wall-to-pitch estimate of sheet and prismatic walls for the
# initial build-resolution plan. Other families use their calibrated member.
WALL_PITCH_CONSTANT_SURFACE = 0.25


class LatticeInfillSettings(LatticeDefinitionMixin, DensityStudySettings):
    """Generate uniform lattice geometry inside an existing body.

    This node has no material, support, load, or optimizer controls. Recovery
    sizes walls/struts toward the relative-density target and reports the
    achieved density and geometry checks. It performs no mechanical solve.
    """

    KIND = "lattice"
    TITLE = "Lattice Infill"

    def declare(self) -> None:
        super().declare()
        self.set_property("density_cutoff", 0.5)
        self.set_property("visualization", "CAD")
        self.set_property("cad_export_filename", "lattice_infill.stl")
        self.set_property("cad_export_format", "STL")
        for axis in ("nelx", "nely", "nelz"):
            self.create_property(axis, 4, widget_type="int")
        self.create_property(
            "infill_cell_size_mode",
            "Automatic",
            widget_type="combo",
            items=["Automatic", "Manual"],
        )
        self.create_property(
            "infill_fineness",
            DEFAULT_FINENESS,
            widget_type="combo",
            items=list(AUTOMATIC_FINENESS_FRACTIONS),
        )
        self.create_property("infill_cell_size_mm", 10.0, widget_type="float")
        # Geometry definitions a saved file was written with (see
        # ``migrate_saved_settings``); not a user setting.
        self.create_property("lattice_geometry_revision", LATTICE_GEOMETRY_REVISION, widget_type="int")
        self.create_property("infill_allow_pitch_coarsening", False, widget_type="bool")
        self.create_property(
            "infill_skin_mode",
            "None",
            widget_type="combo",
            items=["None", "Automatic", "Manual"],
        )
        self.create_property("infill_skin_thickness_mm", 0.0, widget_type="float")
        self.create_property(
            "infill_build_quality",
            DEFAULT_BUILD_QUALITY,
            widget_type="combo",
            items=list(BUILD_VOXEL_BUDGET),
        )
        # Spatial transforms & coordinate systems
        self.create_property(
            "infill_coordinate_system",
            "Cartesian",
            widget_type="combo",
            items=["Cartesian", "Cylindrical", "Spherical"],
        )
        self.create_property("infill_cell_size_y_mm", 0.0, widget_type="float")
        self.create_property("infill_cell_size_z_mm", 0.0, widget_type="float")
        self.create_property("infill_rotation_x_deg", 0.0, widget_type="float")
        self.create_property("infill_rotation_y_deg", 0.0, widget_type="float")
        self.create_property("infill_rotation_z_deg", 0.0, widget_type="float")
        self.create_property("infill_phase_offset_x", 0.0, widget_type="float")
        self.create_property("infill_phase_offset_y", 0.0, widget_type="float")
        self.create_property("infill_phase_offset_z", 0.0, widget_type="float")
        self.create_property("infill_cylindrical_axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        self.create_property("infill_cylindrical_circumferential_cells", 12, widget_type="int")
        self.create_property("infill_extrusion_axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        # Functional grading & hybrid multi-morphology blending
        from ..geometry.lattice_fields import GRADING_MODES

        self.create_property(
            "infill_grading_mode",
            "Uniform",
            widget_type="combo",
            items=list(GRADING_MODES),
        )
        self.create_property("infill_grading_min_density", 0.15, widget_type="float")
        self.create_property("infill_grading_max_density", 0.55, widget_type="float")
        self.create_property("infill_grading_formula", "", widget_type="str")
        self.create_property("infill_grading_attractors", "", widget_type="str")
        self.create_property("infill_grading_field_path", "", widget_type="str")
        self.create_property("infill_grading_field_invert", False, widget_type="bool")
        self.create_property(
            "infill_cell_size_grading_mode",
            "Uniform",
            widget_type="combo",
            items=list(CELL_SIZE_GRADING_MODES),
        )
        self.create_property("infill_cell_size_end_mm", 0.0, widget_type="float")
        self.create_property("infill_cell_size_formula", "", widget_type="str")
        self.create_property("infill_cell_size_field_path", "", widget_type="str")
        self.create_property("infill_hybrid_second_family", "", widget_type="str")
        self.create_property(
            "infill_hybrid_blend_axis",
            "Z",
            widget_type="combo",
            items=["X", "Y", "Z", "Radial", "Surface"],
        )
        self.create_property("infill_hybrid_transition_width", 0.15, widget_type="float")
        self.create_property("infill_smooth_blend_radius_mm", 0.0, widget_type="float")
        self.create_property("infill_normalize_tpms_thickness", False, widget_type="bool")
        # Spinodoid / Voronoi parameters
        self.create_property("infill_spinodoid_theta_x", 90.0, widget_type="float")
        self.create_property("infill_spinodoid_theta_y", 90.0, widget_type="float")
        self.create_property("infill_spinodoid_theta_z", 90.0, widget_type="float")
        self.create_property("infill_voronoi_seed_count", 0, widget_type="int")
        self.create_property("infill_mesh_lattice_file", "", widget_type="str")
        self.create_property("infill_effective_stiffness", False, widget_type="bool")
        self.create_property("infill_surface_remesh", False, widget_type="bool")
        self.create_property("infill_mesh_lattice_cell", "Mesh edges", widget_type="str")
        # AM printability parameters
        self.create_property("infill_build_direction", "+Z", widget_type="combo", items=["+Z", "+X", "+Y", "-Z", "-X", "-Y"])
        self.create_property("infill_overhang_limit_deg", 45.0, widget_type="float")

    # â”€â”€ settings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def resolve_infill_cell_size(self, characteristic_span: float) -> float:
        """Return the cell pitch this infill will actually build, in model units.

        Normally the requested pitch. When the build-quality budget cannot
        carry it — see :meth:`resolve_build_plan` — the pitch the plan settled
        on is returned instead, so the manufacturing options and the grid
        describe the same lattice rather than disagreeing by whatever the
        budget removed.
        """
        planned = getattr(self, "_resolved_infill_cell_size", None)
        if planned is not None:
            return float(planned)
        return self.requested_infill_cell_size(characteristic_span)

    def requested_infill_cell_size(self, characteristic_span: float) -> float:
        """Return the cell pitch the current settings ask for, in model units.

        ``characteristic_span`` is a representative size of the body being
        filled. Automatic fineness is stated against it, because a pitch that
        is sensible for a 300 mm bracket is meaningless on a 20 mm boss and the
        user has no way to convert between the two by eye.
        """
        manual = (
            str(self.get_property("infill_cell_size_mode") or "Automatic")
            .strip()
            .lower()
            == "manual"
        )
        if manual:
            requested = float(self.get_property("infill_cell_size_mm") or 0.0)
            if math.isfinite(requested) and requested > 0.0:
                return requested
            raise ValueError("Manual infill needs a finite positive cell size.")
        fraction = AUTOMATIC_FINENESS_FRACTIONS.get(
            str(self.get_property("infill_fineness") or DEFAULT_FINENESS).strip(),
            AUTOMATIC_FINENESS_FRACTIONS[DEFAULT_FINENESS],
        )
        span = float(characteristic_span)
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError(
                "Automatic cell sizing requires a body with positive dimensions in all three axes."
            )
        return span * fraction

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        # Always written, so a file without it is known to predate it.
        data["settings"]["lattice_geometry_revision"] = int(self.get_property("lattice_geometry_revision"))
        return data

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Carry a file saved under older geometry definitions over unchanged.

        Revision 2: a honeycomb's cell size is its across-corners width. Older
        files gave the circumradius, so a manual size doubles to keep the
        delivered hexagons. Returns notes for the user.
        """
        notes: list[str] = []
        try:
            revision = int(saved.get("lattice_geometry_revision") or 1)
        except (TypeError, ValueError):
            revision = 1
        if revision >= LATTICE_GEOMETRY_REVISION:
            return notes
        self.set_property("lattice_geometry_revision", LATTICE_GEOMETRY_REVISION, push_undo=False)
        family = family_for(self.get_property("structure_mode"))
        manual = str(self.get_property("infill_cell_size_mode") or "").strip().lower() == "manual"
        if family is not None and family.key == "honeycomb" and manual:
            changed = []
            for name in ("infill_cell_size_mm", "infill_cell_size_y_mm", "infill_cell_size_z_mm",
                         "infill_cell_size_end_mm"):
                try:
                    value = float(self.get_property(name) or 0.0)
                except (TypeError, ValueError):
                    continue
                if value > 0.0:
                    self.set_property(name, 2.0 * value, push_undo=False)
                    changed.append((name, value))
            if changed:
                size = dict(changed).get("infill_cell_size_mm")
                detail = f" from {size:g} mm to {2.0 * size:g} mm" if size else ""
                notes.append(
                    f"Honeycomb cell size changed{detail}. Older files gave the hexagon's "
                    "circumradius as the cell size; it is now the across-corners width, as for "
                    "the topology lattice. The delivered hexagons are the same size as before."
                )
        return notes

    def required_cell_voxels(self) -> float:
        """Build voxels per cell the current family and density need.

        Use the larger of the family's opening-resolution floor and an
        empirical wall-resolution allowance at the requested density. These
        planning estimates do not guarantee delivered wall thickness or mass;
        the recovered geometry reports its measured density and connectivity.
        """
        family = family_for(self.get_property("structure_mode"))
        if family is None:
            raise ValueError("Choose a supported lattice family.")
        family_floor = float(family.minimum_cell_voxels)
        try:
            density = float(self.get_property("lattice_target_relative_density") or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError("Infill relative density must be numeric.") from exc
        if not math.isfinite(density) or not 0.0 < density <= 1.0:
            raise ValueError(
                "Infill relative density must be greater than 0 and at most 1."
            )
        grading = str(self.get_property("infill_grading_mode") or "Uniform").strip()
        if grading != "Uniform":
            # A graded infill builds its thinnest walls at the low end of the
            # range; those are the ones the grid has to resolve.
            try:
                low = min(
                    float(self.get_property("infill_grading_min_density") or 0.0),
                    float(self.get_property("infill_grading_max_density") or 0.0),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Graded density limits must be numeric.") from exc
            if not math.isfinite(low) or not 0.0 < low < 1.0:
                raise ValueError("Graded density limits must be between 0 and 100%.")
            density = low
        if (family.is_tpms and family.wall_mode == "sheet") or family.is_prismatic:
            # Sheets and prismatic walls keep a conservative linear estimate
            # (their calibrated wall is 1.2-1.7x thicker): a thin wall loses
            # the most mass to sampling, over the largest area.
            wall_fraction = WALL_PITCH_CONSTANT_SURFACE * density
        else:
            # Struts grow with the square root of density, so a linear law
            # under-sized them 3-10x at low density and over-refined the
            # grid. Use the diameter or chord the family is calibrated to.
            from ..geometry.geometry_lattice import member_fraction_for_density

            wall_fraction = member_fraction_for_density(family, density)
        wall_floor = MINIMUM_BUILD_WALL_VOXELS / wall_fraction
        return max(family_floor, wall_floor)

    def _cell_size_field_mode(self) -> str | None:
        mode = str(self.get_property("infill_cell_size_grading_mode") or "Uniform").strip()
        return mode if mode in FIELD_CELL_SIZE_MODES else None

    def smallest_cell_size(self, pitch: float, bounds=None) -> float:
        """Smallest cell edge the infill builds at ``pitch``, in model units.

        Cell-size grading makes some cells smaller than the pitch; the build
        grid must resolve those, not only the nominal cell. A cell-size field
        (Formula, Field File) is absolute, so it needs the part's ``bounds``
        and does not change with the pitch, which then only sets the Y/Z aspect.
        """
        pitch = float(pitch)
        ratios = [1.0]
        for name in ("infill_cell_size_y_mm", "infill_cell_size_z_mm"):
            try:
                value = float(self.get_property(name) or 0.0)
            except (TypeError, ValueError):
                value = 0.0
            if value > 0.0:
                nominal = float(self.get_property("infill_cell_size_mm") or 0.0) or pitch
                ratios.append(value / nominal)
        field_mode = self._cell_size_field_mode()
        if field_mode is not None:
            if bounds is None:
                raise ValueError(f"{field_mode} cell-size grading needs the body to size its smallest cell.")
            from ..geometry.lattice_fields import cell_size_field_function, cell_size_field_minimum
            import numpy as np

            lower, upper = (np.asarray(value, dtype=float) for value in bounds)
            size_fn = cell_size_field_function(
                field_mode, lower, upper,
                formula=str(self.get_property("infill_cell_size_formula") or ""),
                field_path=str(self.get_property("infill_cell_size_field_path") or ""),
            )
            return cell_size_field_minimum(size_fn, lower, upper) * min(ratios)
        smallest = pitch * min(ratios)
        mode = str(self.get_property("infill_cell_size_grading_mode") or "Uniform").strip()
        if mode != "Uniform":
            try:
                end = float(self.get_property("infill_cell_size_end_mm") or 0.0)
            except (TypeError, ValueError):
                end = 0.0
            if end > 0.0:
                smallest = min(smallest, end * min(ratios))
        return smallest

    def build_edge(self, pitch: float, bounds=None) -> float:
        """Build-grid edge that gives the smallest cell its required voxels."""
        return self.smallest_cell_size(pitch, bounds) / self.required_cell_voxels()

    def resolve_build_plan(
        self,
        span: tuple[float, float, float],
        requested_cell_size: float,
        bounds=None,
    ) -> tuple[float, tuple[int, int, int], bool]:
        """Return (pitch, grid, coarsened), with integer counts within budget.

        Automatic pitch may grow to preserve wall resolution. Manual pitch
        grows only when Allow Larger Cells is explicitly enabled. A cell-size
        field fixes its own smallest cell, so no pitch can relieve it.
        """
        extents = tuple(float(value) for value in span)
        pitch = float(requested_cell_size)
        if (
            len(extents) != 3
            or not math.isfinite(pitch)
            or pitch <= 0.0
            or any(not math.isfinite(value) or value <= 0.0 for value in extents)
        ):
            raise ValueError(
                "Lattice infill needs finite positive 3-D bounds and cell pitch."
            )
        voxels_per_cell = self.required_cell_voxels()
        def grid(edge):
            return tuple(max(4, math.ceil(value / edge)) for value in extents)

        quality = str(
            self.get_property("infill_build_quality") or DEFAULT_BUILD_QUALITY
        )
        if quality not in BUILD_VOXEL_BUDGET:
            raise ValueError("Choose a valid lattice grid resolution.")
        budget = BUILD_VOXEL_BUDGET[quality]
        from .lattice_fit import LatticeSamplingBudgetError

        field_mode = self._cell_size_field_mode()

        def check(cell_pitch):
            smallest = self.smallest_cell_size(cell_pitch, bounds)
            counts = grid(smallest / voxels_per_cell)
            if math.prod(counts) > budget:
                if field_mode is not None:
                    raise LatticeSamplingBudgetError(
                        f"The smallest cell of the {field_mode.lower()} cell-size field, {smallest:.3g} mm, "
                        f"needs {math.prod(counts):,} build voxels. This grid resolution allows {budget:,}. "
                        "Increase grid resolution or enlarge the smallest cell in the field."
                    )
                detail = f" (smallest graded cell {smallest:.3g} mm)" if smallest < cell_pitch * (1 - 1e-9) else ""
                raise LatticeSamplingBudgetError(
                    f"A {cell_pitch:g} mm cell{detail} needs {math.prod(counts):,} build voxels. "
                    f"This grid resolution allows {budget:,}. Increase grid resolution or allow larger cells."
                )
            self._surface_plan(cell_pitch, counts, quality, check_resources=False, bounds=bounds)
            return counts

        try:
            return pitch, check(pitch), False
        except LatticeSamplingBudgetError:
            manual = str(self.get_property("infill_cell_size_mode") or "").strip().lower() == "manual"
            if field_mode is not None or (manual and not as_bool(self.get_property("infill_allow_pitch_coarsening"))):
                raise

        lower = pitch
        upper = max(pitch, max(extents) * voxels_per_cell)
        counts = check(upper)
        for _ in range(40):
            candidate = (lower + upper) / 2.0
            try:
                candidate_counts = check(candidate)
            except LatticeSamplingBudgetError:
                lower = candidate
            else:
                upper, counts = candidate, candidate_counts
        return upper, counts, True

    def apply_guided_defaults(self) -> dict[str, Any]:
        """No guided solver defaults: there is no solve to configure."""
        return {}

    def _surface_plan(self, pitch, counts, quality, *, check_resources=True, bounds=None):
        from .lattice_fit import plan_lattice_sampling
        from .lattice_settings import infill_structure_options

        smallest = self.smallest_cell_size(pitch, bounds)
        edge = smallest / self.required_cell_voxels()
        options = infill_structure_options(self, self.get_property("structure_mode"), edge, pitch)
        _, _, surface = plan_lattice_sampling(
            [n * edge for n in counts], pitch, options.member_thickness_voxels * edge,
            options.family, quality, check_resources=check_resources,
            refined_pitch=smallest if smallest < pitch * (1.0 - 1e-9) else None,
        )
        return options.skin_thickness_voxels * edge, surface

    def estimate_infill(self, geometry) -> dict[str, Any]:
        """Resolve build dimensions without rasterizing geometry."""
        from .geometry_mapping import _mesh_bounds
        from .lattice_settings import _characteristic_bounds_span

        bounds = _mesh_bounds(geometry)
        if bounds is None:
            raise ValueError("Select a closed body to estimate the lattice dimensions.")
        span = tuple(float(hi - lo) for lo, hi in zip(*bounds))
        requested = self.requested_infill_cell_size(_characteristic_bounds_span(bounds))
        pitch, counts, coarsened = self.resolve_build_plan(span, requested, bounds)
        quality = self.get_property("infill_build_quality") or DEFAULT_BUILD_QUALITY
        skin, surface = self._surface_plan(pitch, counts, quality, bounds=bounds)
        minimum_skin_fraction = None
        if skin > 0.0:
            from ..geometry.non_design import design_domain_shape

            try:
                domain_shape = design_domain_shape(geometry)
                cached_vol = getattr(domain_shape, "_pylcss_cached_volume", None)
                if cached_vol is None:
                    cached_vol = float(domain_shape.Volume())
                    try:
                        domain_shape._pylcss_cached_volume = cached_vol
                    except Exception:
                        pass
                source_volume = cached_vol
            except (TypeError, ValueError, RuntimeError):
                source_volume = 0.0
            if source_volume > 0.0:
                # The inset solid fits inside the inset bounding box.
                core_bound = math.prod(max(value - 2. * skin, 0.) for value in span)
                minimum_skin_fraction = max(0., 1. - core_bound / source_volume)
        return {
            "requested_pitch": requested, "pitch": pitch, "grid": counts,
            "build_edge": self.build_edge(pitch, bounds),
            "coarsened": coarsened, "skin": skin, "surface": surface, "span": span,
            "minimum_skin_fraction": minimum_skin_fraction,
        }

    # â”€â”€ execution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _apply_build_grid(self) -> None:
        """Derive and store the cell pitch and build grid from the body."""
        self._resolved_infill_cell_size = None
        self._infill_pitch_coarsened = False
        estimate = self.estimate_infill(self.get_input_value("design_domain", None))
        cell_size = estimate["pitch"]
        span = estimate["span"]
        nelx, nely, nelz = estimate["grid"]
        self._resolved_infill_cell_size = float(cell_size)
        self._resolved_infill_voxel_size = float(estimate["build_edge"])
        self._infill_pitch_coarsened = estimate["coarsened"]
        self._requested_infill_cell_size = estimate["requested_pitch"]
        self.set_property("nelx", int(nelx))
        self.set_property("nely", int(nely))
        self.set_property("nelz", int(nelz))
        logger.info(
            "Lattice infill build grid: %dx%dx%d voxels for a %.3g pitch "
            "(%.1f voxels per cell).",
            nelx,
            nely,
            nelz,
            cell_size,
            cell_size / (span[0] / nelx) if span[0] > 0.0 else 0.0,
        )

    def run(
        self,
        progress_callback: Any = None,
        cancel_callback: Any = None,
        **kwargs: object,
    ) -> dict[str, Any] | None:
        """Generate the lattice infill without running a topology optimization solver."""
        self.clear_error()
        import time
        import numpy as np
        from .execution_setup import prepare_topology_study
        from .execution_output import (
            build_topology_output,
            finalize_topology_output,
        )
        from ..optimization.results import TopologyOptVoxelResult

        # Building an explicit lattice is minutes of rasterizing, contouring
        # and mesh cleanup with no iteration to report against, so a silent
        # progress bar is indistinguishable from a hang. Name the stage.
        def stage(text: str) -> None:
            if not callable(progress_callback):
                return
            try:
                progress_callback({"status_only": True, "stage": text}, None, 0, 0)
            except Exception:
                logger.debug("Lattice infill progress reporting failed.")

        stage("Setting up the lattice grid")
        try:
            self._apply_build_grid()
        except (TypeError, ValueError, OverflowError) as exc:
            self.set_error(str(exc))
            return None

        study = prepare_topology_study(self)
        if study is None:
            return None

        design_domain = np.asarray(study.design_domain, dtype=float)
        result = TopologyOptVoxelResult(
            density=design_domain,
            solve_time_s=0.0,
            n_iter=0,
            converged=True,
            message="Lattice infill generated successfully.",
            optimizer_used="None (Direct Infill)",
            formulation_used="Uniform Lattice Infill",
            recovery_density=design_domain,
            recovery_cutoff=0.5,
        )

        stage("Generating the lattice")
        recovery_started = time.perf_counter()
        output_context = build_topology_output(self, result, study, progress_stage_callback=stage)
        if output_context is None:
            return None
        recovery_time_s = time.perf_counter() - recovery_started
        stage("Checking the lattice geometry")
        finalization_started = time.perf_counter()
        output = finalize_topology_output(self, output_context)
        output["timing"] = {
            "optimization_s": 0.0,
            "recovery_s": float(recovery_time_s),
            "validation_and_cad_s": float(time.perf_counter() - finalization_started),
        }
        return output
