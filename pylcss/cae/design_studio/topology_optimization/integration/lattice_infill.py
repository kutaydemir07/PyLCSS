# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings and run entry of lattice infill without optimization."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from pylcss.cae.studies.geometry import resolve_data_path

from ..geometry.cell_size_field import CELL_SIZE_GRADING_MODES, FIELD_CELL_SIZE_MODES
from ..geometry.density_grading import GRADING_MODES
from ..geometry.mesh_lattice import MESH_EDGES
from ..manufacturing.cell_geometry import lowest_density
from ..manufacturing.lattice_families import FAMILIES, STRUT_FAMILIES, TPMS_FAMILIES, family_for
from ..manufacturing.structures import ManufacturingStructureOptions
from .lattice_definition import LatticeDefinitionMixin
from .lattice_sampling import (
    AUTOMATIC_SAMPLES,
    DEFAULT_LATTICE_QUALITY,
    LATTICE_RESOLUTIONS,
    MOST_SAMPLES,
    LatticeSamplingBudgetError,
    cell_dimensions,
    lowest_cell_density,
    plan_lattice_sampling,
)
from .lattice_settings import infill_structure_options
from .study_settings import DensityStudySettings

logger = logging.getLogger(__name__)

#: Cell sizes that follow the part, as a fraction of its size.
CELL_SIZES: dict[str, float] = {"Large": 1.0 / 3.0, "Medium": 1.0 / 4.0, "Small": 1.0 / 5.0, "Very Small": 1.0 / 6.0}
DEFAULT_CELL_SIZE = "Medium"
MANUAL = "Manual"
#: Such a cell is small enough for this many cells through the wall of the part.
CELLS_THROUGH_WALL = 2.0
#: Names of these sizes in files before revision 4.
_OLD_CELL_SIZES = {"Coarse": "Large", "Medium": "Medium", "Fine": "Small", "Very Fine": "Very Small"}
#: Cells that are laid out along axes, so that they can have different edges, turn and change in size.
LAID_OUT_CELLS = frozenset({"tpms", "strut", "prismatic"})

_TPMS_NAMES = [FAMILIES[key].display_name for key in TPMS_FAMILIES]
_STRUT_NAMES = [FAMILIES[key].display_name for key in STRUT_FAMILIES]

#: Revision of the definitions saved with each infill study.
LATTICE_GEOMETRY_REVISION = 4


class CellSizes(NamedTuple):
    """Edge lengths of a cell in mm, and the X size at the far end of a linear or radial grading."""

    x: float
    y: float
    z: float
    end: float = 0.0

    def scaled(self, factor: float) -> CellSizes:
        return CellSizes(*(factor * value for value in self))


@dataclass(frozen=True)
class InfillPlan:
    """Cells and sampling grid of an infill, before it is built. All lengths are in mm."""

    bounds: tuple[Any, Any]
    cells: CellSizes
    #: Cell definition with its lengths in mm
    design: ManufacturingStructureOptions
    #: Thickness of the thinnest wall or strut
    member: float
    #: Report of :func:`plan_lattice_sampling`
    sampling: dict[str, Any]

    @property
    def skin(self) -> float:
        return self.design.skin_thickness_voxels


@lru_cache(maxsize=8)
def _part_size_of_shape(shape) -> tuple[float, float]:
    from ..geometry.lattice_boundary import geometry_triangle_mesh
    from ..geometry.lattice_measure import SurfaceProbe

    box = shape.BoundingBox() if hasattr(shape, "BoundingBox") else None
    longest = max(box.xlen, box.ylen, box.zlen) if box is not None else None
    mesh = geometry_triangle_mesh(shape, 0.01 * longest if longest else 0.1)
    extent = float(np.cbrt(np.prod(mesh.extents)))
    return extent, float(np.median(SurfaceProbe(mesh.vertices, mesh.faces).thickness(400)))


def part_size(geometry) -> tuple[float, float]:
    """Mean edge length of the bounding box, and the typical wall thickness of the part, in mm."""
    from ..geometry.non_design import design_domain_shape

    try:
        shape = design_domain_shape(geometry)
    except (TypeError, ValueError):
        shape = None
    try:
        return _part_size_of_shape(geometry if shape is None else shape)
    except TypeError:  # not hashable
        return _part_size_of_shape.__wrapped__(geometry if shape is None else shape)


class LatticeInfillSettings(LatticeDefinitionMixin, DensityStudySettings):
    """Fill a body with lattice cells. There is no material, support or load, and no FEA. The walls
    or struts are sized for the relative density, and the density that was reached is reported.
    """

    KIND = "lattice"
    TITLE = "Lattice Infill"
    #: Settings that name a file the lattice reads
    FILE_SETTINGS = ("infill_grading_field_path", "infill_cell_size_field_path", "infill_mesh_lattice_file")

    def declare(self) -> None:
        super().declare()
        self.set_property("density_cutoff", 0.5)
        self.set_property("visualization", "CAD")
        self.set_property("cad_export_filename", "lattice_infill.stl")
        self.set_property("cad_export_format", "STL")
        self.create_property(
            "infill_cell_size_mode",
            DEFAULT_CELL_SIZE,
            widget_type="combo",
            items=[*CELL_SIZES, MANUAL],
        )
        self.create_property("infill_cell_size_mm", 10.0, widget_type="float")
        # Definitions a saved file was written with (see ``migrate_saved_settings``); not a user setting.
        self.create_property("lattice_geometry_revision", LATTICE_GEOMETRY_REVISION, widget_type="int")
        self.create_property(
            "infill_skin_mode",
            "None",
            widget_type="combo",
            items=["None", "Automatic", "Manual"],
        )
        self.create_property("infill_skin_thickness_mm", 0.0, widget_type="float")
        self.create_property(
            "infill_build_quality",
            DEFAULT_LATTICE_QUALITY,
            widget_type="combo",
            items=list(LATTICE_RESOLUTIONS),
        )
        # Coordinate systems and orientation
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
        self.create_property("infill_cylindrical_axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        self.create_property("infill_cylindrical_circumferential_cells", 12, widget_type="int")
        self.create_property("infill_extrusion_axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        # Density grading and transition between two cell types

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
        self.create_property("infill_grading_field_path", "", widget_type="file")
        self.create_property("infill_grading_field_invert", False, widget_type="bool")
        self.create_property(
            "infill_cell_size_grading_mode",
            "Uniform",
            widget_type="combo",
            items=list(CELL_SIZE_GRADING_MODES),
        )
        self.create_property("infill_cell_size_end_mm", 0.0, widget_type="float")
        self.create_property("infill_cell_size_formula", "", widget_type="str")
        self.create_property("infill_cell_size_field_path", "", widget_type="file")
        self.create_property("infill_hybrid_second_family", "", widget_type="combo", items=["", *_TPMS_NAMES])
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
        self.create_property("infill_mesh_lattice_file", "", widget_type="file")
        self.create_property("infill_effective_stiffness", False, widget_type="bool")
        self.create_property("infill_mesh_lattice_cell", MESH_EDGES, widget_type="combo",
                             items=[MESH_EDGES, *_STRUT_NAMES])
        # Limits for 3D printing
        self.create_property("infill_build_direction", "+Z", widget_type="combo", items=["+Z", "+X", "+Y", "-Z", "-X", "-Y"])
        self.create_property("infill_overhang_limit_deg", 45.0, widget_type="float")

    # -- settings ------------------------------------------------------------

    def _number(self, name: str, label: str) -> float:
        try:
            value = float(self.get_property(name) or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a number.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} must be finite and not negative.")
        return value

    def _manual_cell_size(self) -> bool:
        return self.get_property("infill_cell_size_mode") == MANUAL

    def requested_cell_sizes(self, geometry) -> CellSizes:
        """Cell sizes that the settings ask for, in mm."""
        end = self._number("infill_cell_size_end_mm", "End cell size")
        if self._manual_cell_size():
            x = self._number("infill_cell_size_mm", "Cell size")
            if x <= 0.0:
                raise ValueError("Enter a cell size greater than 0 mm.")
            if not self.has_own_cell_edges():
                return CellSizes(x, x, x, end)
            return CellSizes(x, self._number("infill_cell_size_y_mm", "Cell size Y") or x,
                             self._number("infill_cell_size_z_mm", "Cell size Z") or x, end)
        extent, wall = part_size(geometry)
        fraction = CELL_SIZES.get(self.get_property("infill_cell_size_mode"), CELL_SIZES[DEFAULT_CELL_SIZE])
        size = min(fraction * extent, wall / CELLS_THROUGH_WALL)
        return CellSizes(size, size, size, end)

    def has_own_cell_edges(self) -> bool:
        """Whether a cell can have different edges along X, Y and Z."""
        family = family_for(self.get_property("structure_mode"))
        return (family is not None and family.kind in LAID_OUT_CELLS
                and self.get_property("infill_coordinate_system") == "Cartesian")

    def file_path(self, name: str) -> Path | None:
        """File of one of the :attr:`FILE_SETTINGS`, or ``None`` if there is none."""
        return resolve_data_path(self.get_property(name), self._project_dir)

    def uses_number(self, name: str) -> bool:
        """Whether a design variable for this setting changes the lattice."""
        graded = self.get_property("infill_grading_mode") != "Uniform"
        if name == "lattice_target_relative_density":
            return not graded
        if name in {"infill_grading_min_density", "infill_grading_max_density"}:
            return graded
        if name == "infill_cell_size_mm":  # a mesh file sets the size of its cells
            return not (family_for(self.get_property("structure_mode")).is_mesh_lattice
                        and self.get_property("infill_mesh_lattice_file"))
        return True

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        # Always written, so a file without it is known to predate it.
        data["settings"]["lattice_geometry_revision"] = int(self.get_property("lattice_geometry_revision"))
        return data

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Give a file that was saved under older definitions the same lattice; return notes for the user.

        Revision 2: a honeycomb's cell size is its across-corners width. Older
        files gave the circumradius, so a manual size doubles to keep the
        delivered hexagons. Revision 3: the relative density is the density of
        the cells; before, it included the skin. Revision 4: the cell size has
        one setting; before, an automatic size had a second one for its fineness.
        """
        notes: list[str] = []
        try:
            revision = int(saved.get("lattice_geometry_revision") or 1)
        except (TypeError, ValueError):
            revision = 1
        if revision >= LATTICE_GEOMETRY_REVISION:
            return notes
        self.set_property("lattice_geometry_revision", LATTICE_GEOMETRY_REVISION, push_undo=False)
        if not self._manual_cell_size():
            self.set_property("infill_cell_size_mode", _OLD_CELL_SIZES.get(
                saved.get("infill_fineness"), DEFAULT_CELL_SIZE), push_undo=False)
        if revision >= 3:
            return notes
        if str(self.get_property("infill_skin_mode") or "None") != "None":
            notes.append("The relative density is now the density of the cells. In older files it included the skin.")
        if revision >= 2:
            return notes
        family = family_for(self.get_property("structure_mode"))
        if family is not None and family.key == "honeycomb" and self._manual_cell_size():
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
                    f"Honeycomb cell size changed{detail}. Older files used the circumradius of "
                    "the hexagon. Now it is the width across corners. The hexagons have the same "
                    "size as before."
                )
        return notes

    def _design_options(self, sizes: CellSizes):
        """Cell definition in mm."""
        return infill_structure_options(self, sizes, 1.0)

    def _check_density(self, options) -> None:
        density = lowest_cell_density(options)
        if not math.isfinite(density) or not 0.0 < density <= 1.0:
            raise ValueError("The relative density must be greater than 0 and at most 100%.")
        limit = lowest_density(options.mode)
        if density <= limit:
            raise ValueError(f"{options.family.label} cells are connected only above {limit:.0%} relative density.")

    def _plan_surface(self, sizes: CellSizes, bounds, *, check_resources: bool):
        options = self._design_options(sizes)
        self._check_density(options)
        cell, member = cell_dimensions(options, bounds)
        span = [float(high) - float(low) for low, high in zip(*bounds)]
        _, _, report = plan_lattice_sampling(
            span, cell, member, options.family, self.get_property("infill_build_quality"),
            most_samples=MOST_SAMPLES if self._manual_cell_size() else AUTOMATIC_SAMPLES,
            check_resources=check_resources)
        return options, member, report

    def plan_build(self, requested: CellSizes, bounds):
        """Return the cell sizes that are built, their options in mm, the thinnest wall or strut
        and the sampling grid.

        If the resolution cannot show the cells, a size that follows the part grows until it can.
        """
        try:
            return requested, *self._plan_surface(requested, bounds, check_resources=True)
        except LatticeSamplingBudgetError:
            by_field = self.get_property("infill_cell_size_grading_mode") in FIELD_CELL_SIZE_MODES
            if by_field or self._manual_cell_size():
                raise
        low, high = 1.0, 1.0
        while True:
            high *= 2.0
            try:
                self._plan_surface(requested.scaled(high), bounds, check_resources=False)
                break
            except LatticeSamplingBudgetError:
                low = high
        while high / low > 1.002:
            middle = math.sqrt(low * high)
            try:
                self._plan_surface(requested.scaled(middle), bounds, check_resources=False)
                high = middle
            except LatticeSamplingBudgetError:
                low = middle
        sizes = requested.scaled(high)
        return sizes, *self._plan_surface(sizes, bounds, check_resources=True)

    def estimate_infill(self, geometry) -> InfillPlan:
        """Sizes of the cells and of the sampling grid, without building them."""
        from .geometry_mapping import mesh_bounds

        bounds = mesh_bounds(geometry)
        if bounds is None:
            raise ValueError("Select a closed body to fill.")
        return InfillPlan(bounds, *self.plan_build(self.requested_cell_sizes(geometry), bounds))

    # -- execution -----------------------------------------------------------

    def run(self, progress_callback: Any = None, cancel_callback: Any = None) -> dict[str, Any] | None:
        """Build the lattice; None after an error, which :meth:`get_error` then returns."""
        import time

        from .lattice_infill_build import build_infill

        # Building a lattice can take minutes and has no iterations, so show the name of the current step.
        def stage(text: str) -> None:
            if not callable(progress_callback):
                return
            try:
                progress_callback({"status_only": True, "stage": text}, None, 0, 0)
            except Exception:
                logger.debug("The progress of the lattice infill could not be shown.")

        self.clear_error()
        started = time.perf_counter()
        stage("Setting up the lattice grid")
        try:
            plan = self.estimate_infill(self.get_input_value("design_domain", None))
            output = build_infill(self, plan, stage)
        except (TypeError, ValueError, OverflowError) as exc:
            self.set_error(str(exc))
            return None
        output["timing"] = {"recovery_s": time.perf_counter() - started}
        return output
