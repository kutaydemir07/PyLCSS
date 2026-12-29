# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings of a lattice infill, in the order in which the page and the report show them."""

from __future__ import annotations

from dataclasses import replace

from pylcss.cae.design_studio.topology_optimization.geometry.non_design import read_non_design_regions
from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import LAID_OUT_CELLS, MANUAL
from pylcss.cae.design_studio.topology_optimization.integration.lattice_sampling import LATTICE_QUALITY_LABELS
from pylcss.cae.design_studio.topology_optimization.manufacturing.lattice_families import family_for
from pylcss.cae.user_interface.study.forms import Field, Section
from pylcss.translation import tr

_POINT_FILES = tr("Point tables (*.csv *.txt *.xyz *.dat *.npy);;All files (*)")
_MESH_FILES = tr("Volume meshes (*.msh *.inp *.vtu *.vtk *.med *.mesh *.xdmf);;All files (*)")


def _is(name: str, *values: str):
    return lambda settings: str(settings.get_property(name)) in values


def _kind(*kinds: str):
    def rule(settings) -> bool:
        family = family_for(settings.get_property("structure_mode"))
        return family is not None and family.kind in kinds
    return rule


def _all(*rules):
    return lambda settings: all(rule(settings) for rule in rules)


def is_graded(settings) -> bool:
    """Whether the density changes over the part."""
    return settings.get_property("infill_grading_mode") != "Uniform"


def has_mesh_file(settings) -> bool:
    """Whether the cells come from a mesh file, which sets their size."""
    return _kind("mesh")(settings) and bool(str(settings.get_property("infill_mesh_lattice_file") or "").strip())


def _has_size(settings) -> bool:
    return not has_mesh_file(settings)


def _has_edges(settings) -> bool:
    return settings.get_property("infill_cell_size_mode") == MANUAL and settings.has_own_cell_edges()


def _has_one_edge(settings) -> bool:
    return (settings.get_property("infill_cell_size_mode") == MANUAL and _has_size(settings)
            and not settings.has_own_cell_edges())


def _has_solid_beside_cells(settings) -> bool:
    """Whether the cells meet a skin or a non-design region, where a fillet can sit."""
    if settings.get_property("infill_skin_mode") != "None":
        return True
    try:
        return bool(settings.get_property("non_design_enabled")
                    and read_non_design_regions(settings.get_property("non_design_regions") or "[]"))
    except ValueError:
        return False


def _is_sheet(settings) -> bool:
    family = family_for(settings.get_property("structure_mode"))
    return family is not None and family.is_tpms and family.wall_mode == "sheet"


_LINEAR = ("Linear X", "Linear Y", "Linear Z", "Radial")
_laid_out = _kind(*LAID_OUT_CELLS)
_blended = _all(_kind("tpms"), lambda settings: bool(settings.get_property("infill_hybrid_second_family")))

_CONE_ANGLE = tr("90° in all three directions gives a foam, one small angle plates and two small angles columns.")
_FORMULA = tr("x, y, z in mm; xn, yn, zn from 0 to 1 across the part; r, the distance from the center in mm")
_TOOLTIPS = {
    "infill_mesh_lattice_file": tr("The edges of a volume mesh become struts. Its elements set the size of the cells."),
    "lattice_target_relative_density": tr("Volume of the cells over the volume that they fill. A skin comes on top."),
    "infill_cell_size_mode": tr("Large to Very small follow the size and the wall thickness of the part."),
    "infill_spinodoid_theta_x": _CONE_ANGLE,
    "infill_spinodoid_theta_y": _CONE_ANGLE,
    "infill_spinodoid_theta_z": _CONE_ANGLE,
    "infill_normalize_tpms_thickness": tr("Otherwise the walls are thinner at saddles and necks."),
    "infill_skin_mode": tr("Solid layer inside the outer surface. Automatic takes its thickness from the cell size."),
    "infill_smooth_blend_radius_mm": tr("Rounds the joints between the cells and the skin or a non-design region."),
    "infill_coordinate_system": tr("Cylindrical and spherical cells wrap around the center of the part."),
    "infill_grading_formula": _FORMULA + "; " + tr("d, the depth below the surface in mm"),
    "infill_grading_attractors": tr("In mm, with a semicolon between points. The density is highest at a point and "
                                    "falls off over its radius."),
    "infill_grading_field_path": tr("Rows of x, y, z in mm and a value, such as a stress. The values are scaled to the "
                                    "range of the density."),
    "infill_cell_size_grading_mode": tr("The cells follow a size that changes in all directions as closely as they can. "
                                        "The results show the remaining error."),
    "infill_cell_size_end_mm": tr("Cell size at the far side of the part."),
    "infill_cell_size_formula": _FORMULA,
    "infill_cell_size_field_path": tr("Rows of x, y, z and the cell size, in mm."),
    "infill_hybrid_second_family": tr("The first unit cell changes into this one over the part."),
    "infill_hybrid_transition_width": tr("Share of the part in which one unit cell changes into the other."),
    "infill_build_quality": tr("A finer resolution takes more time and memory."),
    "repair_lattice_connections": tr("Adds struts that do not belong to the cells."),
    "infill_effective_stiffness": tr("Young's and shear moduli of the cells as a share of the solid material."),
    "infill_build_direction": tr("For the overhang area in the results."),
    "infill_overhang_limit_deg": tr("Faces that point down at a smaller angle to the build plate count as overhang."),
}


def infill_layout() -> list[Section]:
    """Sections of the settings page."""
    return [replace(section, fields=[replace(field, tooltip=_TOOLTIPS.get(field.name)) for field in section.fields])
            for section in _sections()]


def _sections() -> list[Section]:
    return [
        Section(tr("Cells"), [
            Field("structure_mode", tr("Unit cell")),
            Field("infill_mesh_lattice_file", tr("Mesh file"), _kind("mesh"), file_filter=_MESH_FILES),
            Field("infill_mesh_lattice_cell", tr("Struts"), has_mesh_file),
            Field("lattice_target_relative_density", tr("Relative density (%)"), lambda s: not is_graded(s),
                  minimum=0.0001, maximum=1.0, scale=100.0),
            Field("infill_cell_size_mode", tr("Cell size"), _has_size),
            Field("infill_cell_size_mm", tr("Cell size (mm)"), _has_one_edge, minimum=0.0),
            Field("infill_cell_size_mm", tr("Cell size X (mm)"), _has_edges, minimum=0.0),
            Field("infill_cell_size_y_mm", tr("Cell size Y (mm)"), _has_edges, minimum=0.0, special_zero=tr("As X")),
            Field("infill_cell_size_z_mm", tr("Cell size Z (mm)"), _has_edges, minimum=0.0, special_zero=tr("As X")),
            Field("infill_spinodoid_theta_x", tr("Cone angle X (°)"), _kind("spinodoid"), minimum=0.0, maximum=90.0),
            Field("infill_spinodoid_theta_y", tr("Cone angle Y (°)"), _kind("spinodoid"), minimum=0.0, maximum=90.0),
            Field("infill_spinodoid_theta_z", tr("Cone angle Z (°)"), _kind("spinodoid"), minimum=0.0, maximum=90.0),
            Field("infill_normalize_tpms_thickness", tr("Uniform wall thickness"), _is_sheet),
            Field("infill_skin_mode", tr("Skin")),
            Field("infill_skin_thickness_mm", tr("Skin thickness (mm)"), _is("infill_skin_mode", MANUAL), minimum=0.0),
            Field("infill_smooth_blend_radius_mm", tr("Fillet radius (mm)"), _has_solid_beside_cells, minimum=0.0,
                  special_zero=tr("Off")),
        ]),
        Section(tr("Orientation"), [
            Field("infill_coordinate_system", tr("Coordinate system")),
            Field("infill_cylindrical_axis", tr("Cylinder axis"), _is("infill_coordinate_system", "Cylindrical")),
            Field("infill_cylindrical_circumferential_cells", tr("Cells around the axis"),
                  _is("infill_coordinate_system", "Cylindrical", "Spherical"), minimum=3, maximum=1000),
            Field("infill_extrusion_axis", tr("Extrusion axis"), _kind("prismatic")),
            Field("infill_rotation_x_deg", tr("Rotation X (°)"), minimum=-360.0, maximum=360.0),
            Field("infill_rotation_y_deg", tr("Rotation Y (°)"), minimum=-360.0, maximum=360.0),
            Field("infill_rotation_z_deg", tr("Rotation Z (°)"), minimum=-360.0, maximum=360.0),
        ], visible=_laid_out, collapsed=True),
        Section(tr("Grading"), [
            Field("infill_grading_mode", tr("Density grading")),
            Field("infill_grading_min_density", tr("Lowest density (%)"), is_graded, minimum=0.02, maximum=0.98,
                  scale=100.0),
            Field("infill_grading_max_density", tr("Highest density (%)"), is_graded, minimum=0.02, maximum=0.98,
                  scale=100.0),
            Field("infill_grading_formula", tr("Density formula"), _is("infill_grading_mode", "Formula")),
            Field("infill_grading_attractors", tr("Points (x, y, z, radius)"), _is("infill_grading_mode", "Attractor"),
                  numbers="rows"),
            Field("infill_grading_field_path", tr("Density file"), _is("infill_grading_mode", "Field File"),
                  file_filter=_POINT_FILES),
            Field("infill_grading_field_invert", tr("High values give a low density"),
                  _is("infill_grading_mode", "Field File")),
            Field("infill_cell_size_grading_mode", tr("Cell size grading"), _laid_out),
            Field("infill_cell_size_end_mm", tr("Cell size at the end (mm)"),
                  _all(_laid_out, _is("infill_cell_size_grading_mode", *_LINEAR)), minimum=0.0,
                  special_zero=tr("Not graded")),
            Field("infill_cell_size_formula", tr("Cell size formula (mm)"),
                  _all(_laid_out, _is("infill_cell_size_grading_mode", "Formula"))),
            Field("infill_cell_size_field_path", tr("Cell size file"),
                  _all(_laid_out, _is("infill_cell_size_grading_mode", "Field File")), file_filter=_POINT_FILES),
            Field("infill_hybrid_second_family", tr("Second unit cell"), _kind("tpms")),
            Field("infill_hybrid_blend_axis", tr("Transition along"), _blended),
            Field("infill_hybrid_transition_width", tr("Transition width (%)"), _blended, minimum=0.02, maximum=1.0,
                  scale=100.0),
        ], collapsed=True),
        Section(tr("More settings"), [
            Field("infill_build_quality", tr("Resolution"), labels=LATTICE_QUALITY_LABELS),
            Field("repair_lattice_connections", tr("Connect loose pieces")),
            Field("infill_effective_stiffness", tr("Calculate the effective stiffness")),
            Field("infill_build_direction", tr("Build direction")),
            Field("infill_overhang_limit_deg", tr("Overhang angle (°)"), minimum=1.0, maximum=89.0),
        ], collapsed=True),
    ]


__all__ = ["has_mesh_file", "infill_layout", "is_graded"]
