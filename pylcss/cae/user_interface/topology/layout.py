# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Which settings a topology optimization shows, on its page and in the report."""

from __future__ import annotations

from pylcss.cae.design_studio.topology_optimization.optimization.problem import CONVERGENCE_WINDOW
from pylcss.cae.user_interface.study.forms import Field, Section
from pylcss.translation import tr

MINIMUM_MASS = "Minimum Mass Under Stress"
MIRROR_PLANES = {
    "X": tr("YZ plane"), "Y": tr("XZ plane"), "Z": tr("XY plane"),
    "XY": tr("YZ and XZ planes"), "XZ": tr("YZ and XY planes"), "YZ": tr("XZ and XY planes"),
    "XYZ": tr("All three planes"),
}


def is_solid(settings) -> bool:
    """A solid design, and not the densities of lattice cells."""
    return settings.get_property("optimization_type") != "Lattice"


def minimizes_mass(settings) -> bool:
    return is_solid(settings) and settings.get_property("design_goal") == MINIMUM_MASS


def limits_stress(settings) -> bool:
    return minimizes_mass(settings) or is_solid(settings) and bool(settings.get_property("stress_constraint"))


def topology_layout(study) -> list[Section]:
    """The sections of the page, in the order of the work."""
    return [
        Section(tr("Goal"), [
            Field("optimization_type", tr("Optimization type"),
                  tooltip=tr("Topology gives a solid part. Lattice gives the density of the cells in every place.")),
            Field("design_goal", tr("Objective"), visible=is_solid,
                  labels={"Lightweight Stiffness": tr("Maximize stiffness"), MINIMUM_MASS: tr("Minimize mass")}),
            Field("load_aggregation", tr("Load cases"), visible=lambda _settings: len(study.load_cases) > 1,
                  labels={"Weighted Sum": tr("Weighted sum"), "Worst Case": tr("Worst case")},
                  tooltip=tr("Weighted sum adds the compliances of the load cases with their weights. Worst case "
                             "improves the load case with the largest compliance.")),
            Field("volfrac", tr("Maximum volume fraction (%)"), minimum=0.01, maximum=0.99, scale=100.0,
                  tooltip=tr("Share of the design space that the part may fill, with the non-design regions.")),
            Field("stress_constraint", tr("Limit the von Mises stress"),
                  visible=lambda settings: is_solid(settings) and not minimizes_mass(settings)),
            Field("validation_yield_safety_factor", tr("Required yield safety factor"), visible=limits_stress,
                  minimum=1.0, tooltip=tr("The stress stays below the yield strength divided by this number.")),
        ]),
        Section(tr("Manufacturing"), [
            Field("topology_minimum_solid_size_mm", tr("Minimum member size (mm)"), minimum=0.0,
                  special_zero=tr("Automatic"), tooltip=tr("Ribs and walls get about this thick or thicker. Automatic is three elements.")),
            Field("symmetry_axes", tr("Mirror symmetry"), labels=MIRROR_PLANES,
                  tooltip=tr("The planes go through the middle of the design space.")),
            Field("extrusion_axis", tr("Extrusion axis"),
                  tooltip=tr("The design has the same cross-section along this axis.")),
            Field("draw_direction", tr("Draw direction"), visible=is_solid,
                  tooltip=tr("The die is pulled off in this direction, so the design gets no undercuts. ± has one "
                             "die on each side.")),
        ]),
        Section(tr("Mesh"), [
            Field("voxel_size", tr("Element size (mm)"), minimum=0.0, special_zero=tr("Automatic")),
            Field("voxel_mesh_quality", tr("Resolution"),
                  visible=lambda settings: not float(settings.get_property("voxel_size") or 0.0)),
        ]),
        Section(tr("More settings"), [
            Field("optimizer", tr("Optimizer"), labels={"Auto": tr("Automatic")},
                  tooltip=tr("Automatic takes GCMMA with a stress limit and MMA without one.")),
            Field("penal", tr("SIMP penalty"), minimum=1.0, maximum=10.0,
                  tooltip=tr("A higher value leaves fewer intermediate densities. 3 is usual.")),
            Field("max_iter", tr("Maximum iterations"), minimum=1, maximum=10000),
            Field("tol", tr("Convergence tolerance (%)"), minimum=1e-7, maximum=1.0, scale=100.0,
                  tooltip=tr("The run ends when the objective has changed by less than this over the last "
                             "{count} iterations.", count=CONVERGENCE_WINDOW)),
        ], collapsed=True),
    ]
