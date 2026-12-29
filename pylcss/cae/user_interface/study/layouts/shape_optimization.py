# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The objective, limits and search of a shape or size optimization."""

from __future__ import annotations

from collections.abc import Collection

from pylcss.cae.studies.model import Study
from pylcss.cae.studies.shape_optimization import MORPH_VARIABLE_KINDS
from pylcss.translation import tr

from ..forms import Field, Section
from .solver_run import LARGE_DEFLECTION_TIP, solver_run_fields


def shape_opt_solver_layout(study: Study, opened: Collection[str] = ()) -> list:
    """Objective and limits first, then the search, mesh morphing and the analysis of each trial.

    A limit appears once it has a value or its name is in *opened*.
    """
    def limits_stress(block) -> bool:
        return block.positive_limit("stress_limit_mpa") > 0.0

    def moves_the_mesh(block) -> bool:
        return any(variable["kind"] in MORPH_VARIABLE_KINDS for variable in block.enabled_variables())

    def limit(name: str, label: str, tooltip: str | None = None) -> Field:
        return Field(name, label, minimum=0.0, special_zero=tr("Off"), tooltip=tooltip,
                     visible=lambda block: name in opened or block.positive_limit(name) > 0.0)

    return [
        Section(tr("Objective and limits"), [
            Field("objective", tr("Objective")),
            limit("stress_limit_mpa", tr("Maximum von Mises stress (MPa)")),
            Field("stress_metric", tr("Stress is taken from"),
                  lambda block: limits_stress(block) or block.get_property("objective") == "Minimize Peak Stress",
                  labels={"Peak Nodal": tr("All nodes"), "Away From Supports": tr("Nodes away from supports"),
                          "P99.5 (Robust)": tr("99.5% of the volume"), "P99 (Robust)": tr("99% of the volume")},
                  tooltip=tr("At the edge of a rigid support the stress grows with every mesh refinement, so leave "
                             "out the two elements next to it. Leaving out 0.5% or 1% of the volume ignores peaks at "
                             "single nodes, for example at the edge of a bonded contact.")),
            Field("stress_design_margin_pct", tr("Safety margin (%)"), minimum=0.0, maximum=50.0,
                  special_zero=tr("None"), visible=limits_stress,
                  tooltip=tr("The optimization stays this far below the limit, because the stress on a new mesh of the "
                             "exported design is often a few percent higher.")),
            limit("safety_factor_min", tr("Minimum yield safety factor")),
            limit("displacement_limit_mm", tr("Maximum displacement (mm)")),
            limit("mass_limit_kg", tr("Maximum mass (kg)")),
            limit("frequency_min_hz", tr("Minimum natural frequency (Hz)"),
                  tr("Adds a modal analysis to every trial.")),
            limit("buckling_factor_min", tr("Minimum buckling load factor"),
                  tr("Adds a linear buckling analysis to every trial.")),
        ]),
        Section(tr("Search"), [
            Field("budget", tr("Number of trials"), minimum=2, maximum=500,
                  tooltip=tr("Every trial is an FEA. About 10 per design variable give a good design.")),
            Field("stall_limit", tr("Early stop"), minimum=0, maximum=500, special_zero=tr("Off"),
                  suffix=tr(" trials"),
                  tooltip=tr("Ends the search after so many trials in a row without a better design.")),
        ]),
        Section(tr("Mesh morphing"), [
            Field("freeze_supports", tr("Keep support faces in place")),
            Field("freeze_loads", tr("Keep load faces in place")),
            Field("symmetry_plane", tr("Symmetry plane"),
                  tooltip=tr("Normal of the plane through the middle of the part.")),
            Field("mesh_quality_min_jacobian", tr("Minimum element quality"), minimum=0.001, maximum=0.5,
                  tooltip=tr("Lowest mean ratio of an element after the morphing. A regular tetrahedron has 1.")),
        ], visible=moves_the_mesh, collapsed=True),
        Section(tr("Solver"), [
            Field("large_deflection", tr("Large deflection"), tooltip=LARGE_DEFLECTION_TIP),
            *solver_run_fields(),
        ], collapsed=True),
    ]
