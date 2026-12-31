# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings and run entry of voxel topology optimization."""

from __future__ import annotations

from ..configuration.design_goals import DESIGN_GOALS
from ..configuration.voxel_meshing import (
    DEFAULT_VOXEL_MESH_QUALITY,
    VOXEL_MESH_ELEMENT_BUDGETS,
)
from ..configuration.fea_meshing import DEFAULT_FEA_QUALITY, FEA_MESH_DEFAULTS, FEA_QUALITY_OPTIONS
from ..optimization.problem import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_OBJECTIVE_TOLERANCE,
    DRAW_DIRECTIONS,
)
from .execution import _TopologyExecutionMixin
from .study_settings import DensityStudySettings


class TopologyOptimizationSettings(_TopologyExecutionMixin, DensityStudySettings):
    """3D SIMP topology optimization using pyMOTO on a structured voxel grid.

    The runner supplies the design domain, the material and the supports
    and loads mapped from selected regions. The structured analysis grid is
    generated internally; no finite-element mesh is needed.

    Optimization type Topology produces a solid envelope. Lattice produces a
    graded cell density, from which the inspector builds the cells.
    """

    KIND = "topopt"
    TITLE = "Topology Optimization"

    def declare(self) -> None:
        super().declare()
        # Non-design material is authored on design-domain faces.
        # Mesh: an explicit element size wins; otherwise a minimum member size
        # sets the element size to a third of it; otherwise the resolution
        # preset picks the finest cubic grid inside its element budget.
        self.create_property(
            "voxel_mesh_quality",
            DEFAULT_VOXEL_MESH_QUALITY,
            widget_type="combo",
            items=list(VOXEL_MESH_ELEMENT_BUDGETS),
        )
        self.create_property("voxel_size", 0.0, widget_type="float")
        self.create_property("topology_minimum_solid_size_mm", 0.0, widget_type="float")
        self.create_property("symmetry_axes", "None", widget_type="combo",
                             items=["None", "X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"])
        self.create_property("extrusion_axis", "None", widget_type="combo", items=["None", "X", "Y", "Z"])
        self.create_property("draw_direction", "None", widget_type="combo",
                             items=list(DRAW_DIRECTIONS))
        self.create_property(
            "design_goal",
            "Lightweight Stiffness",
            widget_type="combo",
            items=list(DESIGN_GOALS),
        )
        # Mesh settings for the FEA of the final CAD body, not for the optimization.
        for name, default in FEA_MESH_DEFAULTS.items():
            if name == "fea_element_order":
                self.create_property(
                    name, default, widget_type="combo", items=["C3D10", "C3D4"]
                )
            else:
                self.create_property(
                    name,
                    default,
                    widget_type="int" if isinstance(default, int) else "float",
                )
        self.create_property(
            "fea_quality",
            DEFAULT_FEA_QUALITY,
            widget_type="combo",
            items=list(FEA_QUALITY_OPTIONS),
        )
        self.create_property(
            "validation_displacement_limit_mm",
            0.0,
            widget_type="float",
        )
        self.create_property(
            "validation_yield_safety_factor",
            1.0,
            widget_type="float",
        )
        # Material budget and SIMP settings.
        self.create_property("volfrac", 0.5, widget_type="float")
        self.create_property("penal", 3.0, widget_type="float")

        # Optimization type, as in Ansys Mechanical: Topology solves solid/void
        # SIMP; Lattice solves graded cells of one family with their
        # homogenized stiffness. Below the minimum density is void, above the
        # maximum is solid (OptiStruct's lattice bounds; LB defaults to 0.1).
        from .lattice_optimization import LATTICE_GEOMETRY_DEFAULTS, LATTICE_OPTIMIZATION_FAMILIES
        from .lattice_sampling import LATTICE_RESOLUTIONS

        self.create_property(
            "optimization_type", "Topology", widget_type="combo", items=["Topology", "Lattice"],
        )
        self.create_property(
            "lattice_type", LATTICE_OPTIMIZATION_FAMILIES[0],
            widget_type="combo", items=list(LATTICE_OPTIMIZATION_FAMILIES),
        )
        self.create_property("lattice_min_density", 0.1, widget_type="float")
        self.create_property("lattice_max_density", 0.7, widget_type="float")
        # Building cells from a lattice result never changes its solve.
        for name, default in LATTICE_GEOMETRY_DEFAULTS.items():
            if name == "lattice_quality":
                self.create_property(name, default, widget_type="combo",
                                     items=list(LATTICE_RESOLUTIONS))
            else:
                self.create_property(name, default, widget_type="float")

        # Solver settings.
        self.create_property(
            "optimizer",
            "Auto",
            widget_type="combo",
            items=["Auto", "OC", "MMA", "GCMMA"],
        )
        self.create_property(
            "load_aggregation",
            "Weighted Sum",
            widget_type="combo",
            items=["Weighted Sum", "Worst Case"],
        )
        self.create_property("max_iter", DEFAULT_MAX_ITERATIONS, widget_type="int")
        # The run ends when the goal changes less than this share over the last 15 iterations.
        self.create_property("tol", DEFAULT_OBJECTIVE_TOLERANCE, widget_type="float")

        # Stress limits are resolved from the connected material.
        self.create_property("stress_constraint", False, widget_type="bool")

    # Property helpers.

    def is_execution_property(self, name: str) -> bool:
        """FEA and lattice geometry settings reuse the solve."""
        from ..configuration.fea_meshing import is_topopt_fea_setting
        from .lattice_optimization import LATTICE_GEOMETRY_DEFAULTS

        return (
            super().is_execution_property(name)
            and name not in LATTICE_GEOMETRY_DEFAULTS
            and not is_topopt_fea_setting(self, name)
        )
