# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Shape and size optimization.

* Morphing variables move the nodes of one tetrahedral mesh (scale, face offset, taper, shape
  mode), so imported CAD and mesh files need no CAD model.
* CAD dimensions rebuild and remesh the part for every trial.

Every trial is a CalculiX analysis of all load cases.
"""

from .dimensions import adopt_dimensions
from .export import export_morphed_meshes_stl, export_optimized_study_step
from .optimize import run_shape_optimization
from .preview import preview_design_variable
from .responses import OBJECTIVE_METRICS, RESPONSE_UNITS, validate_response_limits
from .setup_check import LIMIT_SETTINGS, setup_issues
from .settings import SHAPE_OPT_OBJECTIVES, SHAPE_OPT_STRESS_METRICS, ShapeOptSolverSettings
from .suggest import auto_design_variables, new_variable
from .variables import (
    AXES_OPTIONS,
    DIMENSION_KINDS,
    DIRECTION_OPTIONS,
    FFD_REGION_OPTIONS,
    VARIABLE_KIND_LABELS,
    VARIABLE_KINDS,
    MORPH_VARIABLE_KINDS,
    dimension_label,
    normalize_design_variable,
    part_dimensions,
    picked_faces,
    variable_unit,
)
from .verification import evaluate_export_verification, export_verification_signature, map_verification_selections

__all__ = [
    "AXES_OPTIONS",
    "DIMENSION_KINDS",
    "DIRECTION_OPTIONS",
    "FFD_REGION_OPTIONS",
    "LIMIT_SETTINGS",
    "MORPH_VARIABLE_KINDS",
    "OBJECTIVE_METRICS",
    "RESPONSE_UNITS",
    "SHAPE_OPT_OBJECTIVES",
    "SHAPE_OPT_STRESS_METRICS",
    "ShapeOptSolverSettings",
    "VARIABLE_KINDS",
    "VARIABLE_KIND_LABELS",
    "adopt_dimensions",
    "auto_design_variables",
    "dimension_label",
    "evaluate_export_verification",
    "export_morphed_meshes_stl",
    "export_optimized_study_step",
    "export_verification_signature",
    "map_verification_selections",
    "new_variable",
    "normalize_design_variable",
    "part_dimensions",
    "picked_faces",
    "preview_design_variable",
    "run_shape_optimization",
    "setup_issues",
    "validate_response_limits",
    "variable_unit",
]
