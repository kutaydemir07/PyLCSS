# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings that each step of a study shows, with their labels and units."""

from .connections import connections_layout
from .crash import crash_filter_layout, crash_solver_layout, impact_layout
from .fea_solver import fea_solver_layout
from .geometry import geometry_layout
from .loads import load_layout
from .material import material_layout
from .mesh import mesh_layout, section_of, shell_section_layout
from .shape_optimization import shape_opt_solver_layout
from .supports import support_layout

__all__ = [
    "connections_layout",
    "crash_filter_layout",
    "crash_solver_layout",
    "fea_solver_layout",
    "geometry_layout",
    "impact_layout",
    "load_layout",
    "material_layout",
    "mesh_layout",
    "section_of",
    "shape_opt_solver_layout",
    "shell_section_layout",
    "support_layout",
]
