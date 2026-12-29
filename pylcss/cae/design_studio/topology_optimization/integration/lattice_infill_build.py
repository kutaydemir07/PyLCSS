# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Build the cells of a lattice infill and put its result together."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..geometry.geometry_lattice import recover_geometry_lattice
from ..geometry.export_formats import topopt_export_formats
from ..geometry.non_design import design_domain_shape, non_design_layers
from .geometry_mapping import bounds_payload, design_domain_volume
from .lattice_infill_report import check_infill, infill_report
from .lattice_settings import infill_structure_options
from .material_bodies import material_body_sizes
from .voxelization import design_domain_grid, non_design_mask

# The voxels of an infill only place its regions in the views; the surface has its own, finer grid.
VOXELS_LONGEST = 64
VOXELS_SHORTEST = 4


def _voxel_grid(bounds):
    """Edge, counts and bounds of the voxels around the part."""
    lower, upper = (np.asarray(corner, dtype=float) for corner in bounds)
    span = upper - lower
    edge = float(min(span.max() / VOXELS_LONGEST, span.min() / VOXELS_SHORTEST))
    shape = tuple(int(np.ceil(value / edge - 1e-9)) for value in span)
    return edge, shape, (lower, lower + np.asarray(shape) * edge)


def build_infill(settings: Any, plan: Any, stage: Callable[[str], None]) -> dict[str, Any]:
    """Return the result of an infill for the cells of its :class:`InfillPlan`."""
    part = settings.get_input_value("design_domain", None)
    layers = list(non_design_layers(settings, part).shapes)
    edge, shape, bounds = _voxel_grid(plan.bounds)
    inside = design_domain_grid(part, bounds, shape)
    if inside is None or not np.any(inside):
        raise ValueError("The body is not closed. Close the gaps of the imported surface or use a CAD solid.")
    non_design = non_design_mask(layers, bounds, inside)
    options = infill_structure_options(settings, plan.cells, edge)
    try:
        body = design_domain_shape(part)
    except (TypeError, ValueError):
        body = None  # an imported surface

    recovered = recover_geometry_lattice(
        inside.astype(float), bounds, options,
        source_geometry=part if body is None else body, source_cad_shape=body,
        solid_shapes=layers, quality=settings.get_property("infill_build_quality"), stage=stage)

    stage("Checking the lattice geometry")
    volume = float(recovered["volume"])
    output = {
        "type": "topopt_voxel",
        "study_kind": "lattice_infill",
        "source_cad_shape": body,
        "source_lattice_geometry": recovered["source_lattice_geometry"],
        "passive_regions": {"explicit_solid_shapes": layers},
        "design_domain": inside,
        "passive_solid_mask": non_design,
        "bounds": bounds_payload(bounds),
        "grid_shape": shape,
        "voxel_size": edge,
        "density": inside.astype(float),
        "density_cutoff": 0.5,
        "recovered_shape": recovered,
        "recovery_density": inside.astype(float),
        "recovery_cutoff": recovered["effective_recovery_cutoff"],
        "manufactured_density": recovered["manufactured_density"],
        "structure_options": options,
        "visualization_mode": "Lattice",
        "source_volume": design_domain_volume(part) or float(np.count_nonzero(inside)) * edge**3,
        "volume": volume,
        "recovered_design_volume": volume,
        "final_vol_frac": recovered["lattice_sizing"]["mesh_relative_density"],
        "lattice_infill": infill_report(settings, plan, options, recovered),
        "converged": True,
        "message": "Lattice infill generated.",
    }
    output["export_formats"] = list(topopt_export_formats(output))
    checks = check_infill(output["lattice_infill"], len(material_body_sizes(inside, 0.5)))
    output["quality_gate"] = {"failed_checks": checks.failed}
    output["warnings"] = checks.messages
    return output
