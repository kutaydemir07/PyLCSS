# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Read a lattice infill back from its result, to model it with beams or shells."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np

from ..manufacturing.structures import ManufacturingStructureOptions
from .analytic_shapes import _voxel_origin_cell
from .cell_size_field import smallest_cell
from .density_grading import graded_density
from .lattice_grid import LatticeGrid, coarse_axes
from .triangle_distance import TriangleDistance

#: Most samples along an edge of the part
_MOST_NODES = 160


def _cell_definition(result: dict) -> ManufacturingStructureOptions | None:
    recovered = result.get("recovered_shape") or {}
    stored = recovered.get("resolved_structure_options") or result.get("structure_options")
    if not isinstance(stored, dict):
        return stored
    names = {item.name for item in fields(ManufacturingStructureOptions)}
    return ManufacturingStructureOptions(**{name: value for name, value in stored.items() if name in names})


def infill_model_kind(result: Any) -> str:
    """``beam`` or ``shell``, or an empty text if the infill has no such model."""
    if not isinstance(result, dict) or result.get("study_kind") != "lattice_infill":
        return ""
    design = _cell_definition(result)
    family = design.family if design else None
    if family is None:
        return ""
    if family.has_struts:
        return "beam"
    return "shell" if family.is_tpms and family.wall_mode == "sheet" else ""


def infill_model_unavailable_reason(result: Any) -> str:
    """Why an infill has no beam or shell model, or an empty text."""
    if not isinstance(result, dict) or result.get("study_kind") != "lattice_infill":
        return "Only a lattice infill has a beam or shell model."
    recovered = result.get("recovered_shape") or {}
    design = _cell_definition(result)
    if not infill_model_kind(result):
        return "Only strut cells and sheet TPMS cells have a beam or shell model."
    if design.skin_thickness_voxels > 0.0:
        return "A beam or shell model cannot contain the skin."
    if float((recovered.get("lattice_sizing") or {}).get("fixed_material_fraction") or 0.0) > 0.0:
        return "A beam or shell model cannot contain non-design regions."
    needs_network = design.family.kind in {"voronoi", "mesh"}
    if (recovered.get("source_lattice_geometry") is None or result.get("density") is None
            or needs_network and recovered.get("lattice_network") is None):
        return "Run the infill again. This older result does not contain the data for the model."
    return ""


class DeliveredInfill:
    """The cells, the part and the wall offset of an infill result, with lengths in mm."""

    def __init__(self, result: dict):
        reason = infill_model_unavailable_reason(result)
        if reason:
            raise ValueError(reason)
        recovered = result["recovered_shape"]
        shape = np.shape(result["density"])
        lower, voxel = _voxel_origin_cell(shape, (result["bounds"]["min"], result["bounds"]["max"]))
        box = (recovered.get("surface_recovery_report") or {}).get("part_box") or (lower, lower + voxel * shape)
        self.lower, self.upper = (np.asarray(corner, dtype=float) for corner in box)
        self.design = _cell_definition(result).in_mm(float(np.mean(voxel)))
        part = recovered["source_lattice_geometry"]
        self.part = TriangleDistance(np.asarray(part["vertices"], dtype=float), np.asarray(part["faces"], dtype=np.int64))
        #: Offset of the walls, in mm, that fitted the relative density
        self.offset = float((recovered.get("lattice_sizing") or {}).get("cell_level_offset_model_units") or 0.0)
        self.network = recovered.get("lattice_network")
        self.volume = float(recovered.get("volume") or 0.0)

    @property
    def smallest_edge(self) -> float:
        """Shortest edge of the smallest cell."""
        return smallest_cell(self.design, self.lower, self.upper) * min(self.design.proportions)

    def grid(self, samples_per_cell: float) -> LatticeGrid:
        step = self.smallest_edge / samples_per_cell
        axes = coarse_axes(self.lower - step, self.upper + step, step, _MOST_NODES)
        return LatticeGrid(axes, self.lower, self.upper)

    def density(self, grid: LatticeGrid, depth: np.ndarray):
        """Relative density of the cells, one value or a field on the grid."""
        if self.design.grading_mode == "Uniform":
            return self.design.target_relative_density
        return graded_density(self.design, grid, depth)

    def built(self, half_thickness, thinnest):
        """Half thickness of the walls or struts as they were built."""
        moved = half_thickness + self.offset
        return np.maximum(moved, thinnest) if self.offset < 0.0 else moved


__all__ = ["DeliveredInfill", "infill_model_kind", "infill_model_unavailable_reason"]
