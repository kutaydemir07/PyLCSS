# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Size and volume of shells and beams, whose mesh has no thickness of its own."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.beam_sections import BeamSection
from pylcss.cae.solver_backends.calculix_beams import beam_cells, beam_nodal_volume
from pylcss.cae.solver_backends.calculix_shells import shell_element_blocks, shell_integrals


def section_size(mesh: Any, beam_section: dict[str, Any] | None) -> float:
    """Cross-section area (mm²) of a beam part or thickness (mm) of a shell part."""
    if beam_section is not None:
        return BeamSection.from_payload(beam_section).area
    plies = getattr(mesh, "shell_composite_plies", None)
    return sum(float(ply["thickness"]) for ply in plies) if plies else float(mesh.shell_thickness)


def section_nodal_volume(mesh: Any, beam_section: dict[str, Any] | None) -> np.ndarray:
    """Material volume (mm³) that belongs to each node of a shell or beam part."""
    points = np.asarray(mesh.p, dtype=float).T
    size = section_size(mesh, beam_section)
    if beam_section is not None:
        _etype, cells = beam_cells(mesh, points, beam_section)
        return beam_nodal_volume(points, cells, size)
    return surface_volume(points, [cells for _etype, cells in shell_element_blocks(mesh)], size)


def surface_volume(points: np.ndarray, blocks: list[np.ndarray], thickness: float) -> np.ndarray:
    total = np.zeros(len(points))
    for cells in blocks:
        np.add.at(total, cells, shell_integrals(points[cells])[0] * thickness)
    return total
