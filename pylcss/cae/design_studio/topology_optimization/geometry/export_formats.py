# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""File formats that a topology or lattice result can be saved in."""

from __future__ import annotations

from typing import Any

from .delivered_infill import infill_model_unavailable_reason
from .faceted_step import can_write_faceted_step
from .lattice_display import lattice_cell_result


def topopt_export_formats(result: Any) -> tuple[str, ...]:
    """Return the formats of a result, the usual one first.

    ``STEP`` is a CAD body with smooth faces, which a lattice does not have. ``FSTEP`` is a STEP
    solid of flat triangles and ``INP`` a CalculiX mesh of beams or shells.
    """
    if not isinstance(result, dict) or not lattice_cell_result(result):
        return "STEP", "STL", "3MF"
    formats = ["STL", "3MF"]
    if can_write_faceted_step(result):
        formats.append("FSTEP")
    if not infill_model_unavailable_reason(result):
        formats.append("INP")
    return tuple(formats)


__all__ = ["topopt_export_formats"]
