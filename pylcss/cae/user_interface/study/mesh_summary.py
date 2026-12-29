# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What the program says about a mesh: on the mesh page, in the result tables and in the report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pylcss.cae.studies.shell_mesh import element_count
from pylcss.translation import percentage, tr, tr_message, tr_name

# Usual limit for crash meshes
_MOST_TRIANGLES = 0.05


def mesh_text(name: str, mesh: Any) -> str:
    """Size and quality of the mesh of one part, a line for each."""
    quality = getattr(mesh, "quality_report", None) or {}
    lines = [tr("{name}: {nodes:,} nodes, {elements:,} elements",
                name=tr_name(name), nodes=mesh.p.shape[1], elements=element_count(mesh))]
    lines += [tr("{label}: {value}", label=label, value=value) for label, value in quality_rows(quality)]
    if quality.get("shell_triangle_share", 0.0) > _MOST_TRIANGLES and quality.get("shell_quad_count"):
        lines.append(tr("Crash meshes usually have at most 5% triangles."))
    if quality.get("assessment"):
        lines.append(tr_message(quality["assessment"]))
    thickness = getattr(mesh, "midsurface_thickness_mm", 0.0)
    if thickness:
        sheets, share = int(getattr(mesh, "midsurface_sheet_count", 1) or 1), mesh.midsurface_mass_ratio
        lines.append(
            tr("Midsurface of a {thickness:.3g} mm wall in {sheets} sheets, with {share:.1%} of the volume of the solid",
               thickness=thickness, sheets=sheets, share=share) if sheets > 1 else
            tr("Midsurface of a {thickness:.3g} mm wall, with {share:.1%} of the volume of the solid",
               thickness=thickness, share=share))
    elif getattr(mesh, "shell_outer_skin", False):
        lines.append(tr("Shells on every outer face of the solid"))
    return "\n".join(lines)


def quality_rows(quality: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Names and values of a mesh quality report. The quality of an element is between 0 and 1."""
    if "min_mean_ratio" not in quality:
        return []
    rows = [
        (tr("Lowest element quality"), f"{quality['min_mean_ratio']:.2f}"),
        (tr("5% of the elements are below"), f"{quality['p05_mean_ratio']:.2f}"),
        (tr("Average element quality"), f"{quality['mean_mean_ratio']:.2f}"),
        (tr("Largest edge ratio"), f"{quality['max_edge_ratio']:.3g}"),
    ]
    if "min_jacobian_ratio_bound" in quality:
        rows.append((tr("Lowest Jacobian ratio"), f"{quality['min_jacobian_ratio_bound']:.2f}"))
    if quality.get("shell_quad_count"):
        triangles = percentage(f"{quality['shell_triangle_share']:.1%}")
        rows += [
            (tr("Quads"), f"{quality['shell_quad_count']:,}"),
            (tr("Triangles"), f"{quality['shell_triangle_count']:,} ({triangles})"),
            (tr("Lowest Jacobian ratio of the quads"), f"{quality['min_quad_jacobian_ratio']:.2f}"),
            (tr("Largest warpage"), f"{quality['max_quad_warpage_deg']:.1f}°"),
            (tr("Corner angles of the quads"),
             tr("{low:.0f}° to {high:.0f}°", low=quality["min_quad_angle_deg"], high=quality["max_quad_angle_deg"])),
        ]
    return rows
