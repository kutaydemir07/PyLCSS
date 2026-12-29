# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Result rows of a lattice: a name, a value and, where the name does not say it, a meaning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pylcss.cae.user_interface.cad.result_presentation import metric_value
from pylcss.translation import tr, tr_message, tr_n
from pylcss.user_interface.common.choices import shown_value

Row = tuple[str, str, str]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


class _Rows(list):
    """Rows of a table; a value that the result does not have gets none."""

    def add(self, label: str, value: Any, unit: str = "", meaning: str = "", *, scale: float = 1.0) -> None:
        if value is not None:
            self.append((label, metric_value(value, unit, scale), meaning))


class _Lattice:
    """The parts of the result of an infill or of a lattice made after an optimization."""

    def __init__(self, data: Mapping[str, Any]):
        self.infill = _mapping(data.get("lattice_infill"))
        self.generated = _mapping(data.get("generated_lattice"))
        self.surface = _mapping(data.get("recovered_shape"))
        self.sizing = _mapping(self.surface.get("lattice_sizing"))
        self.measured = _mapping(self.surface.get("lattice_diagnostics"))
        self.shells = _mapping(self.surface.get("surface_quality"))
        self.channels = _mapping(self.surface.get("dual_channel_report"))
        self.gate = _mapping(data.get("quality_gate"))


def _percent_range(low: Any, high: Any) -> str:
    return tr("{low} to {high}", low=metric_value(low, "%", 100.0), high=metric_value(high, "%", 100.0))


def _cell_size(lattice: _Lattice) -> str | None:
    """Edge of a cell, its edges if they differ, or the range of a graded size."""
    grading = _mapping(lattice.sizing.get("cell_size_grading"))
    if grading:
        sizes = tr("{low} to {high}", low=metric_value(grading["smallest_cell_mm"], "mm"),
                   high=metric_value(grading["largest_cell_mm"], "mm"))
        mode = str(grading.get("mode"))
        return tr("{range} along {axis}", range=sizes, axis=mode[-1]) if mode.startswith("Linear") else sizes
    edges = lattice.infill.get("cell_sizes") or [lattice.generated.get("cell_size_mm")]
    if None in edges:
        return None
    if max(edges) - min(edges) <= 1e-6 * max(edges):
        return metric_value(edges[0], "mm")
    return " × ".join(metric_value(edge) for edge in edges) + " mm"


def _density(lattice: _Lattice) -> str | None:
    built = lattice.sizing.get("cell_relative_density")
    grading = _mapping(lattice.sizing.get("grading"))
    if built is None or not grading:
        return None if built is None else metric_value(built, "%", 100.0)
    return tr("{range}, mean {mean}", range=_percent_range(grading["minimum_density"], grading["maximum_density"]),
              mean=metric_value(built, "%", 100.0))


def geometry_rows(data: Mapping[str, Any]) -> list[Row]:
    """The cells and what they are made of."""
    lattice, rows = _Lattice(data), _Rows()
    if not (lattice.infill or lattice.generated):
        return rows
    failed = lattice.gate.get("failed_checks")
    if lattice.infill:
        rows.add(tr("Geometry checks"), tr("Failed") if failed else tr("Passed"), "",
                 tr("The surface is closed and the lattice is one body."))
    pattern = lattice.infill.get("pattern") or lattice.generated.get("cell_family")
    rows.add(tr("Unit cell"), shown_value(pattern) if pattern else None)
    network = _mapping(lattice.sizing.get("stochastic_cell"))
    if network.get("mesh_lattice_struts"):
        rows.add(tr("Struts"), network["mesh_lattice_struts"])
        rows.add(tr("Mean strut length"), network.get("mesh_lattice_mean_strut_length_mm"), "mm")
    else:
        rows.add(tr("Cell size"), _cell_size(lattice))
    rows.add(tr("Cell size error"), _mapping(lattice.sizing.get("cell_size_grading")).get("cell_size_error_rms"), "%",
             tr("Mean difference between the built and the requested cell size."), scale=100.0)
    rows.add(tr("Relative density"), _density(lattice), "",
             tr("Volume of the cells over the volume that they fill."))
    total, fixed = lattice.sizing.get("mesh_relative_density"), lattice.sizing.get("fixed_material_fraction")
    if fixed and lattice.infill:
        rows.add(tr("Total relative density"), total, "%",
                 tr("Volume of the lattice, with its skin and solid regions, over the volume of the part."), scale=100.0)
    member = _mapping(lattice.sizing.get("built_member"))
    struts = member.get("label") == "Strut diameter"
    rows.add(tr("Strut diameter") if struts else tr("Wall thickness"), member.get("value"), "mm", tr("Median"))
    rows.add(tr("Thinnest strut") if struts else tr("Thinnest wall"), lattice.measured.get("min_wall_thickness_mm"),
             "mm", tr("95% of the surface has more material behind it."))
    rows.add(tr("Skin thickness"), lattice.infill.get("skin_thickness") or _mapping(
        lattice.generated.get("settings")).get("lattice_skin_thickness_mm") or None, "mm")
    rows.add(tr("Volume"), lattice.surface.get("volume"), "mm³")
    bodies = lattice.shells.get("positive_outer_shell_count")
    if bodies is not None and bodies > 1:
        rows.add(tr("Separate bodies"), bodies)
    return rows


def surface_rows(data: Mapping[str, Any]) -> list[Row]:
    """Surface, pores and what matters for flow and for printing."""
    lattice, rows = _Lattice(data), _Rows()
    measured = lattice.measured
    rows.add(tr("Surface area"), measured.get("surface_area_mm2"), "mm²")
    rows.add(tr("Specific surface area"), measured.get("specific_surface_area_inv_mm"), "1/mm",
             tr("Surface of the cells over the volume of the part."))
    rows.add(tr("Porosity"), measured.get("porosity"), "%", scale=100.0)
    rows.add(tr("Pore diameter"), measured.get("median_pore_diameter_mm"), "mm", tr("Median"))
    rows.add(tr("Hydraulic diameter"), measured.get("hydraulic_diameter_mm") or None, "mm",
             tr("4 × pore volume / surface of the cells"))
    if lattice.channels:
        separate = lattice.channels.get("channels_separated")
        rows.add(tr("Flow channels"), tr("Separate") if separate else tr("Connected"), "",
                 tr("The two sides of the walls, such as the hot and the cold side of a heat exchanger."))
    rows.add(tr("Overhang area"), measured.get("overhang_fraction"), "%",
             tr("Share of the surface that points down at less than {angle:.0f}° to the build plate.",
                angle=float(measured.get("overhang_limit_deg") or 45.0)), scale=100.0)
    if measured.get("powder_drainable") is not None:
        rows.add(tr("Powder can leave"), tr("Yes") if measured["powder_drainable"] else tr_n(
            "No, {count} closed cavity", "No, {count} closed cavities", int(measured.get("trapped_void_count", 0))))
    return rows


def stiffness_rows(data: Mapping[str, Any]) -> list[Row]:
    """Effective elastic constants as shares of those of the solid material."""
    stiffness, rows = _mapping(_mapping(data.get("lattice_infill")).get("effective_stiffness")), _Rows()
    if not stiffness:
        return rows
    if stiffness.get("unavailable"):
        rows.add(tr("Effective stiffness"), tr("Not available"), "", tr_message(stiffness["unavailable"]))
        return rows

    def share(*names: str) -> str:
        return " / ".join(metric_value(stiffness.get(f"{name}_relative"), "%", 100.0) for name in names)

    basis = tr("Share of the solid's Young's modulus, for a Poisson ratio of {ratio:g}, along the axes of the cells.",
               ratio=float(stiffness.get("solid_poisson", 0.3)))
    if stiffness.get("stochastic_sample"):
        basis += " " + tr("From one sample of the random structure.")
    if stiffness.get("note"):
        basis += " " + tr_message(stiffness["note"])
    rows.add("E₁ / E₂ / E₃", share("ex", "ey", "ez"), "", basis)
    rows.add("G₁₂ / G₂₃ / G₃₁", share("gxy", "gyz", "gzx"), "", basis)
    rows.add(tr("Isotropic modulus"), share("young_isotropic"), "",
             tr("Hill average over all directions, as a share of the solid's Young's modulus."))
    rows.add(tr("Anisotropy index"), stiffness.get("universal_anisotropy"), "",
             tr("Universal anisotropy index: 0 is isotropic."))
    return rows


def _largest_displacement(data: Mapping[str, Any]) -> float | None:
    values = [_mapping(case).get("maximum_displacement") for case in data.get("structural_cases") or []]
    return max((value for value in values if value is not None), default=data.get("peak_displacement"))


def built_design_rows(data: Mapping[str, Any]) -> list[Row]:
    """What the generated cells of an optimization reach. The run itself takes them as very small."""
    generated, rows = _mapping(data.get("generated_lattice")), _Rows()
    if not generated:
        return rows
    stiffness = _mapping(generated.get("stiffness"))
    exact = tr("Calculated with the walls and struts of the generated cells.")
    rows.add(tr("Volume fraction"), data.get("final_vol_frac"), "%", scale=100.0)
    rows.add(tr("Mass"), data.get("mass") or None, "kg", scale=1000.0)
    rows.add(tr("Compliance"), stiffness.get("compliance"), "N·mm", exact)
    rows.add(tr("Maximum displacement"), _largest_displacement(stiffness), "mm", exact)
    return rows


def is_lattice(data: Mapping[str, Any]) -> bool:
    """Whether the result has a lattice, built or only optimized."""
    return bool(data.get("lattice_infill") or data.get("lattice_optimization") or data.get("generated_lattice"))


def lattice_sections(data: Mapping[str, Any]) -> list[tuple[str, list[Row]]]:
    """Titled groups of the rows that this result has."""
    groups = [(tr("Lattice geometry"), geometry_rows(data) + built_design_rows(data)),
              (tr("Surface and pores"), surface_rows(data)), (tr("Effective stiffness"), stiffness_rows(data))]
    return [(title, rows) for title, rows in groups if rows]


__all__ = ["built_design_rows", "geometry_rows", "is_lattice", "lattice_sections"]
