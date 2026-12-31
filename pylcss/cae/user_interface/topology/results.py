# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What a topology optimization and the FEA of its geometry found, as texts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.user_interface.cad.result_presentation import factor_value, fea_result, metric_value
from pylcss.translation import percentage, tr, tr_message, tr_n
from pylcss.user_interface.common.language import listed

Row = tuple[str, str]


def _rows(*entries: tuple[str, Any, str, float]) -> list[Row]:
    """A name and a value with its unit; a value that the result does not have gets no row."""
    return [(name, metric_value(value, unit, scale=scale)) for name, value, unit, scale in entries if value is not None]


def _percent(value: float) -> str:
    return metric_value(value, "%", 100.0)


# -- optimization ----------------------------------------------------------------------------

def run_outcome(run: Mapping[str, Any]) -> tuple[str, str]:
    """How the run ended, and its tone: "good" or "warning"."""
    if run.get("stopped"):
        return tr("Stopped by user"), "warning"
    return (tr("Converged"), "good") if run.get("converged") else (tr("Not converged"), "warning")


def objective(run: Mapping[str, Any]) -> Row:
    """What was minimized, and its value in the last iteration."""
    history = run.get("objective_history") or []
    if run.get("objective_mode") == "minimum_mass":
        share = run.get("final_vol_frac", history[-1] if history else None)
        return tr("Volume fraction"), "" if share is None else _percent(share)
    history = run.get("compliance_history") or []
    return tr("Compliance"), metric_value(run.get("compliance", history[-1] if history else None), "N·mm")


def design_volume_and_mass(result: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Those of the result geometry. The recovered surface of a lattice encloses its cells and does not count."""
    if not result.get("lattice_optimization"):
        volume, mass = result.get("recovered_design_volume"), result.get("recovered_design_mass")
        if volume is not None and mass is not None:
            return volume, mass
    return result.get("volume"), result.get("mass")


def design_rows(result: Mapping[str, Any]) -> list[Row]:
    """The optimized design."""
    rows = []
    fraction, limit = result.get("final_vol_frac"), result.get("target_vol_frac")
    minimum_mass = result.get("objective_mode") == "minimum_mass"
    if minimum_mass:
        rows += _rows((tr("Compliance"), result.get("compliance"), "N·mm", 1.0))
    elif fraction is not None and limit is not None:
        # The limit is nearly always reached; then its value says nothing more.
        text = _percent(fraction) if abs(fraction - limit) < 5e-4 else tr(
            "{value} (maximum {limit})", value=_percent(fraction), limit=percentage(f"{100 * limit:.4g}%"))
        rows.append((tr("Volume fraction"), text))
    zones = result.get("lattice_optimization")
    if zones:
        rows.append((tr("Cells / solid / void"), " / ".join(
            percentage(f"{zones.get(f'{zone}_fraction', 0.0):.0%}") for zone in ("lattice", "solid", "void"))))
    volume, mass = design_volume_and_mass(result)
    displacements = [case["maximum_displacement"] for case in result.get("structural_cases") or []
                     if case.get("maximum_displacement") is not None]
    rows += _rows(
        (tr("Volume"), volume, "mm³", 1.0),
        (tr("Mass"), mass or None, "kg", 1000.0),
        (tr("Maximum displacement"), max(displacements, default=None), "mm", 1.0),
    )
    stress, allowable = result.get("stress_pnorm"), (result.get("stress_aggregation") or {}).get("allowable_stress")
    if stress is not None and allowable:
        rows.append((tr("Maximum von Mises stress"), tr(
            "{value} (allowable {limit})", value=metric_value(stress, "MPa"), limit=metric_value(allowable, "MPa"))))
    return rows


# -- CAD body --------------------------------------------------------------------------------

def cad_text(result: Mapping[str, Any]) -> str:
    """The CAD body in one line, or why there is none."""
    report = result.get("cad_reconstruction") or {}
    if built_cad(result) is None:
        return tr_message(str(report.get("error") or "The CAD body could not be built.")) if report.get("failed") else ""
    if result.get("_cad_display_error"):
        return tr("The CAD body could not be drawn.")
    faces = tr_n("{count:,} face", "{count:,} faces", int(report.get("cad_face_count") or 0))
    volume = report.get("cad_volume")
    return faces if volume is None else listed((faces, metric_value(volume, "mm³")))


# -- FEA -------------------------------------------------------------------------------------

def fea_state(result: Mapping[str, Any]) -> tuple[str, str]:
    """What the FEA of the geometry says, and its tone: "good", "warning" or "bad"."""
    state = {"running": (tr("Running"), ""),
             "failed": (tr("Failed"), "bad"),
             "cancelled": (tr("Stopped by user"), "warning"),
             "settings_changed": (tr("Settings changed since this FEA"), "warning"),
             "geometry_changed": (tr("Geometry changed since the FEA"), "warning")}.get(result.get("fea_analysis_status"))
    if state is not None:
        return state
    if not fea_result(result):
        return "", ""
    gate = result.get("quality_gate") or {}
    if gate.get("verification_warnings"):
        return tr("Limits not met"), "bad"
    return tr("Limits met"), "good"


def fea_rows(result: Mapping[str, Any]) -> list[Row]:
    """The FEA of the CAD body or of the generated lattice."""
    analysis = fea_result(result)
    if not analysis:
        return []
    site = {"support": tr("at the edge of a support"), "inner edge": tr("at a sharp inner edge")}.get(
        (analysis.get("singular_peak") or {}).get("site"), "")
    rows = []
    stress = analysis.get("peak_stress_nodal", analysis.get("max_stress_gauss"))
    if stress is not None:
        value = metric_value(stress, "MPa")
        rows.append((tr("Maximum von Mises stress"), tr("{value} {place}", value=value, place=site) if site else value))
    displacements = [case["peak_displacement"] for case in analysis.get("case_checks") or [analysis]]
    distances = [metric_value(distance, "mm") for distance in analysis.get("unchecked_distances_mm") or ()]
    checked = {"away from supports": tr("Maximum away from the supports"),
               "away from supports and sharp edges": distances and tr(
                   "Maximum more than {support} from supports and {edge} from sharp edges",
                   support=distances[0], edge=distances[1]),
               }.get(analysis.get("checked_stress_place"), tr("Not exceeded in 99.9% of the volume"))
    elsewhere = stress is not None and (analysis.get("checked_stress") or stress) < stress
    rows += _rows((checked, analysis.get("checked_stress") if elsewhere else None, "MPa", 1.0))
    factor = analysis.get("minimum_yield_safety_factor", analysis.get("min_safety_factor"))
    if factor is not None:
        rows.append((tr("Minimum yield safety factor"), factor_value(factor)))
    rows += _rows(
        (tr("Maximum displacement"), max(displacements), "mm", 1.0))
    if analysis.get("load_case"):
        rows.append((tr("Load case shown"), tr_message(analysis["load_case"])))
    convergence = analysis.get("convergence_study") or {}
    levels = [level for level in convergence.get("levels") or [] if level.get("n_elements") is not None]
    if levels:
        outcome = {True: tr("converged"), False: tr("not converged")}.get(convergence.get("converged"), "")
        elements = tr("{count:,} elements", count=int(levels[-1]["n_elements"]))
        rows.append((tr("Mesh"), listed(filter(None, (elements, outcome)))))
    return rows


__all__ = ["Row", "cad_text", "design_rows", "design_volume_and_mass", "fea_rows", "fea_state", "objective", "run_outcome"]
