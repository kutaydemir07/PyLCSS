# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Assess the designs against the limits of the study and compare those that keep them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .cost import part_cost
from .job import usable_analysis

if TYPE_CHECKING:
    from .plan import Design
    from .settings import GenerativeSettings

# Shapes that share this much of their common volume look alike.
SIMILAR_SHAPES = 0.85

MEETS, MISSES, UNCHECKED = "Meets the requirements", "Misses the requirements", "Not checked"


def summary_row(settings: GenerativeSettings, name: str, design: Design, output: dict[str, Any]) -> dict[str, Any]:
    """The values of one design for tables, plots and reports, in g, mm, MPa and cm³."""
    material, measures = design.material, output.get("measures") or {}
    volume = measures.get("volume") or output["volume"]
    row = {
        "name": name, "material": material["name"], "method": design.choice.method,
        "directions": list(design.choice.directions), "target": design.target, "target_unit": design.unit,
        "mass_g": volume * material["rho"] * 1e6, "volume_cm3": volume / 1e3,
        "share_of_space": volume / output["source_volume"], "size_mm": measures.get("size"),
        "surface_area_cm2": measures["surface_area"] / 1e2 if measures else None,
        "overhang_area_cm2": measures["overhang_area"] / 1e2 if "overhang_area" in measures else None,
        "build_height_mm": measures.get("build_height"),
        "stock_use": volume / measures["stock_volume"] if measures else None,
        "stress_mpa": None, "displacement_mm": None, "safety_factor": None,
        "iterations": output["iterations"], "elapsed_s": output.get("elapsed_s"), "favorite": False,
        "stopped": bool(output.get("stopped")), "best": [], "shape_group": 0,
    }
    if measures and (cost := part_cost(settings, design.choice.method, material, measures)):
        row["cost"], row["currency"], row["cost_items"] = cost["total"], cost["currency"], cost
    row["requirements"] = {
        "safety_factor": float(settings.get_property("validation_yield_safety_factor") or 0.0),
        "displacement_mm": float(settings.get_property("validation_displacement_limit_mm") or 0.0)}
    judge(row, output)
    return row


def _case_values(analysis: dict[str, Any], strength: float) -> list[dict[str, Any]]:
    """Preserve both the peak and the stress used for sizing, including the case each came from."""
    cases = []
    for case in analysis.get("case_checks") or [analysis]:
        stress = case["checked_stress"]
        cases.append({
            "name": case.get("name") or case.get("load_case") or "",
            "stress_mpa": stress, "peak_mpa": case.get("peak_stress", case.get("peak_stress_nodal")),
            "stress_region": case.get("checked_stress_place"), "body": case.get("checked_stress_body") or "",
            "displacement_mm": case["peak_displacement"],
            "safety_factor": strength / stress if strength > 0 and stress > 0 else None,
        })
    return cases


def judge(row: dict[str, Any], output: dict[str, Any]) -> None:
    """Reassess after every analysis, including a failed CAD verification. Never retain old stresses."""
    row.update(stress_mpa=None, peak_mpa=None, displacement_mm=None, safety_factor=None,
               stress_case="", stress_body="", displacement_case="", case_values=[], best=[], pareto=False)
    limits = row["requirements"]
    strength = float(output["design_material"].get("yield_strength") or 0.0)
    gate = output.get("quality_gate") or {}
    reasons, exceeded = [], []
    verified = usable_analysis(output)
    if output.get("stopped"):
        reasons.append("Optimization stopped before verification.")
        verified = False
    elif not verified:
        reasons.extend(gate.get("verification_warnings") or [
            output.get("fea_analysis_error") or "No valid FEA results. Check the mesh and rerun the analysis."])
    else:
        cases = _case_values(output["validation"], strength)
        stress = max(cases, key=lambda case: case["stress_mpa"])
        motion = max(cases, key=lambda case: case["displacement_mm"])
        row.update(case_values=cases, stress_mpa=stress["stress_mpa"], stress_case=stress["name"],
                   stress_body=stress["body"],
                   peak_mpa=max((c["peak_mpa"] for c in cases if c["peak_mpa"] is not None), default=None),
                   displacement_mm=motion["displacement_mm"], displacement_case=motion["name"],
                   safety_factor=stress["safety_factor"])
        if limits["safety_factor"]:
            if not math.isfinite(strength) or strength <= 0 or row["safety_factor"] is None:
                reasons.append("Yield safety factor unavailable. Check the yield strength and load cases.")
                verified = False
            elif row["safety_factor"] < limits["safety_factor"]:
                exceeded.append(f"Safety factor {row['safety_factor']:.4g} is below {limits['safety_factor']:g}.")
                if row["stress_body"]:
                    exceeded.append(f"The highest stress is in {row['stress_body']}, which the optimization does not "
                                    "change. Make this body stronger.")
        if limits["displacement_mm"] and row["displacement_mm"] > limits["displacement_mm"]:
            exceeded.append(f"Displacement {row['displacement_mm']:.5g} mm exceeds {limits['displacement_mm']:g} mm.")
    if row["target"] is not None:
        target = row["target"]
        if row["target_unit"].startswith("%"):
            limit = output["source_volume"] * output["design_material"]["rho"] * 1e6 * target / 100
        else:
            limit = target * (1000 if row["target_unit"] == "kg" else 1)
        limits["mass_g"] = limit
        if row["mass_g"] > limit and not math.isclose(row["mass_g"], limit, rel_tol=1e-10):
            exceeded.append(f"Mass {row['mass_g']:.6g} g exceeds {limit:.6g} g.")
    if not output.get("stopped") and not output["converged"]:
        reasons.append(output["message"].rstrip(".") + ".")
    failed = [check for check in gate.get("failed_checks", ()) if check != "optimizer_not_converged"]
    if failed:
        reasons.extend(output.get("warnings") or ["The recovered geometry failed the topology checks."])
    row["reasons"] = list(dict.fromkeys([*exceeded, *reasons]))
    row["state"] = UNCHECKED if not verified else MISSES if row["reasons"] else MEETS


def compare(outputs: dict[str, dict[str, Any]]) -> None:
    """Mark the best designs and group those with nearly the same shape."""
    rows = [output["design"] for output in outputs.values()]
    good = [row for row in rows if row["state"] == MEETS]
    for row in rows:
        row["best"] = []
        row["pareto"] = False
    if good:
        from pylcss.pareto import non_dominated_ranks

        objectives = np.array([[row["mass_g"], row["displacement_mm"]] for row in good])
        for row, rank in zip(good, non_dominated_ranks(objectives, np.zeros(len(good)))):
            row["pareto"] = bool(rank == 0)
    for label, name, highest in (
            ("Lightest", "mass_g", False), ("Smallest displacement", "displacement_mm", False),
            ("Highest safety factor", "safety_factor", True), ("Lowest cost", "cost", False)):
        known = [row for row in good if row.get(name) is not None and math.isfinite(row[name])]
        if len(known) > 1:
            best = (max if highest else min)(row[name] for row in known)
            for row in known:
                if row[name] == best:
                    row["best"].append(label)
    _group_similar_shapes(outputs)


def _group_similar_shapes(outputs: dict[str, dict[str, Any]]) -> None:
    """Number the groups of designs whose shapes overlap for the most part; the material does not count."""
    groups: list[np.ndarray] = []
    for output in outputs.values():
        solid = np.asarray(output["density"]) >= output["density_cutoff"]
        for number, first in enumerate(groups, 1):
            if first.shape == solid.shape and (
                    np.count_nonzero(first & solid) >= SIMILAR_SHAPES * np.count_nonzero(first | solid)):
                break
        else:
            groups.append(solid)
            number = len(groups)
        output["design"]["shape_group"] = number
