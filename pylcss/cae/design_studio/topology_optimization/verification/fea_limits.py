# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Compare the FEA of a topology or lattice result with its limits."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

VERIFICATION_DEFAULTS = {
    "validation_yield_safety_factor": 1.0,
    "validation_displacement_limit_mm": 0.0,
}


def volume_within(fraction: float, limit: float) -> bool:
    """Whether a design keeps its volume limit within the tolerance of the optimizer."""
    return fraction <= limit + max(1e-4, 0.01 * limit)


def judge_fea(result: dict[str, Any], *, yield_strength: float | None = None, safety_factor: float | None = None,
              displacement_limit: float | None = None) -> dict[str, Any]:
    """Put the limits that the FEA of *result* exceeds into its warnings, in place of those of an earlier call.

    A limit that is not given stays as it was.
    """
    limits = dict(result.get("verification_criteria") or {})
    for name, value in (("yield_strength", yield_strength), ("safety_factor", safety_factor),
                        ("displacement_limit_mm", displacement_limit)):
        if value is not None:
            limits[name] = float(value)
    gate = result.get("quality_gate") or {}
    earlier = set(gate.get("verification_warnings") or ())
    messages = list(_volume_messages(result))
    if result.get("validation") and result.get("fea_analysis_status") in (None, "completed"):
        # A generative study compares its designs with the limits itself.
        messages += _fea_messages(result["validation"], limits, _stress_remedy(result), has_limits="measures" not in result)
    result["verification_criteria"] = limits
    # Older versions had the checks of the FEA among the failed ones.
    result["quality_gate"] = {"failed_checks": gate.get("base_failed_checks", gate.get("failed_checks", [])),
                              "verification_warnings": messages}
    result["warnings"] = list(dict.fromkeys(
        [*(text for text in result.get("warnings") or [] if text not in earlier), *messages]))
    return result


def _volume_messages(result: Mapping[str, Any]) -> Iterator[str]:
    fraction, limit = result.get("final_vol_frac"), (result.get("topology_source") or {}).get("target_vol_frac")
    if result.get("generated_lattice") and None not in (fraction, limit) and not volume_within(fraction, limit):
        yield f"The generated lattice fills {fraction:.1%} of the design space, and {limit:.1%} is allowed."


def _stress_remedy(result: Mapping[str, Any]) -> str:
    if result.get("lattice_optimization") or result.get("generated_lattice"):
        return "Raise the maximum volume fraction."
    if (result.get("stress_aggregation") or {}).get("allowable_stress"):
        # Coarse elements underestimate the stress in thin members. A cantilever of minimum mass with
        # 250 MPa allowed reaches 342 MPa in the FEA with 3 elements per member, and 245 MPa with 5.
        return "Use smaller elements in the optimization."
    return "Raise the maximum volume fraction or limit the von Mises stress in the optimization."


def _fea_messages(analysis: Mapping[str, Any], limits: Mapping[str, float], stress_remedy: str, *,
                  has_limits: bool = True) -> Iterator[str]:
    cases = analysis.get("case_checks") or [{**analysis, "converged": analysis["convergence_study"]["converged"]}]
    if any(case.get("converged") is False for case in cases):
        yield "The results of the FEA still change with a finer mesh. Use smaller elements."
    if not all(case.get("equilibrium_balanced") for case in cases):
        yield "In the FEA, the loads and the reaction forces are not in equilibrium."
    if not has_limits:
        return
    strength = limits.get("yield_strength", 0.0)
    stress = max(case["checked_stress"] for case in cases)
    allowed = strength / limits.get("safety_factor", 1.0)
    if strength <= 0.0:
        yield "Enter the yield strength of the material, so that the stress of the FEA can be checked."
    elif stress > allowed:
        yield f"The stress in the FEA is {stress:.4g} MPa, and {allowed:.4g} MPa is allowed." + " " + stress_remedy
    displacement, limit = max(case["peak_displacement"] for case in cases), limits.get("displacement_limit_mm", 0.0)
    if 0.0 < limit < displacement:
        yield (f"The displacement in the FEA is {displacement:.4g} mm, and {limit:.4g} mm is allowed. "
               "Raise the maximum volume fraction.")


__all__ = ["VERIFICATION_DEFAULTS", "judge_fea", "volume_within"]
