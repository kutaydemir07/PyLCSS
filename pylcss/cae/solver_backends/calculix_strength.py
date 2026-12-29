# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Safety factors of the parts by the failure criterion of their material."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.composite_failure import load_factor_at_failure
from pylcss.cae.solver_backends.calculix_post import principal_stresses
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.coordinate_axes import rotate_symmetric_tensor
from pylcss.cae.solver_backends.material_directions import is_composite
from pylcss.cae.solver_backends.validation import positive_float

DEFAULT_CRITERION = "Von Mises (Ductile)"


def failure_criterion(material: dict[str, Any]) -> str:
    return str(material.get("failure_criterion") or DEFAULT_CRITERION)


def brittle_safety_factor(stress_tensor: np.ndarray, material: dict) -> tuple[np.ndarray, float | None]:
    """Nodal safety factor of a brittle material and its minimum.

    Maximum principal stress: n = S_t / sigma_1. Mohr-Coulomb (brittle
    Coulomb-Mohr): 1/n = max(sigma_1, 0)/S_t + max(-sigma_3, 0)/S_c, which
    reduces to the maximum principal rule in tension and to S_c/|sigma_3| in
    compression.
    """
    tensile = positive_float(material.get("tensile_strength"), label="Material tensile strength")
    mohr = str(material.get("failure_criterion") or "").startswith("Mohr")
    compressive = (
        positive_float(material.get("compressive_strength"), label="Material compressive strength") if mohr else None)
    largest, _middle, smallest = principal_stresses(stress_tensor)
    ratio = np.maximum(largest, 0.0) / tensile
    if mohr:
        ratio = ratio + np.maximum(-smallest, 0.0) / compressive
    factor = np.where(ratio > 1e-12, np.clip(1.0 / np.maximum(ratio, 1e-12), 0.01, 100.0), 100.0)
    peak = float(np.max(ratio)) if ratio.size else 0.0
    return factor, (1.0 / peak if peak > 1e-12 else None)


def composite_safety_factor(
    stress_tensor: np.ndarray, material: dict, *, warnings: list[str] | None = None,
) -> tuple[np.ndarray, float | None]:
    """Nodal safety factor by a ply criterion and its minimum: the factor on the load that reaches the criterion.

    The stresses are those in the directions 1, 2, 3 of the ply.
    """
    tensor = np.asarray(stress_tensor, dtype=float)
    strengths = material.get("composite_strengths") or {}
    name = str(material.get("failure_criterion") or "").replace(" (Composite)", "").strip()
    factor = load_factor_at_failure(tensor, strengths, criterion=name)
    minimum = float(np.min(factor)) if factor.size else np.inf
    if warnings is not None and factor.size:
        # The criteria are plane-stress laws of a ply. Weigh the other three
        # stresses against the matrix strengths to see whether that holds.
        across = np.zeros_like(tensor)
        across[:, 1], across[:, 3] = tensor[:, 2], np.hypot(tensor[:, 4], tensor[:, 5])
        through = load_factor_at_failure(across, strengths, criterion="Max Stress")
        if float(np.min(through)) < minimum:
            warnings.append(
                f"{name} looks at the ply stresses 11, 22 and 12 only, but the stress through the "
                f"thickness (33, 13, 23) reaches the matrix strengths first (factor {np.min(through):.3g}). "
                "The safety factor does not include delamination."
            )
    return np.clip(factor, 0.01, 100.0), minimum if np.isfinite(minimum) else None


def safety_factors(
    snap: dict[str, Any], parts: list[DeckPart], owned: list[np.ndarray],
    axes: np.ndarray | None, notes: dict[str, str],
) -> tuple[np.ndarray | None, list[float | None]]:
    """Safety factor at the nodes of one increment and the smallest one of each part.

    *axes* are the material directions of the nodes. What limits a composite criterion goes to *notes*.
    """
    vm, stress = snap.get("von_mises"), snap.get("stress")
    smallest: list[float | None] = [None] * len(parts)
    if vm is None or not vm.size:
        return None, smallest
    field = np.full(vm.shape, np.nan)
    for index, (part, rows) in enumerate(zip(parts, owned)):
        criterion = failure_criterion(part.material)
        strength = float(part.material.get("yield_strength") or 0.0)
        if not rows.size:
            continue
        if criterion.endswith("(Brittle)"):
            field[rows], smallest[index] = brittle_safety_factor(stress[rows], part.material)
        elif is_composite(part):
            remarks: list[str] | None = [] if part.kind == "solid" else None
            field[rows], smallest[index] = composite_safety_factor(
                rotate_symmetric_tensor(stress[rows], axes[rows]), part.material, warnings=remarks)
            if remarks:
                notes[part.name] = remarks[0]
        elif strength > 0.0:
            field[rows] = np.clip(strength / np.maximum(vm[rows], 1e-12), 0.01, 100.0)
            peak = float(np.max(vm[rows]))
            smallest[index] = strength / peak if peak > 1e-12 else None
    return (field if np.isfinite(field).any() else None), smallest
