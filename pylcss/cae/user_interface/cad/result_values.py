# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The nodal values that color a result."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from .result_fields import CRASH_FIELDS, PLASTIC_STRAIN_FIELD, derived_nodal_field

__all__ = ["NodalValues", "nodal_values", "yield_strength"]


class NodalValues(NamedTuple):
    values: np.ndarray
    name: str  # of the array in the 3D view
    title: str  # of the legend


def yield_strength(data: Mapping[str, Any]) -> float:
    """The yield strength in MPa that the von Mises stress is compared with.

    0 if there is none, if the parts have different ones or if another criterion decides.
    """
    decides = "Von Mises" in str(data.get("safety_factor_basis") or "Von Mises")
    return float(data.get("yield_strength") or 0.0) if decides else 0.0


def _safety_factor(data: Mapping[str, Any]) -> np.ndarray | None:
    """The stored safety factor, else that of the von Mises stress."""
    stored, stress = data.get("safety_factor"), data.get("stress")
    strength = float(data.get("yield_strength") or 0.0)
    if stored is not None or stress is None or strength <= 0.0:
        return stored
    return np.clip(strength / np.maximum(np.asarray(stress, dtype=float), 1e-12), 0.01, 100.0)


def nodal_values(data: Mapping[str, Any], field: str) -> NodalValues | None:
    """The values of *field* at the nodes of ``data["mesh"]``, or None if the result has none."""
    derived = derived_nodal_field(data, field) if data else None
    if derived is not None:
        return NodalValues(*derived)
    values, name, title = data.get("stress"), "VonMises", "Von Mises Stress (MPa)"
    if field == "Displacement" or field.startswith("Mode "):
        moves = data.get("displacement")
        values = None if moves is None else np.linalg.norm(np.reshape(moves, (-1, 3)), axis=1)
        name, title = "Displacement", "Displacement (mm)"
    elif field == "Safety Factor":
        values, name, title = _safety_factor(data), "SafetyFactor", "Safety Factor"
    elif field == PLASTIC_STRAIN_FIELD:
        values, name, title = data.get("plastic_strain"), "PlasticStrain", "Equivalent Plastic Strain"
    elif data.get("type") == "crash_frame" and field in CRASH_FIELDS:
        _key, name, title = CRASH_FIELDS[field]  # the frame holds them as its stress
    if values is None or np.size(values) != np.asarray(data["mesh"].p).shape[1]:
        return None
    return NodalValues(np.asarray(values, dtype=float).reshape(-1), name, title)
