# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Geometry of one design variable at one of its limits."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..settings import StudyError
from .dimensions import apply_dimensions
from .mesh_check import MorphRejected
from .morph_fields import StressField
from .morph_model import MorphModel
from .trial_model import build_design_model, solve_design


def preview_design_variable(
    study: Any, cache: Any, variable: Mapping[str, Any], value: float, cancel_callback=None,
) -> dict[str, Any]:
    """Shapes or morphed meshes of a design in which only *variable* has changed, and a message."""
    if variable["kind"] == "section":
        raise StudyError("A section changes no surface that could be shown.")
    if variable["kind"] == "cad_param":
        apply_dimensions(study, [variable], [value])
        return {"shapes": [cache.shape(part) for part in study.parts], "message": ""}

    model = build_design_model(study, cache, None, cancel_callback)
    stress = None
    if variable["kind"] == "free_shape" and variable["mode_index"] == 0:
        solution = solve_design(model, study, study.solver.fea_solver_proxy(), cancel_callback=cancel_callback)
        sizes = [np.asarray(component["mesh"].p).shape[1] for component in model.components]
        values = np.asarray(solution.cases[solution.governing_case]["stress"], dtype=float).reshape(-1)
        stress = StressField(np.split(values, np.cumsum(sizes)[:-1]), study.solver.positive_limit("stress_limit_mpa"))
    morph = MorphModel(study, model, [variable], stress)
    try:
        morphed, movement, _quality = morph.design([value])
    except MorphRejected as exc:
        raise StudyError(f"The mesh cannot take this value: {exc}") from exc
    names = [component["name"] for component in morphed.components]
    moved = ", ".join(f"{name} {float(distance.max()):.3g} mm" for name, distance in zip(names, movement)
                      if distance.max() > 1e-6)
    message = f"Largest movement: {moved}." if moved else "Nothing moves."
    if problems := morph.dragged(0, [value]):
        message += " Not allowed, because it " + ", ".join(problems) + "."
    return {"meshes": [(name, component["mesh"]) for name, component in zip(names, morphed.components)],
            "movement": np.concatenate(movement), "message": message}
