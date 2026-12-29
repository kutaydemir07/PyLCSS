# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Tell when a vibration analysis has too few modes for its load or its highest frequency.

Mode superposition gives nothing of the response that lies in the modes it leaves out: an axial load on
a bar whose computed modes all bend moves it by almost nothing. The deflection under the same load at
rest shows how much of it the modes can carry.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import MODE
from pylcss.cae.solver_backends.calculix_steps import Step, with_supports_at_rest

DRIVEN_VIBRATIONS = frozenset({"Modal Dynamic", "Steady-State Dynamics"})
_LEAST_SHARE = 0.9
# Parameters of a load that say when it acts: its course over time or frequency, and its phase.
_COURSE = re.compile(r",\s*(AMPLITUDE|LOAD CASE)\s*=[^,]+", re.IGNORECASE)


def load_at_rest(steps: list[Step]) -> list[Step]:
    """The load of the vibration as a static step, or nothing if no load drives it."""
    if len(steps) != 1 or steps[0].step_type not in DRIVEN_VIBRATIONS:
        return []
    step = steps[0]
    if not (step.cload_lines or step.cload_blocks or step.dload_lines or step.dload_blocks):
        return []
    return [replace(
        # CalculiX adds the motion of a support to the response without the modes.
        with_supports_at_rest(step), name="Load at rest", step_type="Static", time_period=1.0, initial_increment=1.0,
        cload_blocks=_constant(step.cload_blocks), dload_blocks=_constant(step.dload_blocks),
    )]


def _constant(blocks: list[list[str]]) -> list[list[str]]:
    """The blocks at their full value and all at once."""
    return [[_COURSE.sub("", head), *rows] for head, *rows in blocks]


def warn_of_missing_modes(result: dict[str, Any], deflection: np.ndarray | None, highest_frequency: float) -> None:
    """*deflection* are the displacements under the load at rest, *highest_frequency* the end of a sweep or 0."""
    shapes = [
        snap["displacement"].ravel() for snap in result["increments"]
        if snap.get("kind") == MODE and snap.get("displacement") is not None]
    if deflection is not None and shapes and np.any(deflection):
        share = _share_of_modes(np.stack(shapes, axis=1), deflection.ravel())
        if share < _LEAST_SHARE:
            result["warnings"].append(
                f"The {len(shapes)} computed modes hold {100.0 * share:.0f}% of the static deflection under "
                "this load, so the response is too small. Raise the number of modes.")
            return
    last = max((row["frequency_hz"] for row in result.get("eigenvalues") or []), default=0.0)
    wanted = 1.5 * highest_frequency
    if 0.0 < last < wanted:
        result["warnings"].append(
            f"The last computed mode is at {last:.4g} Hz. The response is too small near the highest "
            f"frequency until the modes reach {wanted:.4g} Hz. Raise the number of modes.")


def _share_of_modes(shapes: np.ndarray, deflection: np.ndarray) -> float:
    fit = shapes @ np.linalg.lstsq(shapes, deflection, rcond=None)[0]
    return 1.0 - float(np.linalg.norm(deflection - fit) / np.linalg.norm(deflection))
