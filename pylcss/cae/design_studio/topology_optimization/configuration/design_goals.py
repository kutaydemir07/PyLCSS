# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The goals of a topology optimization, with the names that a study file stores."""

from __future__ import annotations

DESIGN_GOALS = (
    "Lightweight Stiffness",
    "Minimum Mass Under Stress",
)


def normalize_design_goal(value: object = None) -> str:
    """Return a current goal name; reject unsupported goals."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DESIGN_GOALS[0]
    if not isinstance(value, str):
        raise ValueError(f"Design goal must be {' or '.join(DESIGN_GOALS)}.")
    text = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
    for goal in DESIGN_GOALS:
        if text == goal.lower():
            return goal
    raise ValueError(f"Design goal must be {' or '.join(DESIGN_GOALS)}.")
