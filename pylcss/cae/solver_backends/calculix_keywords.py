# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Keywords of the user in the CalculiX input file.

A study stores each text with its place: ``{"action": "append_model", "text": ...}`` goes in front of
the first step, ``{"action": "append_step", "step_index": 0, "text": ...}`` to the end of that step
of the input file. The step -1 is the last one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pylcss.cae.solver_backends.base import SolverBackendError

MODEL = "append_model"
STEP = "append_step"
LAST_STEP = -1


def insert_keywords(deck: str, edits: Sequence[dict[str, Any]]) -> str:
    """The input file with the texts of the user in their places."""
    lines = deck.splitlines()
    for edit in edits:
        added = str(edit.get("text") or "").strip("\n").splitlines()
        if added:
            position = _position(lines, edit)
            lines[position:position] = added
    return "\n".join(lines) + "\n"


def _position(lines: list[str], edit: dict[str, Any]) -> int:
    if edit.get("action") == MODEL:
        return next(row for row, line in enumerate(lines) if _keyword(line) == "*STEP")
    ends = [row for row, line in enumerate(lines) if _keyword(line) == "*END STEP"]
    number = int(edit.get("step_index", 0))
    if number >= len(ends):
        raise SolverBackendError(
            f"The keyword editor adds keywords to step {number + 1}, but the input file ends with step {len(ends)}.")
    return ends[number]


def _keyword(line: str) -> str:
    return line.split(",", 1)[0].strip().upper()


def keyword_problem(text: str) -> str:
    """What is wrong with a text for the input file, or nothing."""
    cards = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("**")]
    if cards and not cards[0].startswith("*"):
        return "The text must start with a keyword, such as *CONTROLS."
    if any(_keyword(card) in ("*STEP", "*END STEP") for card in cards):
        return "Steps cannot be added here. Choose the analysis type Multi-step for several steps."
    return ""
