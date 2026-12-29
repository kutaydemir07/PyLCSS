# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What a crash study still needs before it can run."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from .conditions import CRASH_SUPPORT_TYPES
from .settings import StudyError, require_number
from .shell_mesh import check_shell_thickness

if TYPE_CHECKING:
    from .model import Study


def crash_issues(study: Study, supports: list[Any]) -> list[str]:
    """The missing or wrong inputs; *supports* are those that are not suppressed."""
    return [*_impact_issues(study, supports), *_part_issues(study), *_spot_weld_issues(study)]


def _impact_issues(study: Study, supports: list[Any]) -> Iterator[str]:
    scenario = study.impact.get_property("application_scope")
    if study.impact.moving_body and supports:
        yield "A moving body has no supports. Remove them, or set the scenario to Moving impactor."
    if scenario == "Fixed specimen + moving impactor" and not supports:
        yield "With a moving impactor the part needs a support."
    for support in supports:
        kind = support.get_property("support_type")
        if kind not in CRASH_SUPPORT_TYPES:
            yield f"{support.name()}: a crash study has no support of the type {kind}."
    try:
        study.impact.payload()
    except StudyError as exc:
        yield f"Impact: {exc}"
    try:
        study.solver.controls()
    except StudyError as exc:
        yield f"Solver: {exc}"


def _part_issues(study: Study) -> Iterator[str]:
    shells = study.mesh.get_property("mesh_type") == "Shell"
    for part in study.parts:
        try:
            if shells:
                check_shell_thickness(part)
            part.material.impact_payload()
        except StudyError as exc:
            yield f"{part.name}: {exc}"


def _spot_weld_issues(study: Study) -> Iterator[str]:
    rows = study.solver.get_property("spot_welds") or []
    if rows and study.mesh.get_property("mesh_type") != "Shell":
        yield "Spot welds join sheet parts: set the mesh type to Shell."
    parts = {part.name.casefold() for part in study.parts}
    welded: set[frozenset[str]] = set()
    for number, row in enumerate(rows, start=1):
        names = [str(name).strip() for name in row.get("parts") or []]
        if len(names) != 2:
            yield f"Spot welds: row {number} must name two parts."
            continue
        label, pair = f"Spot welds {names[0]} - {names[1]}", frozenset(name.casefold() for name in names)
        if unknown := [name for name in names if name.casefold() not in parts]:
            yield f"{label}: the study has no part named {unknown[0]!r}."
        elif len(pair) == 1:
            yield f"{label}: choose two different parts."
        elif pair in welded:
            yield f"{label}: the pair is welded more than once."
        else:
            welded.add(pair)
            try:
                require_number(row.get("pitch_mm"), "the pitch", positive=True)
                require_number(row.get("diameter_mm"), "the diameter", positive=True)
                require_number(row.get("normal_failure_kN") or 0.0, "the normal failure force", minimum=0.0)
                require_number(row.get("shear_failure_kN") or 0.0, "the shear failure force", minimum=0.0)
            except StudyError as exc:
                yield f"{label}: {exc}"
