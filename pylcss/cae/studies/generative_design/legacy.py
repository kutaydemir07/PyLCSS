# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Read studies that stored manufacturing choices and keep-out volumes as text."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ..geometry import GeometrySettings
from ..settings import StudyError
from ..study_items import OBSTACLE, PRESERVED
from .methods import ADDITIVE, CASTING, CUTTING, MILLING, UNRESTRICTED
from .settings import MAXIMUM_STIFFNESS, SHARE_OF_SPACE

if TYPE_CHECKING:
    from ..model import Study


def _bodies(study: Study, settings: dict[str, Any], prefix: str, role: str) -> None:
    def add(values):
        part = study.add_part(role)
        part.geometry = GeometrySettings(part.name, values)
        part.role = role

    if filename := settings.get(prefix + "_step"):
        add({"source": "CAD File", "filepath": filename})
    for line in str(settings.get(prefix + "_boxes") or "").split(";"):
        if not line.strip():
            continue
        try:
            numbers = [float(text) for text in line.split(",")]
        except ValueError:
            numbers = []
        if len(numbers) != 6 or not all(map(math.isfinite, numbers)) or min(numbers[3:]) <= 0:
            raise StudyError(f"Invalid {role} box. Expected a centre and three positive dimensions in mm.")
        x, y, z, length, width, height = numbers
        add({"source": "Box", "translate_x": x, "translate_y": y, "translate_z": z,
             "length_x": length, "width_y": width, "height_z": height})


def migrate_design_settings(study: Study, settings: dict[str, Any]) -> None:
    keys = {"volume_limits", "manufacturing_options", "preserve_step", "obstacle_step",
            "preserve_boxes", "obstacle_boxes", "search_mode", "tool_axis", "build_axis", "cost_mode"}
    if "goal" in settings or not keys.intersection(settings):
        return
    settings.update(goal=MAXIMUM_STIFFNESS, mass_targets=settings.get("volume_limits", "30, 45, 60"),
                    mass_unit=SHARE_OF_SPACE)
    methods, cutting, casting = [], [], []
    for option in settings.get("manufacturing_options", ["Free"]):
        if option.startswith("Extrude "):
            cutting.append(option.split()[-1])
            methods.append(CUTTING)
        elif option.startswith("Draw "):
            casting.append(option.split()[-1])
            methods.append(CASTING)
        else:
            methods.append({"Free": UNRESTRICTED, "Print": ADDITIVE, "CNC": MILLING}.get(option, option))
    settings["methods"] = list(dict.fromkeys(methods))
    if cutting:
        settings["cutting_axes"] = cutting
    if casting:
        settings["draw_directions"] = casting
    if MILLING in methods:
        settings.update(tool_directions=[settings.get("tool_axis", "+Z")],
                        tool_length=settings.get("tool_reach", 50.0), tool_diameter=settings.get("tool_diameter", 6.0))
    if ADDITIVE in methods:
        settings["build_directions"] = [settings.get("build_axis", "+Z")]
    _bodies(study, settings, "preserve", PRESERVED)
    _bodies(study, settings, "obstacle", OBSTACLE)
    study.load_notes.append("Volume limits were converted to mass targets. Review the yield safety factor before running.")
    if "search_mode" in settings or "cost_mode" in settings:
        study.load_notes.append("Each combination now runs separately. Review process rates before enabling cost estimates.")
