# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The ways to make a part, and what each of them does to the optimization."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pylcss.cae.design_studio.topology_optimization.optimization.manufacturing_filter import (
    Manufacturing, Milling, Printing,
)
from pylcss.cae.design_studio.topology_optimization.optimization.problem import DRAW_DIRECTIONS, SIDES

from ..settings import SettingsBlock, StudyError, require_number

UNRESTRICTED, ADDITIVE, MILLING, CUTTING, CASTING = METHODS = (
    "Unrestricted", "Additive", "3-axis milling", "2-axis cutting", "Casting")
AXES = ("X", "Y", "Z")
CASTING_DIRECTIONS = tuple(name for name in DRAW_DIRECTIONS if name != "None")
# The setting with the directions of a method, its choices, and its name in messages
DIRECTIONS = {
    ADDITIVE: ("build_directions", SIDES, "a build direction"),
    MILLING: ("tool_directions", SIDES, "a tool direction"),
    CUTTING: ("cutting_axes", AXES, "a cutting axis"),
    CASTING: ("draw_directions", CASTING_DIRECTIONS, "a draw direction"),
}


@dataclass(frozen=True)
class MethodChoice:
    """A method with its direction, as one design uses it."""

    method: str
    directions: tuple[str, ...] = ()
    # Settings of the topology optimization, and the filter that the densities pass
    values: dict[str, Any] = field(default_factory=dict)
    manufacturing: Manufacturing | None = None

    def unsymmetric_axes(self) -> str:
        """The axes across which this method cannot make a mirrored part."""
        if self.method == ADDITIVE:
            return self.directions[0][-1]
        if self.method == MILLING:
            return "".join(axis for axis in AXES if (f"+{axis}" in self.directions) != (f"-{axis}" in self.directions))
        if self.method == CASTING and self.directions[0][0] in "+-":
            return self.directions[0][-1]
        return ""


def _chosen(settings: SettingsBlock, name: str, allowed: tuple[str, ...], missing: str) -> list[str]:
    values = settings.get_property(name)
    if isinstance(values, (list, tuple)) and any(value not in allowed for value in values):
        raise StudyError(f"Invalid selection for {name}. Choose from {', '.join(allowed)}.")
    values = [value for value in allowed if value in values] if isinstance(values, (list, tuple)) else []
    if not values:
        raise StudyError(f"Choose {missing}.")
    return values


def chosen_methods(settings: SettingsBlock) -> list[str]:
    return _chosen(settings, "methods", METHODS, "a manufacturing method")


def method_choices(settings: SettingsBlock) -> Iterator[MethodChoice]:
    """Every method of the study with every direction. Milling uses all its tool directions for one design."""
    for method in chosen_methods(settings):
        if method == UNRESTRICTED:
            yield MethodChoice(method)
            continue
        name, allowed, missing = DIRECTIONS[method]
        directions = _chosen(settings, name, allowed, missing)
        if method == MILLING:
            yield MethodChoice(method, tuple(directions), manufacturing=_milling(settings, directions))
            continue
        for direction in directions:
            if method == ADDITIVE:
                angle = require_number(settings.get_property("overhang_angle"), "Overhang angle", positive=True)
                yield MethodChoice(method, (direction,), manufacturing=_checked(Printing, direction, angle))
            elif method == CUTTING:
                yield MethodChoice(method, (direction,), {"extrusion_axis": direction})
            else:
                yield MethodChoice(method, (direction,), {"draw_direction": direction})


def _milling(settings: SettingsBlock, directions: list[str]) -> Milling:
    diameter, length, head = (
        require_number(settings.get_property(name), label, positive=True) for name, label in (
            ("tool_diameter", "Tool diameter"), ("tool_length", "Tool length"), ("head_diameter", "Head diameter")))
    return _checked(Milling, tuple(directions), diameter, length, head)


def _checked(kind: type, *values: Any) -> Manufacturing:
    try:
        return kind(*values)
    except ValueError as exc:
        raise StudyError(str(exc)) from exc
