# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The impact of a crash study: what moves, how fast, and what it hits."""

from __future__ import annotations

from typing import Any

import numpy as np

from .conditions import ConditionSettings, geometries_of
from .settings import StudyError, require_number

CRASH_SCENARIOS = (
    "Fixed specimen + moving impactor",
    "Moving body + fixed wall",
    "Prescribed moving wall",
)
IMPACTOR_SHAPES = ("Flat wall", "Rigid pole")
# FMVSS 214 and Euro NCAP side-pole tests use a 254 mm rigid pole.
_POLE_DIAMETER_MM = 254.0


class ImpactSettings(ConditionSettings):
    """The impact. Velocity is in mm/ms (= m/s): 56 km/h is 15.556 mm/ms."""

    KIND = "impact"
    TITLE = "Impact"

    def declare(self) -> None:
        self.create_property("application_scope", CRASH_SCENARIOS[0], widget_type="combo", items=CRASH_SCENARIOS)
        self.create_property("velocity_x", 0.0, widget_type="float")
        self.create_property("velocity_y", 0.0, widget_type="float")
        self.create_property("velocity_z", -10.0, widget_type="float")
        self.create_property("impactor_mass_kg", 25.0, widget_type="float")
        self.create_property("impactor_shape", IMPACTOR_SHAPES[0], widget_type="combo", items=IMPACTOR_SHAPES)
        self.create_property("pole_diameter_mm", _POLE_DIAMETER_MM, widget_type="float")
        self.create_property("pole_axis", "Z", widget_type="combo", items=("X", "Y", "Z"))
        # Folding walls touch themselves, and steel on steel slides with friction;
        # 0.1 is the usual starting coefficient in crash models.
        self.create_property("wall_friction", 0.1, widget_type="float")
        self.create_property("self_contact_enabled", True, widget_type="bool")
        self.create_property("self_contact_friction", 0.1, widget_type="float")

    def migrate_saved_settings(self, saved: dict[str, Any]) -> None:
        """Older files moved a wall at a constant speed with an impactor that has no mass."""
        if self.has_mass() and not self.moving_body and saved.get("impactor_mass_kg") == 0:
            self.set_property("application_scope", "Prescribed moving wall")

    @property
    def moving_body(self) -> bool:
        return self.get_property("application_scope") == "Moving body + fixed wall"

    @property
    def pole(self) -> bool:
        return self.get_property("impactor_shape") == "Rigid pole"

    def has_mass(self) -> bool:
        """Whether a mass applies: a pole and a prescribed wall keep their speed."""
        return self.moving_body or (self.get_property("application_scope") == CRASH_SCENARIOS[0] and not self.pole)

    def takes_selection(self) -> bool:
        """A flat wall has no end and meets the foremost point, so only a pole needs a place."""
        return self.pole

    def needs_selection(self) -> bool:
        """A pole without a selected face passes through the middle of the part."""
        method = self.selection.get_property("selector_type")
        return self.pole and (method != "Picked" or bool(self.selection.picked_indices()))

    def _direction(self) -> np.ndarray:
        velocity = np.array([
            require_number(self.get_property(f"velocity_{axis}"), f"Velocity {axis.upper()}") for axis in "xyz"])
        speed = float(np.linalg.norm(velocity))
        if speed <= 1.0e-12:
            raise StudyError("Enter a velocity.")
        if self.pole and abs(velocity["XYZ".index(self.get_property("pole_axis"))]) > 0.9 * speed:
            raise StudyError("The pole axis is nearly parallel to the velocity. Choose another pole axis.")
        return velocity

    def payload(self, selection_payload: Any = None) -> dict[str, Any]:
        """The impact for the solver; *selection_payload* holds the faces in the middle of which a pole hits."""
        mass = 0.0
        if self.has_mass():
            mass = require_number(self.get_property("impactor_mass_kg"), "Impactor mass" if not self.moving_body else "Added mass", minimum=0.0,
                                  positive=not self.moving_body)
        return {
            "application_scope": self.get_property("application_scope"),
            "velocity": self._direction(),
            "impactor_mass_kg": mass,
            "impactor_shape": self.get_property("impactor_shape"),
            "pole_diameter_mm": require_number(
                self.get_property("pole_diameter_mm"), "Pole diameter", positive=True) if self.pole else 0.0,
            "pole_axis": self.get_property("pole_axis"),
            "face_list": geometries_of(selection_payload) if selection_payload is not None else [],
            "condition": self.selection.get_property("condition") if self.selection.is_condition() else "",
            "wall_friction": require_number(self.get_property("wall_friction"), "Wall friction", minimum=0.0),
            "self_contact_enabled": bool(self.get_property("self_contact_enabled")),
            "self_contact_friction": require_number(
                self.get_property("self_contact_friction"), "Self-contact friction", minimum=0.0),
        }
