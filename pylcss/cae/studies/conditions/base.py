# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What supports, loads and the impact of a crash have in common."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.selection import normalize_geometries

from ..selection import SelectionSettings
from ..settings import SettingsBlock, StudyError, require_number
from ..value_labels import value_label

AXIS_DIRECTIONS = {"+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0),
                   "-Y": (0.0, -1.0, 0.0), "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0)}


class ConditionSettings(SettingsBlock):
    """A support or load together with the faces it applies to."""

    def __init__(self, name: str = "", values: dict[str, Any] | None = None,
                 selection: SelectionSettings | None = None) -> None:
        super().__init__(name, values)
        self.selection = selection or SelectionSettings(self.TITLE)

    def copy(self) -> ConditionSettings:
        return type(self)(self.name(), self.values(), self.selection.copy())

    def is_enabled(self) -> bool:
        return not self.has_property("enabled") or bool(self.get_property("enabled"))

    def type_name(self) -> str:
        """The stored name of its type, e.g. "Pressure"."""
        return ""

    def needs_selection(self) -> bool:
        """Whether it acts on selected faces, edges or vertices instead of the whole part."""
        return True

    def default_name(self, type_name: str | None = None) -> str:
        """Name a new condition of this type gets."""
        return value_label(type_name or self.type_name() or self.TITLE)

    def has_default_name(self, type_name: str | None = None) -> bool:
        """Whether the name is the default one of the type, with or without a number."""
        # Older files hold these names with capitals ("Fixed Support").
        base = self.default_name(type_name).lower()
        name = self.name().lower()
        if name == base:
            return True
        prefix, _, number = name.rpartition(" ")
        return prefix == base and number.isdigit()

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["selection"] = self.selection.to_dict()["settings"]
        return data

    # -- values --------------------------------------------------------------------------
    def number(self, name: str, label: str, **limits: Any) -> float:
        return require_number(self.get_property(name), label, **limits)

    def vector(self, name: str, label: str) -> np.ndarray:
        """The settings *name*_x, *name*_y and *name*_z."""
        return np.array([self.number(f"{name}_{axis}", f"{label} {axis.upper()}") for axis in "xyz"])

    def nonzero_vector(self, name: str, label: str) -> np.ndarray:
        vector = self.vector(name, label)
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise StudyError(f"{self.name()}: enter at least one non-zero {label.lower()} component.")
        return vector

    def solver_values(self, faces: list[Any] | None = None) -> dict[str, Any]:
        """The entered values as the solvers take them, or a StudyError. *faces* are the selected ones, if known."""
        raise NotImplementedError

    def value_issue(self) -> str | None:
        """What is wrong with the entered values; needs neither geometry nor mesh."""
        try:
            self.solver_values()
        except StudyError as exc:
            return f"{self.name()}: {str(exc).removeprefix(f'{self.name()}: ')}"
        return None

    # -- record for the solvers ----------------------------------------------------------
    def record_head(self, kind: str, mesh: Any) -> dict[str, Any]:
        """Type, name and mesh of the record, with the coordinate system and the steps that were chosen."""
        record = {"type": kind, "name": self.name(), "mesh": mesh}
        for name in ("csys_name", "step_name"):
            if value := str(self.get_property(name) or "").strip():
                record[name] = value
        return record

    def selected(self, selection_payload: Any) -> dict[str, Any]:
        """The selected entities, or the expression that the solver finds the nodes with."""
        if self.selection.is_condition():
            return {"condition": str(self.selection.get_property("condition") or ""), "geometries": []}
        entities = geometries_of(selection_payload)
        if not entities:
            raise StudyError(f"{self.name()}: the selection is empty.")
        return {"geometries": entities, "selection_entity_type": self.selection.entity()}


def geometries_of(selection_payload: Any) -> list[Any]:
    """The CAD entities or mesh selections of a resolved selection."""
    value = selection_payload.vals() if hasattr(selection_payload, "vals") else selection_payload
    return normalize_geometries(value)


# -- directions that are turned against the global axes ------------------------------------
def declare_vector_frame(block: SettingsBlock) -> None:
    block.create_property("vector_frame", "Global", widget_type="combo", items=["Global", "Rotated Cartesian"])
    for axis in "xyz":
        block.create_property(f"vector_angle_{axis}", 0.0, widget_type="float")


def vector_rotation(block: SettingsBlock) -> np.ndarray:
    """The rotation of the entered directions; the unit matrix for the global axes."""
    from scipy.spatial.transform import Rotation

    if block.get_property("vector_frame") != "Rotated Cartesian":
        return np.eye(3)
    angles = [require_number(block.get_property(f"vector_angle_{axis}"), f"Rotation about {axis.upper()}")
              for axis in "xyz"]
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
