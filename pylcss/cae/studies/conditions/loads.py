# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Loads: forces, pressures, accelerations and heat."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..settings import StudyError
from .base import (
    AXIS_DIRECTIONS,
    ConditionSettings,
    declare_vector_frame,
    vector_rotation,
)

# The loads and their names in the records for the solvers.
LOAD_KINDS = {
    "Force": "force",
    "Pressure": "pressure",
    "Hydrostatic Pressure": "hydrostatic_pressure",
    "Variable Pressure": "variable_pressure",
    "Mapped Pressure": "mapped_pressure",
    "Shell Edge Load": "shell_edge_load",
    "Moment": "moment",
    "Bearing Load": "bearing_load",
    "Gravity": "gravity",
    "Rotational Velocity": "rotational_velocity",
    "Body Force": "body_force",
    "Bolt Pre-Tension": "bolt_pretension",
    "Body Temperature": "body_temperature",
    "Heat Flux": "heat_flux",
    "Concentrated Heat Flux": "concentrated_heat_flux",
    "Body Heat Generation": "heat_generation",
    "Convection": "convection",
    "Radiation": "radiation",
}
LOAD_TYPES = tuple(LOAD_KINDS)
FACE_ONLY_LOAD_TYPES = frozenset({
    "Pressure",
    "Hydrostatic Pressure",
    "Variable Pressure",
    "Mapped Pressure",
    "Bearing Load",
    "Moment",
    "Heat Flux",
    "Convection",
    "Radiation",
})
# Body loads act on the whole part and need no selection.
BODY_LOAD_TYPES = frozenset({
    "Gravity",
    "Rotational Velocity",
    "Body Force",
    "Body Temperature",
    "Body Heat Generation",
})
# These can act on one part of an assembly. Gravity and a rotation always act on all of it.
_ONE_PART_LOAD_TYPES = BODY_LOAD_TYPES - {"Gravity", "Rotational Velocity"}
_GRAVITY_DIRECTIONS = ("-Y", "-Z", "-X", "+Y", "+Z", "+X")
# A force given by magnitude points along an axis or along the face normal.
FORCE_DIRECTIONS = (*_GRAVITY_DIRECTIONS, "Normal to Face (Inward)", "Normal to Face (Outward)")
# The value of each heat load and what a file without it means.
_HEAT_VALUES = {
    "Heat Flux": ("heat_flux_w_mm2", 0.01),
    "Concentrated Heat Flux": ("heat_power_w", 10.0),
    "Body Heat Generation": ("heat_generation_w_mm3", 0.001),
    "Convection": ("film_coefficient", 1.0e-5),
}


class LoadSettings(ConditionSettings):
    KIND = "load"
    TITLE = "Load"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("load_type", "Force", widget_type="combo", items=LOAD_TYPES)
        self.create_property("force_definition", "Components", widget_type="combo", 
                             items=["Components", "Magnitude and Direction"])
        self.create_property("force_x", 0.0, widget_type="float")
        self.create_property("force_y", -1000.0, widget_type="float")
        self.create_property("force_z", 0.0, widget_type="float")
        self.create_property("force_magnitude", 1000.0, widget_type="float")
        self.create_property("force_direction", "-Y", widget_type="combo", items=FORCE_DIRECTIONS)
        self.create_property("moment_x", 0.0, widget_type="float")
        self.create_property("moment_y", 0.0, widget_type="float")
        self.create_property("moment_z", 10000.0, widget_type="float")
        # Deformable spreads the moment over the face, which stays free to
        # deform; Rigid ties the face to a rigid body that carries it.
        self.create_property("moment_behavior", "Deformable", widget_type="combo", items=["Deformable", "Rigid"])
        self.create_property("rotational_speed_rpm", 3000.0, widget_type="float")
        self.create_property("rotation_axis", "Z", widget_type="combo", items=["Z", "Y", "X"])
        for axis in "xyz":
            self.create_property(f"rotation_origin_{axis}", 0.0, widget_type="float")
        declare_vector_frame(self)
        self.create_property("pressure", 1.0, widget_type="float")
        self.create_property("direction", "Inward", widget_type="combo", items=["Inward", "Outward"])
        # Hydrostatic pressure: p(x) = rho_fluid * g * max(0, (x - p0) . d_hat)
        self.create_property("fluid_density", 1.0e-9, widget_type="float")
        self.create_property("hydrostatic_direction", "-Y", widget_type="combo", items=_GRAVITY_DIRECTIONS)
        for axis in "xyz":
            self.create_property(f"zero_level_{axis}", 0.0, widget_type="float")
        # Variable pressure expression p(x, y, z)
        self.create_property("pressure_expression", "1.0", widget_type="string")
        # CSV mapped field pressure
        self.create_property("mapped_csv_path", "", widget_type="string")
        self.create_property("mapped_power", 2.0, widget_type="float")
        # Shell edge load (N/mm along edge)
        for axis in "xyz":
            self.create_property(f"edge_load_{axis}", 0.0, widget_type="float")
        # Body force (N/mm³)
        for axis in "xyz":
            self.create_property(f"body_force_{axis}", 0.0, widget_type="float")
        self.create_property("pretension_force", 1000.0, widget_type="float")
        self.create_property("pretension_lock_step", 2, widget_type="int")
        # Thermal loads, in mW, mm and K whatever the names say
        self.create_property("temperature_c", 100.0, widget_type="float")
        self.create_property("heat_flux_w_mm2", 10.0, widget_type="float")
        self.create_property("heat_power_w", 10.0e3, widget_type="float")
        self.create_property("heat_generation_w_mm3", 1.0, widget_type="float")
        self.create_property("film_coefficient", 0.01, widget_type="float")
        self.create_property("sink_temperature_c", 20.0, widget_type="float")
        self.create_property("emissivity", 0.8, widget_type="float")
        self.create_property("ambient_temperature_c", 20.0, widget_type="float")
        # Gravity
        self.create_property("gravity_accel", 9810.0, widget_type="float")
        self.create_property("gravity_direction", "-Y", widget_type="combo", items=_GRAVITY_DIRECTIONS)
        self.create_property("time_curve", [], widget_type="curve")  # (time in the step, factor)
        self.create_property("csys_name", "", widget_type="string")
        self.create_property("step_name", "", widget_type="string")
        self.create_property("phase_deg", 0.0, widget_type="float")

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        name = _HEAT_VALUES.get(self.load_type, ("",))[0]
        if name:
            data["settings"][name] = self.get_property(name)
        return data

    @staticmethod
    def complete_saved(settings: dict[str, Any]) -> dict[str, Any]:
        """Settings of a file with the heat value of older releases, where the file leaves it out."""
        name, value = _HEAT_VALUES.get(str(settings.get("load_type")), ("", 0.0))
        return {name: value, **settings} if name else settings

    @property
    def load_type(self) -> str:
        return str(self.get_property("load_type"))

    @property
    def kind(self) -> str:
        """Its name in the records for the solvers."""
        return LOAD_KINDS.get(self.load_type, self.load_type)

    def type_name(self) -> str:
        return self.load_type

    def needs_selection(self) -> bool:
        return self.load_type not in BODY_LOAD_TYPES

    def can_act_on_one_part(self) -> bool:
        """Whether a load without a selection is limited to the part of its selection, if one is chosen."""
        return self.load_type in _ONE_PART_LOAD_TYPES

    # -- record for the solvers ----------------------------------------------------------
    def payload(
        self, selection_payload: Any, mesh: Any = None, *, entities: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """The record that CalculiX and the topology optimization read.

        *entities* are the kinds that the load can act on, if the elements of the model decide it.
        """
        record = self.record_head(self.kind, mesh)
        if self.needs_selection():
            self._check_selection(entities)
            record.update(self.selected(selection_payload))
        return {**record, **self.solver_values(record.get("geometries"))}

    def _check_selection(self, entities: Sequence[str] | None) -> None:
        kind, by_expression = self.load_type, self.selection.is_condition()
        if kind == "Moment" and by_expression and self.get_property("moment_behavior") == "Rigid":
            raise StudyError(f"{self.name()}: a rigid moment needs CAD faces.")
        if entities is None and kind in FACE_ONLY_LOAD_TYPES:
            entities = ("Face",)
        if entities is not None and not by_expression and self.selection.entity() not in entities:
            raise StudyError(f"{self.name()}: it must act on CAD faces." if "Face" in entities
                             else f"{self.name()}: it must act on CAD edges.")

    def solver_values(self, faces: list[Any] | None = None) -> dict[str, Any]:
        values_of = _VALUES.get(self.load_type)
        if values_of is None:
            raise StudyError(f"Unknown load type {self.load_type!r}.")
        return values_of(self, faces)

    # -- forces and moments --------------------------------------------------------------
    def _force(self, faces: list[Any] | None) -> dict[str, Any]:
        if self.load_type == "Force" and self.get_property("force_definition") == "Magnitude and Direction":
            magnitude = self.number("force_magnitude", "Force magnitude", positive=True)
            return {"vector": (magnitude * self._force_direction(faces)).tolist()}
        return {"vector": (vector_rotation(self) @ self.nonzero_vector("force", "Force")).tolist()}

    def _force_direction(self, faces: list[Any] | None) -> np.ndarray:
        direction = str(self.get_property("force_direction"))
        if direction in AXIS_DIRECTIONS:
            return np.array(AXIS_DIRECTIONS[direction])
        if faces is None:
            return np.zeros(3)  # Known with the faces.
        return self._face_normal(faces) * (-1.0 if "Inward" in direction else 1.0)

    def _face_normal(self, faces: list[Any]) -> np.ndarray:
        """Area-weighted outward normal of the selected faces."""
        total = np.zeros(3)
        area_sum = 0.0
        for face in faces:
            if not hasattr(face, "normalAt"):
                raise StudyError(f"{self.name()}: a force normal to a face needs CAD faces.")
            normal = face.normalAt(face.Center())
            area = float(face.Area())
            total += area * np.array([normal.x, normal.y, normal.z], dtype=float)
            area_sum += area
        length = float(np.linalg.norm(total))
        if area_sum <= 0.0 or length < 0.5 * area_sum:
            raise StudyError(
                f"{self.name()}: the selected faces have no common normal. Pick flat faces "
                "that face the same way, or give the force by components."
            )
        return total / length

    def _moment(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"vector": (vector_rotation(self) @ self.nonzero_vector("moment", "Moment")).tolist(),
                "behavior": self.get_property("moment_behavior")}

    def _edge_load(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"vector": self.nonzero_vector("edge_load", "Edge load").tolist()}

    def _bolt(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"force": self.number("pretension_force", "Pretension force", positive=True),
                "lock_step": int(self.get_property("pretension_lock_step") or 2)}

    # -- pressures: positive into the part -----------------------------------------------
    @property
    def _sign(self) -> float:
        return 1.0 if self.get_property("direction") == "Inward" else -1.0

    def _pressure(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"pressure": self._sign * self.number("pressure", "Pressure", positive=True)}

    def _hydrostatic(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {
            "fluid_density": self.number("fluid_density", "Fluid density", positive=True),
            "gravity_accel": self.number("gravity_accel", "Gravity acceleration", positive=True),
            "gravity_dir": list(AXIS_DIRECTIONS[self.get_property("hydrostatic_direction")]),
            "zero_level": self.vector("zero_level", "Free surface").tolist(),
            "sign": self._sign,
        }

    def _pressure_formula(self, _faces: list[Any] | None) -> dict[str, Any]:
        expression = str(self.get_property("pressure_expression") or "").strip()
        if not expression:
            raise StudyError(f"{self.name()}: enter the pressure as a formula of x, y and z.")
        return {"expression": expression, "sign": self._sign}

    def _pressure_table(self, _faces: list[Any] | None) -> dict[str, Any]:
        path = str(self.get_property("mapped_csv_path") or "").strip()
        if not path:
            raise StudyError(f"{self.name()}: choose the CSV file with the pressures.")
        return {"csv_path": path, "power": self.number("mapped_power", "Exponent", positive=True), "sign": self._sign}

    # -- loads on the whole part ---------------------------------------------------------
    def _gravity(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"accel": self.number("gravity_accel", "Gravity acceleration", positive=True),
                "direction": self.get_property("gravity_direction")}

    def _rotation(self, _faces: list[Any] | None) -> dict[str, Any]:
        speed = self.number("rotational_speed_rpm", "Rotational speed", positive=True)
        return {"rpm": speed, "omega": speed * 2.0 * math.pi / 60.0,
                "axis": list(AXIS_DIRECTIONS[f"+{self.get_property('rotation_axis')}"]),
                "origin": self.vector("rotation_origin", "Axis point").tolist()}

    def _body_force(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"vector": self.nonzero_vector("body_force", "Body force").tolist()}

    def _body_temperature(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"temperature": self.number("temperature_c", "Body temperature")}

    # -- heat ----------------------------------------------------------------------------
    def _heat(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"magnitude": self.number(_HEAT_VALUES[self.load_type][0], "Heat")}

    def _convection(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"film_coefficient": self.number("film_coefficient", "Film coefficient", positive=True),
                "sink_temperature": self.number("sink_temperature_c", "Sink temperature")}

    def _radiation(self, _faces: list[Any] | None) -> dict[str, Any]:
        return {"emissivity": self.number("emissivity", "Emissivity", positive=True),
                "ambient_temperature": self.number("ambient_temperature_c", "Ambient temperature")}


_VALUES: dict[str, Callable[[LoadSettings, list[Any] | None], dict[str, Any]]] = {
    "Force": LoadSettings._force,
    "Bearing Load": LoadSettings._force,
    "Moment": LoadSettings._moment,
    "Shell Edge Load": LoadSettings._edge_load,
    "Bolt Pre-Tension": LoadSettings._bolt,
    "Pressure": LoadSettings._pressure,
    "Hydrostatic Pressure": LoadSettings._hydrostatic,
    "Variable Pressure": LoadSettings._pressure_formula,
    "Mapped Pressure": LoadSettings._pressure_table,
    "Gravity": LoadSettings._gravity,
    "Rotational Velocity": LoadSettings._rotation,
    "Body Force": LoadSettings._body_force,
    "Body Temperature": LoadSettings._body_temperature,
    "Heat Flux": LoadSettings._heat,
    "Concentrated Heat Flux": LoadSettings._heat,
    "Body Heat Generation": LoadSettings._heat,
    "Convection": LoadSettings._convection,
    "Radiation": LoadSettings._radiation,
}
