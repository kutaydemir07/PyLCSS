# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Boundary conditions of a flow: where fluid enters and leaves, and what the walls do."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..settings import StudyError
from .base import ConditionSettings

INLET, OUTLET, OPENING, WALL, SYMMETRY = "Inlet", "Outlet", "Opening", "Wall", "Symmetry"
FLOW_BOUNDARY_TYPES = (INLET, OUTLET, OPENING, WALL, SYMMETRY)
# How the flow through an inlet or outlet is given. An older name must stay readable in study files.
INLET_BY = ("Velocity", "Velocity components", "Volume flow", "Mass flow", "Total pressure")
OUTLET_BY = ("Static pressure", "Volume flow", "Mass flow")
WALL_MOTIONS = ("Stationary", "Moving", "Rotating", "Frictionless")
WALL_HEAT = ("Insulated", "Temperature", "Heat flux", "Heat power", "Convection")
_PER_HOUR = 1.0 / 3600.0
_RPM = np.pi / 30.0


class FlowBoundarySettings(ConditionSettings):
    KIND = "flow boundary"
    TITLE = "Boundary condition"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("boundary_type", INLET, widget_type="combo", items=FLOW_BOUNDARY_TYPES)
        # Inlet
        self.create_property("inlet_by", "Velocity", widget_type="combo", items=INLET_BY)
        self.create_property("velocity", 1.0, widget_type="float")
        for axis in "xyz":
            self.create_property(f"velocity_{axis}", 0.0, widget_type="float")
        self.create_property("developed", False, widget_type="bool")
        # Inlet and outlet
        self.create_property("volume_flow", 1.0, widget_type="float")  # m³/h
        self.create_property("mass_flow", 0.1, widget_type="float")  # kg/s
        self.create_property("pressure", 0.0, widget_type="float")  # Pa above the surroundings
        self.create_property("outlet_by", "Static pressure", widget_type="combo", items=OUTLET_BY)
        # Entering fluid
        self.create_property("fluid_temperature", 20.0, widget_type="float")
        self.create_property("turbulence_intensity", 5.0, widget_type="float")
        self.create_property("turbulence_length", 0.0, widget_type="float")  # mm; 0 follows from the opening
        # Wall
        self.create_property("motion", "Stationary", widget_type="combo", items=WALL_MOTIONS)
        for axis in "xyz":
            self.create_property(f"wall_velocity_{axis}", 0.0, widget_type="float")
        self.create_property("rotation_speed", 1000.0, widget_type="float")  # 1/min
        self.create_property("rotation_axis", "Z", widget_type="combo", items=("X", "Y", "Z"))
        for axis in "xyz":
            self.create_property(f"axis_point_{axis}", 0.0, widget_type="float")
        self.create_property("roughness", 0.0, widget_type="float")  # mm
        self.create_property("heat", "Insulated", widget_type="combo", items=WALL_HEAT)
        self.create_property("wall_temperature", 50.0, widget_type="float")
        self.create_property("heat_flux", 1000.0, widget_type="float")  # W/m²
        self.create_property("heat_power", 10.0, widget_type="float")  # W
        self.create_property("heat_transfer", 10.0, widget_type="float")  # W/(m²·K)
        self.create_property("outside_temperature", 20.0, widget_type="float")

    def type_name(self) -> str:
        return str(self.get_property("boundary_type"))

    @property
    def is_open(self) -> bool:
        """Whether fluid passes through it."""
        return self.type_name() in {INLET, OUTLET, OPENING}

    @property
    def sets_pressure(self) -> bool:
        kind = self.type_name()
        return kind == OPENING or (kind == INLET and self.get_property("inlet_by") == "Total pressure") or (
            kind == OUTLET and self.get_property("outlet_by") == "Static pressure")

    def uses_number(self, name: str, *, heat: bool) -> bool:
        """Whether a number has an effect with the present choices; *heat*: the study has heat transfer."""
        kind, get = self.type_name(), self.get_property
        by = get("inlet_by") if kind == INLET else get("outlet_by") if kind == OUTLET else ""
        if name.startswith("velocity_"):
            return by == "Velocity components"
        if name.startswith("wall_velocity_"):
            return kind == WALL and get("motion") == "Moving"
        return {
            "velocity": kind == INLET and by == "Velocity", "volume_flow": by == "Volume flow", "mass_flow": by == "Mass flow",
            "pressure": self.sets_pressure, "fluid_temperature": heat and self.is_open,
            "rotation_speed": kind == WALL and get("motion") == "Rotating",
            "roughness": kind == WALL and get("motion") != "Frictionless",
            "wall_temperature": heat and kind == WALL and get("heat") == "Temperature",
            "heat_flux": heat and kind == WALL and get("heat") == "Heat flux",
            "heat_power": heat and kind == WALL and get("heat") == "Heat power",
            "heat_transfer": heat and kind == WALL and get("heat") == "Convection",
            "outside_temperature": heat and kind == WALL and get("heat") == "Convection",
        }.get(name, False)

    def solver_values(self, faces: list[Any] | None = None, *, heat: bool = False) -> dict[str, Any]:
        """The values in SI units, for :class:`pylcss.cae.solver_backends.openfoam.case.Boundary`."""
        kind = self.type_name()
        if kind == SYMMETRY:
            return {"kind": "symmetry"}
        if kind == WALL:
            return self._wall(heat)
        values: dict[str, Any] = {"kind": kind.lower(), "by": "pressure", "pressure": 0.0}
        if kind == INLET:
            values.update(self._inlet())
        elif kind == OPENING or self.get_property("outlet_by") == "Static pressure":
            values["pressure"] = self.number("pressure", "Pressure")
        else:
            values.update(self._flow(str(self.get_property("outlet_by"))))
        if heat:
            values["kelvin"] = self._kelvin("fluid_temperature", "Fluid temperature")
        values["intensity"] = 0.01 * self.number("turbulence_intensity", "Turbulence intensity", minimum=0.0)
        values["eddy_length"] = 1e-3 * self.number("turbulence_length", "Turbulence length", minimum=0.0)
        return values

    def _kelvin(self, name: str, label: str) -> float:
        celsius = self.number(name, label)
        if celsius <= -273.15:
            raise StudyError(f"{label} is below absolute zero.")
        return celsius + 273.15

    def _flow(self, given: str) -> dict[str, Any]:
        if given == "Volume flow":
            return {"by": "volume", "flow": self.number("volume_flow", "Volume flow", positive=True) * _PER_HOUR}
        return {"by": "mass", "flow": self.number("mass_flow", "Mass flow", positive=True)}

    def _inlet(self) -> dict[str, Any]:
        given = str(self.get_property("inlet_by"))
        if given == "Velocity":
            return {"by": "velocity", "speed": self.number("velocity", "Velocity", positive=True)}
        if given == "Velocity components":
            vector = self.nonzero_vector("velocity", "Velocity")
            return {"by": "vector", "vector": tuple(float(part) for part in vector),
                    "speed": float(np.linalg.norm(vector))}
        if given == "Total pressure":
            return {"by": "total pressure", "pressure": self.number("pressure", "Pressure")}
        return self._flow(given)

    def _wall(self, heat: bool) -> dict[str, Any]:
        motion = str(self.get_property("motion"))
        values: dict[str, Any] = {"kind": "wall", "motion": {
            "Stationary": "fixed", "Moving": "moving", "Rotating": "rotating", "Frictionless": "slip"}[motion]}
        if motion == "Moving":
            values["vector"] = tuple(float(part) for part in self.nonzero_vector("wall_velocity", "Velocity"))
        elif motion == "Rotating":
            values["omega"] = self.number("rotation_speed", "Rotation speed") * _RPM
            values["axis"] = tuple(float(axis == self.get_property("rotation_axis")) for axis in "XYZ")
            values["origin"] = tuple(1e-3 * float(part) for part in self.vector("axis_point", "Point on the axis"))
        if motion != "Frictionless":
            values["roughness"] = 1e-3 * self.number("roughness", "Roughness", minimum=0.0)
        if heat:
            values.update(self._wall_heat())
        return values

    def _wall_heat(self) -> dict[str, Any]:
        given = str(self.get_property("heat"))
        if given == "Temperature":
            return {"heat": "temperature", "kelvin": self._kelvin("wall_temperature", "Temperature")}
        if given == "Heat flux":
            return {"heat": "flux", "heat_value": self.number("heat_flux", "Heat flux")}
        if given == "Heat power":
            return {"heat": "power", "heat_value": self.number("heat_power", "Heat power")}
        if given == "Convection":
            return {"heat": "convection",
                    "heat_value": self.number("heat_transfer", "Heat transfer coefficient", positive=True),
                    "kelvin": self._kelvin("outside_temperature", "Outside temperature")}
        return {"heat": "adiabatic"}
