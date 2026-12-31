# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""One line about each step of a CFD study, for the step list and the buttons of the pages."""

from __future__ import annotations

from typing import Any

from pylcss.cae.studies.cfd import AROUND, CUSTOM_FLUID, STEADY, CFDSettings
from pylcss.cae.studies.conditions import INLET, OPENING, OUTLET, WALL, FlowBoundarySettings
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.translation import tr, tr_n
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed

from .texts import quantity_name, quantity_text

__all__ = ["boundaries_text", "boundary_text", "boundary_value", "fluid_text", "issue_step", "mesh_text", "region_text", "result_text", "solver_text"]

_STEP_OF = {"Geometry": ("part", None), "Flow region": ("region", None), "Fluid": ("fluid", None), "Mesh": ("mesh", None),
            "Solver": ("solver", None), "Boundary conditions": ("boundaries", None)}


def issue_step(study: Any, issue: str) -> tuple | None:
    """The outline key of what *issue* is about."""
    for item in study.boundaries:
        if issue.startswith(f"{item.name()}:"):
            return "boundary", item
    step = _STEP_OF.get(issue.split(":")[0])
    if step == ("part", None):
        return ("part", study.part()) if study.parts else ("parts", None)
    return step


def region_text(solver: CFDSettings) -> str:
    text = shown_value(solver.get_property("region"))
    if solver.is_external:
        text = tr("Around the part")
        try:
            speed = float((solver.stream() ** 2).sum() ** 0.5)
            text = listed((text, f"{format_number(speed)} m/s"))
        except StudyError:
            pass
    return listed((text, "2D")) if solver.get_property("two_dimensional") else text


def fluid_text(solver: CFDSettings) -> str:
    name = solver.get_property("fluid")
    parts = [tr("Custom fluid") if name == CUSTOM_FLUID else shown_value(name)]
    parts.append(f"{format_number(float(solver.get_property('temperature') or 0.0))} °C")
    if solver.has_heat:
        parts.append(tr("with heat"))
    return listed(parts)


def mesh_text(solver: CFDSettings, cells: int | None) -> str:
    if cells:
        return tr("{count:,} cells", count=cells)
    return shown_value(solver.get_property("fineness"))


def solver_text(solver: CFDSettings) -> str:
    flow = shown_value(solver.get_property("time"))
    return listed((flow, shown_value(solver.get_property("turbulence")))) if solver.get_property("time") == STEADY else (
        listed((flow, f"{format_number(float(solver.get_property('end_time') or 0.0))} s")))


def boundary_text(item: FlowBoundarySettings) -> str:
    """Type and value of a boundary condition, such as "Inlet, 5 m/s"."""
    return listed(part for part in (shown_value(item.type_name()), boundary_value(item)) if part)


def boundary_value(item: FlowBoundarySettings) -> str:
    """What is given at a boundary, such as "5 m/s"."""
    kind, value = item.type_name(), ""

    def number(name: str, unit: str) -> str:
        return f"{format_number(float(item.get_property(name) or 0.0))} {unit}"

    given = item.get_property("inlet_by") if kind == INLET else item.get_property("outlet_by") if kind == OUTLET else ""
    if given == "Velocity":
        value = number("velocity", "m/s")
    elif given == "Velocity components":
        size = sum(float(item.get_property(f"velocity_{axis}") or 0.0) ** 2 for axis in "xyz") ** 0.5
        value = f"{format_number(size)} m/s"
    elif given == "Volume flow":
        value = number("volume_flow", "m³/h")
    elif given == "Mass flow":
        value = number("mass_flow", "kg/s")
    elif kind in {INLET, OUTLET, OPENING}:
        value = number("pressure", "Pa")
    elif kind == WALL:
        motion, heat = item.get_property("motion"), item.get_property("heat")
        value = (number("rotation_speed", tr("rpm")) if motion == "Rotating"
                 else "" if motion == "Stationary" else shown_value(motion).lower())
        if heat != "Insulated":
            names = {"Temperature": ("wall_temperature", "°C"), "Heat flux": ("heat_flux", "W/m²"),
                     "Heat power": ("heat_power", "W"), "Convection": ("outside_temperature", "°C")}
            value = listed(part for part in (value, number(*names[heat])) if part)
    return value


def boundaries_text(study: Any) -> str:
    count = len(study.boundaries)
    if count:
        return tr_n("{count} condition", "{count} conditions", count)
    return tr("All faces are walls") if study.solver.get_property("region") == AROUND else tr("None yet")


def result_text(payload: dict[str, Any]) -> str:
    """The first number of a result that people ask for."""
    rows = {row["key"]: row for row in payload.get("summary") or []}
    for key in ("drag coefficient", "loss"):
        if key in rows:
            return tr("{label}: {value}", label=quantity_name(rows[key]), value=quantity_text(rows[key]))
    row = next((row for row in rows.values() if row["key"].startswith(("torque", "heat", "flow"))), None)
    return tr("{label}: {value}", label=quantity_name(row), value=quantity_text(row)) if row else tr("Finished")
