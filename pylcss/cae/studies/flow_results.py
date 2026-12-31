# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The numbers that a model reads from a CFD study: those of the whole flow and those of each boundary condition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .model import Study

__all__ = ["flow_numbers", "flow_result_names"]

_OF_THE_FLOW = {  # name of the result and key of the monitored value
    "pressure_loss": "loss", "drag": "drag", "lift": "lift", "side_force": "side",
    "drag_coefficient": "drag coefficient", "lift_coefficient": "lift coefficient",
    "side_force_coefficient": "side coefficient",
}
_ALL_OPENINGS = ("Mass flow", "Mean pressure")


def _value_name(title: str, subject: str) -> str:
    return f"{title}, {subject}"


def flow_numbers(payload: dict[str, Any]) -> dict[str, Any]:
    """Every number of the result under a fixed name. ``values`` holds those of the boundary conditions."""
    rows = {row["key"]: row for row in payload["summary"]}
    found: dict[str, Any] = {name: float(rows[key]["value"]) for name, key in _OF_THE_FLOW.items() if key in rows}
    flows = [row["value"] for key, row in rows.items() if key.startswith("flow:")]
    if flows:
        found["mass_flow"] = float(sum(max(value, 0.0) for value in flows))
    heat = [row["value"] for key, row in rows.items() if key.startswith("heat:")]
    if heat:
        found["heat"] = float(sum(heat))
    fields = payload["solution"]["fields"]
    found["max_velocity"] = float(np.linalg.norm(fields["Velocity"], axis=1).max())
    found["min_pressure"] = float(fields["Pressure"].min())
    if payload["heat"]:
        found["max_temperature"] = float(fields["Temperature"].max())
        found["min_temperature"] = float(fields["Temperature"].min())
    values = {_value_name(row["title"], row["subject"]): float(row["value"])
              for row in rows.values() if row["subject"]}
    for subject in {row["subject"] for key, row in rows.items() if key.startswith("force:") and row["subject"]}:
        for axis in "XYZ":  # the result leaves out what is below 1 % of the largest component
            values.setdefault(_value_name(f"Force {axis}", subject), 0.0)
    found["values"] = values
    return found


def flow_result_names(study: Study) -> dict[str, tuple[str, str]]:
    """``{name of the result: (title, boundary condition)}`` of what the conditions of *study* will give."""
    heat, titles = study.solver.has_heat, []
    for item in study.boundaries:
        if not item.is_enabled():
            continue
        if item.is_open:
            titles += [(title, item.name()) for title in (*_ALL_OPENINGS, *(("Mean temperature",) if heat else ()))]
        elif item.type_name() == "Wall":
            if heat:
                titles.append(("Heat into the fluid", item.name()))
                if item.get_property("heat") != "Temperature":
                    titles.append(("Mean wall temperature", item.name()))
            if item.get_property("motion") == "Rotating":
                titles.append(("Torque", item.name()))
            if not study.solver.is_external:
                across = study.solver.flat_axis()
                titles += [(f"Force {axis}", item.name()) for place, axis in enumerate("XYZ") if place != across]
    return {f"values[{_value_name(*title)!r}]": title for title in titles}
