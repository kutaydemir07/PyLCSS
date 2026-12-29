# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Multiply loads by the factor of a load case, or by the share of a body."""

from __future__ import annotations

from typing import Any

import numpy as np

from .settings import StudyError
from .solvers import ROOM_TEMPERATURE_C
from .study_items import LoadCase

# The value of each load record that a factor multiplies. ``sign`` multiplies the pressure that a
# hydrostatic, variable or mapped load finds at each element face.
_SCALED_VALUES = {
    "force": "vector",
    "bearing_load": "vector",
    "moment": "vector",
    "shell_edge_load": "vector",
    "body_force": "vector",
    "pressure": "pressure",
    "hydrostatic_pressure": "sign",
    "variable_pressure": "sign",
    "mapped_pressure": "sign",
    "bolt_pretension": "force",
    "heat_flux": "magnitude",
    "concentrated_heat_flux": "magnitude",
    "heat_generation": "magnitude",
}
_ABSOLUTE_ZERO_C = -273.15


def loads_of_case(case: LoadCase, loads: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The records of the loads that act in *case*, with its factors."""
    return [scale_load(record, case.factor_for(name))
            for name in case.loads if case.applies(name) for record in loads.get(name, ())]


def scale_load(record: dict[str, Any], factor: float) -> dict[str, Any]:
    """The load times *factor*, as a new record. A load with the factor zero has to be left out instead."""
    if abs(factor - 1.0) <= 1e-12:
        return record
    kind = str(record.get("type") or "")
    label = str(record.get("name") or kind or "Load")
    if not np.isfinite(factor):
        raise StudyError(f"{label}: the load case factor must be a finite number.")
    if kind in _SCALED_VALUES:
        if kind == "bolt_pretension" and factor < 0.0:
            raise StudyError(f"{label}: a load case cannot reverse a bolt pretension; use a positive factor.")
        name = _SCALED_VALUES[kind]
        if name == "vector":
            return {**record, name: [float(value) * factor for value in record[name]]}
        return {**record, name: float(record.get(name, 1.0) if name == "sign" else record[name]) * factor}
    if kind == "rotational_velocity":
        return _scale_rotation(record, factor, label)
    if kind == "gravity":
        return _scale_gravity(record, factor)
    if kind == "body_temperature":
        return _scale_temperature(record, factor, label)
    if kind in {"convection", "radiation"}:
        raise StudyError(
            f"{label}: a load case factor has no clear meaning for {kind}, because the heat flow "
            "depends on the surface temperature. Use a factor of 1 (or 0 to leave it out) and "
            "add a second load with other coefficients for another case."
        )
    raise StudyError(f"{label}: a load case factor cannot be applied to a load of type {kind!r}.")


def _scale_rotation(record: dict[str, Any], factor: float, label: str) -> dict[str, Any]:
    """The centrifugal load goes with the speed squared; a factor scales the load."""
    if factor < 0.0:
        raise StudyError(f"{label}: a load case cannot reverse a centrifugal load; use a positive factor.")
    root = factor ** 0.5
    return {**record, "omega": float(record["omega"]) * root, "rpm": float(record.get("rpm") or 0.0) * root}


def _scale_gravity(record: dict[str, Any], factor: float) -> dict[str, Any]:
    acceleration = float(record["accel"]) * factor
    direction = str(record["direction"])
    if acceleration < 0.0:
        direction = ("+" if direction.startswith("-") else "-") + direction.lstrip("+-")
    return {**record, "accel": abs(acceleration), "direction": direction}


def _scale_temperature(record: dict[str, Any], factor: float, label: str) -> dict[str, Any]:
    """The load is the temperature change from the stress-free state."""
    reference = float(record.get("reference_temperature", ROOM_TEMPERATURE_C))
    temperature = reference + factor * (float(record["temperature"]) - reference)
    if temperature <= _ABSOLUTE_ZERO_C:
        raise StudyError(
            f"{label}: the load case factor {factor:g} takes the temperature change from "
            f"{reference:g} °C to {temperature:g} °C, below absolute zero."
        )
    return {**record, "temperature": temperature}
