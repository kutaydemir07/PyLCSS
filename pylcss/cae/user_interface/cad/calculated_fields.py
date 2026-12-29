# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Result fields that the user defines with an expression, such as ``TRESCA / VM``.

A result keeps the expression, not the values, so the field exists at every increment and in every
load case that has the quantities it needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_post import principal_stresses
from pylcss.cae.solver_backends.coordinate_axes import rotate_symmetric_tensor_to_csys
from pylcss.cae.solver_backends.expressions import evaluate_expression, expression_names
from pylcss.translation import N_

__all__ = [
    "AXES", "QUANTITIES", "CalculatedField", "calculated_field", "calculated_values", "check_expression",
    "available_quantities", "missing_quantities", "uses_cylinder",
]

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}

_TENSOR = ("xx", "yy", "zz", "xy", "yz", "zx")
_CYLINDER_STRESS = ("SR", "STHETA", "SZ", "SRT", "STZ", "SZR")

# Group -> name in an expression -> (meaning, field of the result). The position needs no field.
QUANTITIES: dict[str, dict[str, tuple[str, str]]] = {
    N_("Stress (MPa)"): {
        "VM": (N_("Von Mises stress"), "stress"),
        "S1": (N_("Maximum principal stress"), "stress_tensor"),
        "S2": (N_("Middle principal stress"), "stress_tensor"),
        "S3": (N_("Minimum principal stress"), "stress_tensor"),
        "TRESCA": (N_("Tresca stress"), "stress_tensor"),
        "HYDRO": (N_("Mean stress"), "stress_tensor"),
        **{f"S{axes.upper()}": (N_("Stress component"), "stress_tensor") for axes in _TENSOR},
    },
    N_("Stress about a cylinder axis (MPa)"): {
        "SR": (N_("Radial stress"), "stress_tensor"),
        "STHETA": (N_("Hoop stress"), "stress_tensor"),
        "SZ": (N_("Axial stress"), "stress_tensor"),
        "SRT": (N_("Shear stress, radial and hoop"), "stress_tensor"),
        "STZ": (N_("Shear stress, hoop and axial"), "stress_tensor"),
        "SZR": (N_("Shear stress, axial and radial"), "stress_tensor"),
    },
    N_("Strain"): {
        "EEQ": (N_("Equivalent strain"), "equiv_strain"),
        "PEEQ": (N_("Equivalent plastic strain"), "plastic_strain"),
        **{f"E{axes.upper()}": (N_("Strain component"), "strain_tensor") for axes in _TENSOR},
    },
    N_("Displacement (mm)"): {
        "UMAG": (N_("Displacement"), "displacement"),
        "UX": (N_("Displacement X"), "displacement"),
        "UY": (N_("Displacement Y"), "displacement"),
        "UZ": (N_("Displacement Z"), "displacement"),
    },
    N_("Heat"): {
        "TEMP": (N_("Temperature (°C)"), "temperature"),
        "HFLMAG": (N_("Heat flux (kW/m²)"), "heat_flux_mag"),
        "HFLX": (N_("Heat flux X (kW/m²)"), "heat_flux"),
        "HFLY": (N_("Heat flux Y (kW/m²)"), "heat_flux"),
        "HFLZ": (N_("Heat flux Z (kW/m²)"), "heat_flux"),
    },
    N_("Contact"): {
        "CPRESS": (N_("Contact pressure (MPa)"), "contact_pressure_mpa"),
        "CSHEAR": (N_("Contact shear stress (MPa)"), "contact_shear_mpa"),
        "CSLIP": (N_("Contact slip (mm)"), "contact_slip_mm"),
    },
    N_("Position (mm)"): {
        "x": ("X", ""), "y": ("Y", ""), "z": ("Z", ""),
        "r": (N_("Distance from the cylinder axis"), ""),
        "theta": (N_("Angle about the cylinder axis (rad)"), ""),
    },
}
_FIELDS = {name.lower(): (name, field) for group in QUANTITIES.values() for name, (_meaning, field) in group.items()}


class CalculatedField(NamedTuple):
    """An expression, and the axis of its cylindrical quantities."""

    expression: str
    axis: str = "Z"
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _used(expression: str) -> dict[str, str]:
    """Names of the quantities in an expression, and the fields of the result they come from."""
    names = {name.lower() for name in expression_names(expression)}
    return dict(_FIELDS[name] for name in sorted(names) if name in _FIELDS)


def _has(data: Mapping[str, Any], field: str) -> bool:
    return not field or (data.get(field) is not None and np.size(data[field]) > 0)


def available_quantities(data: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Group -> name -> meaning of the quantities that a result has."""
    groups = {title: {name: meaning for name, (meaning, field) in group.items() if _has(data, field)}
              for title, group in QUANTITIES.items()}
    return {title: group for title, group in groups.items() if group}


def missing_quantities(data: Mapping[str, Any], field: CalculatedField) -> list[str]:
    """The quantities of the expression that a result does not have."""
    return [name for name, source in _used(field.expression).items() if not _has(data, source)]


def uses_cylinder(expression: str) -> bool:
    try:
        return bool({"r", "theta", *_CYLINDER_STRESS} & set(_used(expression)))
    except SolverBackendError:
        return False


def _quantities(data: Mapping[str, Any], field: CalculatedField, places: np.ndarray) -> dict[str, np.ndarray]:
    """The nodal values of the quantities that the expression uses."""
    used, count = _used(field.expression), len(places)
    values = dict(zip("xyz", places.T))
    if uses_cylinder(field.expression):
        first, second = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[field.axis]
        beside = places - np.asarray(field.point, dtype=float)
        values["r"] = np.hypot(beside[:, first], beside[:, second])
        values["theta"] = np.arctan2(beside[:, second], beside[:, first])
    if "stress_tensor" in used.values():
        stress = np.asarray(data["stress_tensor"], dtype=float)[:count, :6]
        largest, middle, smallest = principal_stresses(stress)
        values |= {"S1": largest, "S2": middle, "S3": smallest, "TRESCA": largest - smallest,
                   "HYDRO": stress[:, :3].mean(axis=1)}
        values |= {f"S{axes.upper()}": stress[:, column] for column, axes in enumerate(_TENSOR)}
        if set(_CYLINDER_STRESS) & set(used):
            around = rotate_symmetric_tensor_to_csys(
                stress, {"type": "Cylindrical", "origin": field.point, "axis": AXES[field.axis]}, places)
            values |= dict(zip(_CYLINDER_STRESS, around.T))
    if "strain_tensor" in used.values():
        strain = np.asarray(data["strain_tensor"], dtype=float)[:count, :6]
        values |= {f"E{axes.upper()}": strain[:, column] for column, axes in enumerate(_TENSOR)}
    if "displacement" in used.values():
        movement = np.asarray(data["displacement"], dtype=float).reshape(-1, 3)[:count]
        values |= {"UX": movement[:, 0], "UY": movement[:, 1], "UZ": movement[:, 2],
                   "UMAG": np.linalg.norm(movement, axis=1)}
    if "heat_flux" in used.values():
        values |= dict(zip(("HFLX", "HFLY", "HFLZ"), np.asarray(data["heat_flux"], dtype=float)[:count, :3].T))
    for name, source in used.items():
        if source and name not in values:
            values[name] = np.asarray(data[source], dtype=float).reshape(-1)[:count]
    return values


def calculated_values(data: Mapping[str, Any], field: CalculatedField) -> np.ndarray:
    """The field at the nodes. Where it has no value, such as 1 / 0, it is not a number."""
    if missing := missing_quantities(data, field):
        raise SolverBackendError(f"This result has no {', '.join(missing)}.")
    places = np.asarray(data["mesh"].p, dtype=float).T
    values = _quantities(data, field, places)
    values |= {name.lower(): array for name, array in values.items()} | {
        name.upper(): array for name, array in values.items()}
    with np.errstate(all="ignore"):
        found = np.asarray(evaluate_expression(field.expression, values), dtype=float)
    return np.where(np.isfinite(found), found, np.nan) * np.ones(len(places))


def check_expression(data: Mapping[str, Any], field: CalculatedField) -> None:
    """Raise with the reason if the field cannot be shown."""
    if not np.isfinite(calculated_values(data, field)).any():
        raise SolverBackendError("The expression has no value at any node.")


def calculated_field(data: Mapping[str, Any], name: str) -> CalculatedField | None:
    """A calculated field of a result, None if it lacks a quantity of the expression."""
    stored = (data.get("calculated_fields") or {}).get(name)
    if stored is None:
        return None
    field = CalculatedField(str(stored[0]), str(stored[1]), tuple(stored[2]))
    return None if missing_quantities(data, field) else field
