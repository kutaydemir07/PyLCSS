# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check units and convert values between them.

``-`` stands for a plain number. A ratio such as ``%`` or ``mm/m`` is converted to and
from it; beside any other unit the number is passed on as it is, and validation warns.

Hertz and rpm count cycles, while rad/s measures an angle: 1 Hz = 60 rpm =
2 pi rad/s. Pint reads Hz as a plain ``1/s`` and a radian as 1, so conversions
between the two families need the extra 2 pi.

``1/s`` on its own does not say what it counts. It means cycles per second next
to Hz or rpm (1 1/s = 1 Hz = 60 rpm) and radians per second next to rad/s or
deg/s. :func:`conversion_assumption` words this for the user.
"""

import math
import re
from typing import Any

import pint


class UnitError(ValueError):
    """Raised when a unit is invalid or two units are incompatible."""


_UNSPECIFIED_UNITS = {"", "-", None}
_REVOLUTION_UNITS = ("turn", "revolutions_per_minute", "revolutions_per_second")
_CURRENCIES = {"EUR": "\u20ac", "USD": "$", "GBP": "\u00a3", "TRY": "\u20ba", "CHF": "", "JPY": "", "CNY": ""}


def _registry() -> pint.UnitRegistry:
    """Pint's units, and those that engineers write but Pint reads as something else.

    ``Nm`` is a yarn count in Pint and ``Nmm`` nothing at all. Currencies are not
    convertible into each other, because exchange rates change.
    """
    registry = pint.UnitRegistry(on_redefinition="ignore", preprocessors=[_spell_out_currencies])
    registry.define("newton_meter = newton * meter = Nm")
    registry.define("newton_millimeter = newton * millimeter = Nmm")
    registry.define("@alias turn = rev")
    for currency in _CURRENCIES:
        registry.define(f"{currency} = [{currency}]")
    return registry


def _spell_out_currencies(unit: str) -> str:
    for currency, sign in _CURRENCIES.items():
        if sign:
            unit = unit.replace(sign, currency)
    return unit


UNIT_REGISTRY = _registry()


def is_specified_unit(unit: str | None) -> bool:
    """Return whether *unit* describes a real unit rather than a placeholder."""

    return unit not in _UNSPECIFIED_UNITS


def check_unit(unit: str) -> None:
    """Raise :class:`UnitError` if a unit is not known."""

    if is_specified_unit(unit):
        try:
            UNIT_REGISTRY.Quantity(1, unit)
        except Exception as exc:
            raise UnitError(f"The unit {unit!r} is not known.{_spelling_hint(unit)}") from exc


def _spelling_hint(unit: str) -> str:
    if "," in unit:
        return " Use a decimal point."
    return " Write it like N*m, m/s^2 or kg/m^3." if re.search(r"[^\W\d]", unit) else ""


def units_compatible(first: str, second: str) -> bool:
    """Return whether two specified unit expressions have equal dimensionality."""

    if not is_specified_unit(first) or not is_specified_unit(second):
        return True
    check_unit(first)
    check_unit(second)
    return (
        UNIT_REGISTRY.Quantity(1, first).dimensionality
        == UNIT_REGISTRY.Quantity(1, second).dimensionality
    )


def mismatch(first: str, second: str) -> str:
    """Say that two units measure different things, and why that may be a surprise."""

    text = f"The units {first!r} and {second!r} do not fit together."
    names = {name for unit in (first, second) for name in _unit_exponents(unit)}
    if "coulomb" in names and "kelvin" in _base_exponents(first) | _base_exponents(second):
        text += " C is the coulomb. Write degC for degrees Celsius."
    if "gram" in names and {(1, -2)} & {_acceleration(unit) for unit in (first, second)}:
        text += " g is the gram. Write g_0 for the gravitational acceleration."
    return text


def _acceleration(unit: str) -> tuple[int | float, int | float]:
    exponents = _base_exponents(unit)
    return exponents.get("meter", 0), exponents.get("second", 0)


def is_ratio(unit: str | None) -> bool:
    """Return whether a unit is a pure ratio such as ``%``, ppm or mm/m."""

    return is_specified_unit(unit) and not _base_exponents(unit)


def conversion_parameters(source: str, target: str) -> tuple[float, float]:
    """Return ``scale, offset`` for ``target = source * scale + offset``."""

    if source == target:
        return 1.0, 0.0
    if not is_specified_unit(source) and is_ratio(target):
        source = "dimensionless"
    if not is_specified_unit(target) and is_ratio(source):
        target = "dimensionless"
    if not is_specified_unit(source) or not is_specified_unit(target):
        return 1.0, 0.0
    if not units_compatible(source, target):
        raise UnitError(mismatch(source, target))

    try:
        zero, one, two = (
            UNIT_REGISTRY.Quantity(value, source).to(target).magnitude for value in (0, 1, 2)
        )
    except Exception as exc:
        raise UnitError(f"{source!r} cannot be converted to {target!r}.") from exc
    if not math.isclose(two - one, one - zero, rel_tol=1e-9):
        raise UnitError(
            f"{source!r} cannot be converted to {target!r}, because one of them is logarithmic. "
            "Convert it in a function."
        )
    scale = float(one - zero) * math.tau ** _cycles_to_radians(source, target)
    return scale, float(zero)


def conversion_assumption(source: str, target: str) -> str | None:
    """Explain how a unit with two meanings is read, if it matters for this conversion."""

    if not is_specified_unit(source) or not is_specified_unit(target):
        return None
    if _uses_short_ton(source) != _uses_short_ton(target):
        return "'ton' is read as the US ton of 907.2 kg. Write t for 1000 kg"
    for plain, other in ((source, target), (target, source)):
        if not _is_plain_rate(plain):
            continue
        if _hertz_exponent(other) or _counts_revolutions(other):
            return f"{plain!r} is read as cycles per time (1/s = 1 Hz = 60 rpm). Use Hz, rpm or rad/s"
        if _radian_exponent(other):
            return f"{plain!r} is read as radians per time (1/s = 1 rad/s). Use Hz, rpm or rad/s"
    return None


def convert_value(value: Any, source: str, target: str) -> Any:
    """Convert a scalar or NumPy-compatible value between units."""

    scale, offset = conversion_parameters(source, target)
    return value * scale + offset


def conversion_expression(expression: str, source: str, target: str) -> str:
    """Apply the same unit conversion to a generated Python expression."""

    scale, offset = conversion_parameters(source, target)
    if offset:
        return f"(({expression}) * {scale!r} + {offset!r})"
    if scale != 1:
        return f"(({expression}) * {scale!r})"
    return expression


def _cycles_to_radians(source: str, target: str) -> int:
    """Return how many cycles of ``source`` become radians in ``target``.

    Radians must balance on both sides. A difference that hertz can supply is
    one that Pint has missed; any other difference (torque in N m to energy in
    J, for example) is ordinary use of the radian as 1.
    """

    source_cycles = _hertz_exponent(source)
    target_cycles = _hertz_exponent(target)
    if _is_plain_rate(source) and _counts_revolutions(target):
        source_cycles = 1
    if _is_plain_rate(target) and _counts_revolutions(source):
        target_cycles = 1
    missing = _radian_exponent(target) - _radian_exponent(source)
    lowest = min(source_cycles, 0) - max(target_cycles, 0)
    highest = max(source_cycles, 0) - min(target_cycles, 0)
    return missing if lowest <= missing <= highest else 0


def _unit_exponents(unit: str) -> dict[str, int | float]:
    return dict(UNIT_REGISTRY.Quantity(1, unit).unit_items())


def _base_exponents(unit: str) -> dict[str, int | float]:
    return dict(UNIT_REGISTRY.Quantity(1, unit).to_base_units().unit_items())


def _hertz_exponent(unit: str) -> int | float:
    # Names carry their prefix, for example "kilohertz".
    return sum(
        exponent
        for name, exponent in _unit_exponents(unit).items()
        if name.endswith("hertz")
    )


def _radian_exponent(unit: str) -> int | float:
    return _base_exponents(unit).get("radian", 0)


def _counts_revolutions(unit: str) -> bool:
    return any(name.endswith(_REVOLUTION_UNITS) for name in _unit_exponents(unit))


def _uses_short_ton(unit: str) -> bool:
    # Prefixes and "ton_force" keep the name, "metric_ton" is the ton of 1000 kg.
    return any(name.endswith("ton") and not name.endswith("metric_ton") and "newton" not in name
               for name in _unit_exponents(unit))


def _is_plain_rate(unit: str) -> bool:
    """Return whether ``unit`` is only a reciprocal time such as ``1/min``."""

    return not _hertz_exponent(unit) and _base_exponents(unit) == {"second": -1}


# Units of the study settings that ``cad.*`` accepts in ``_settings``.
STUDY_SETTING_UNITS = {
    **dict.fromkeys(
        (
            "length_x",
            "width_y",
            "height_z",
            "diameter",
            "length",
            "tube_width",
            "tube_height",
            "wall_thickness",
            "corner_radius",
            "element_size",
            "shell_thickness",
            "displacement_x",
            "displacement_y",
            "displacement_z",
            "voxel_size",
            "topology_minimum_solid_size_mm",
            "infill_cell_size_mm",
            "infill_skin_thickness_mm",
        ),
        "mm",
    ),
    **dict.fromkeys(
        ("youngs_modulus", "yield_strength", "tensile_strength", "tangent_modulus", "pressure"), "MPa"
    ),
    **dict.fromkeys(("force_x", "force_y", "force_z"), "N"),
    **dict.fromkeys(("velocity_x", "velocity_y", "velocity_z"), "m/s"),
    **dict.fromkeys(("end_time", "mass_scaling_target_dt"), "ms"),
    "density": "t/mm**3",
    "gravity_accel": "mm/s**2",
    "impactor_mass_kg": "kg",
}

# Some settings of a CFD study have the name of another setting, but not its unit.
_FLOW_SETTING_UNITS = {
    **dict.fromkeys(("velocity", "velocity_x", "velocity_y", "velocity_z", "wall_velocity_x", "wall_velocity_y",
                     "wall_velocity_z", "stream_speed", "stream_x", "stream_y", "stream_z"), "m/s"),
    **dict.fromkeys(("temperature", "fluid_temperature", "wall_temperature", "outside_temperature"), "degC"),
    **dict.fromkeys(("roughness", "ground_clearance", "cell_size", "wall_cell_size"), "mm"),
    "volume_flow": "m**3/h",
    "mass_flow": "kg/s",
    "pressure": "Pa",
    "rotation_speed": "rpm",
    "heat_flux": "W/m**2",
    "heat_power": "W",
    "heat_transfer": "W/(m**2*K)",
    "density": "kg/m**3",
    "viscosity": "mPa*s",
    "heat_capacity": "J/(kg*K)",
    "conductivity": "W/(m*K)",
    "expansion": "1/K",
    "end_time": "s",
}
_BOUNDARY_VALUE_UNITS = {  # of the values that a CFD study gives for a boundary condition
    "Mass flow": "kg/s", "Mean pressure": "Pa", "Mean temperature": "degC", "Heat into the fluid": "W",
    "Mean wall temperature": "degC", "Torque": "N*m", "Force X": "N", "Force Y": "N", "Force Z": "N",
}


def study_setting_unit(analysis: str, key: str) -> str | None:
    """The unit of ``item::setting`` in a study that ``cad.<analysis>`` runs."""
    units = _FLOW_SETTING_UNITS if analysis == "cfd" and not key.startswith("geometry:") else STUDY_SETTING_UNITS
    return units.get(key.rpartition("::")[2])


def study_result_unit(result: str) -> str | None:
    """The unit of a result, also of ``values['Mean pressure, Inlet']``."""
    if result.startswith("values["):
        return _BOUNDARY_VALUE_UNITS.get(result[len("values["):].strip("'\"").partition(",")[0])
    return STUDY_RESULT_UNITS.get(result)


# Units of the results of ``cad.fea``, ``cad.impact``, ``cad.topopt``, ``cad.lattice`` and ``cad.cfd``.
STUDY_RESULT_UNITS = {
    "max_stress": "MPa",
    "peak_disp": "mm",
    "mass": "t",
    "volume": "mm**3",
    "total_volume": "mm**3",
    "compliance": "N*mm",
    "strain_energy": "N*mm",
    "reaction_magnitude": "N",
    "absorbed_energy": "N*mm",
    "absorbed_energy_kj": "kJ",
    "peak_force": "kN",
    "mean_force": "kN",
    "specific_energy_absorption": "kJ/kg",
    "crush_distance": "mm",
    "delta_v": "m/s",
    "peak_acceleration_g": "g_0",
    "frequencies[0]": "Hz",
    "max_temperature": "degC",
    "min_temperature": "degC",
    "member_thickness": "mm",
    "min_member_thickness": "mm",
    "surface_area": "mm**2",
    "pore_diameter": "mm",
    "hydraulic_diameter": "mm",
    "pressure_loss": "Pa",
    "min_pressure": "Pa",
    "max_velocity": "m/s",
    "mass_flow": "kg/s",
    "heat": "W",
    "drag": "N",
    "lift": "N",
    "side_force": "N",
}


__all__ = [
    "STUDY_RESULT_UNITS",
    "UNIT_REGISTRY",
    "UnitError",
    "check_unit",
    "conversion_assumption",
    "conversion_parameters",
    "conversion_expression",
    "convert_value",
    "is_ratio",
    "is_specified_unit",
    "mismatch",
    "study_result_unit",
    "study_setting_unit",
    "units_compatible",
]
