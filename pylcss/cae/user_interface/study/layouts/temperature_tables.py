# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Tables that replace a constant material value by values at several temperatures."""

from __future__ import annotations

from pylcss.cae.studies.materials import directional_temperature_table, temperature_table
from pylcss.cae.studies.settings import StudyError
from pylcss.translation import mid_sentence, tr

from ..curve_table import CurveTable
from ..forms import Field
from .rules import Rule

#: The constant value that a table replaces and what turns it into the unit of the table.
_CONSTANTS = {
    "youngs_modulus_table": ("youngs_modulus", 1.0), "poissons_ratio_table": ("poissons_ratio", 1.0),
    "expansion_table": ("thermal_expansion", 1.0), "conductivity_table": ("thermal_conductivity", 1.0),
    "specific_heat_table": ("specific_heat", 1e-6), "density_table": ("density", 1e12),
}


def temperature_table_field(key: str, label: str, unit: str, shown: Rule | None = None, *,
                            positive: bool = False, scale: float = 1.0) -> Field:
    """A (temperature, value) table that replaces a constant material value."""
    constant, factor = _CONSTANTS[key]

    def check(rows: list) -> str | None:
        try:
            table = temperature_table(rows, label, positive=positive)
        except StudyError as exc:
            return str(exc)
        if key == "poissons_ratio_table" and any(not -1.0 < value < 0.5 for value, _temp in table):
            return tr("Every Poisson's ratio must lie between -1 and 0.5.")
        return None

    return Field(
        key, tr("{label} vs temperature", label=label), shown,
        tooltip=tr("Replaces the constant value. Between two temperatures the value is interpolated, "
                   "outside the table it stays constant."),
        wide=True, scale=scale, editor=lambda block, commit: CurveTable(
            block, key, commit, headers=(tr("Temperature (°C)"), f"{label} ({unit})"), check=check, scale=scale,
            start=lambda: _start_rows(float(block.get_property(constant) or 0.0) * factor)),
    )


def _start_rows(*values: float) -> list[list[float]]:
    return [[temperature, *(float(f"{value:.6g}") for value in values)] for temperature in (20.0, 100.0)]


def directional_table_field(key: str, label: str, symbol: str, unit: str, shown: Rule, *,
                            positive: bool = False) -> Field:
    """A (temperature, value 1, value 2, value 3) table along the material axes."""
    def check(rows: list) -> str | None:
        try:
            directional_temperature_table(rows, label, positive=positive)
        except StudyError as exc:
            return str(exc)
        return None

    series = tuple(f"{symbol}{axis}" for axis in "123")
    constant = {"α": "thermal_expansion", "k": "thermal_conductivity"}[symbol]
    return Field(
        key, tr("{label} vs temperature", label=label), shown,
        tooltip=tr("Temperature and {label} in the directions 1, 2 and 3. The table replaces the constant values.",
                   label=mid_sentence(label)),
        wide=True, editor=lambda block, commit: CurveTable(
            block, key, commit, headers=(tr("Temperature (°C)"), *(f"{name} ({unit})" for name in series)),
            series=series, check=check,
            start=lambda: _start_rows(*(block.get_property(f"{constant}_{axis}") for axis in "123"))),
    )
