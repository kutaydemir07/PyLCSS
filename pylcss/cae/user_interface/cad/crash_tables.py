# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Measures, checks, parts and spot welds of a crash result, for the pages, tables and reports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from pylcss.translation import tr, tr_c, tr_message, tr_name

from .result_presentation import metric_value


class Measure(NamedTuple):
    """One number of a crash result."""

    key: str
    title: str
    value: float
    unit: str

    @property
    def text(self) -> str:
        return str(int(self.value)) if self.key in _COUNTS else metric_value(self.value, self.unit)


# Name in the result, title, unit and factor of the shown value
_MEASURES = (
    ("peak_force", tr("Peak crushing force"), "kN", 1.0),
    ("mean_force", tr("Mean crushing force"), "kN", 1.0),
    ("crush_force_efficiency", tr("Crush force efficiency (CFE)"), "%", 100.0),
    ("crush_distance", tr("Crush distance"), "mm", 1.0),
    ("absorbed_energy_kj", tr("Absorbed energy"), "kJ", 1.0),
    ("specific_energy_absorption", tr("Specific energy absorption (SEA)"), "kJ/kg", 1.0),
    ("structural_mass_kg", tr("Mass of the parts"), "kg", 1.0),
    ("peak_acceleration_g", tr("Peak deceleration"), "g", 1.0),
    ("delta_v", tr("Velocity change"), "m/s", 1.0),
    ("contact_duration_ms", tr("Contact duration"), "ms", 1.0),
    ("peak_thinning_percent", tr("Maximum shell thinning"), "%", 1.0),
    ("n_failed", tr("Deleted elements"), "", 1.0),
    ("failed_spot_welds", tr("Broken spot welds"), "", 1.0),
)
_COUNTS = {"n_failed", "failed_spot_welds"}
_OF_THE_IMPACTOR = {"delta_v", "contact_duration_ms"}  # say nothing about a wall that keeps its speed
_STATUS = {"pass": tr("Passed"), "warning": tr("Review"), "fail": tr("Failed")}


def wall_keeps_speed(result: Mapping[str, Any]) -> bool:
    """Whether the wall moved at a prescribed speed, so that the run has no deceleration."""
    return bool(((result.get("histories") or {}).get("measurement") or {}).get("effective_prescribed_wall"))


def crash_measures(result: Mapping[str, Any]) -> list[Measure]:
    """The numbers that the result has; deleted elements and broken welds only if there are any."""
    left_out = _OF_THE_IMPACTOR if wall_keeps_speed(result) else ()
    return [Measure(key, title, factor * float(result[key]), unit)
            for key, title, unit, factor in _MEASURES
            if result.get(key) is not None and key not in left_out and (key not in _COUNTS or result[key])]


def crash_filter(result: Mapping[str, Any], signal: str) -> str:
    """Channel class filter of the "force" or the "acceleration", such as "CFC 600"."""
    processing = (result.get("histories") or {}).get("processing") or {}
    return f"CFC {processing[f'{signal}_filter']['cfc']}" if processing else ""


def crash_status(result: Mapping[str, Any]) -> str:
    """Worst status of the checks: "pass", "warning", "fail", or "" without any."""
    return str((result.get("quality") or {}).get("status") or "")


def status_text(status: str) -> str:
    return _STATUS.get(status, tr("Not evaluated"))


def crash_check_rows(result: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    """Headings and rows of the checks of a run."""
    checks = (result.get("quality") or {}).get("checks") or []
    return [tr_c("heading", "Check"), tr("Value"), tr("Limit"), tr("Result")], [
        [tr_message(check["title"]), tr_message(check["value"]), tr_message(check["limit"]), status_text(check["status"])]
        for check in checks]


def crash_part_rows(result: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    """Headings and rows of the parts of an assembly."""
    return [tr("Part"), tr("Mass"), tr("Absorbed energy"), tr("Maximum plastic strain"), tr("Deleted elements")], [
        [tr_name(part["name"]), metric_value(part.get("mass_kg"), "kg"), metric_value(part.get("absorbed_energy_kj"), "kJ"),
         metric_value(part.get("peak_plastic_strain")), str(int(part.get("failed_elements") or 0))]
        for part in result.get("part_results") or []]


def _weld_state(weld: Mapping[str, Any]) -> str:
    if not weld.get("failed"):
        return tr("Intact")
    time = weld.get("failure_time_ms")
    return tr("Broken") if time is None else tr("Broken at {time:.3g} ms", time=float(time))


def spot_weld_rows(result: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    """Headings and rows of the spot welds."""
    return [tr("Parts"), tr("Position (mm)"), tr("Largest normal force (kN)"), tr("Largest shear force (kN)"), tr("State")], [
        [" – ".join(tr_name(name) for name in weld["parts"]), ", ".join(f"{value:.1f}" for value in weld["position"]),
         *(f"{weld[force]:.3g}" if force in weld else "–" for force in ("normal_force_kn", "shear_force_kn")),
         _weld_state(weld)]
        for weld in result.get("spot_welds") or []]
