# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The histories of a crash result as charts, without any drawing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.translation import english, tr, tr_c

from .crash_tables import crash_filter, crash_measures, wall_keeps_speed

__all__ = ["CrashHistory", "Chart", "Curve"]


@dataclass(frozen=True)
class Curve:
    """One line of a chart."""

    name: str
    values: np.ndarray
    color: int = 0  # place in the common order of chart colors
    is_raw: bool = False  # the signal before the filter, drawn quietly


@dataclass(frozen=True)
class Chart:
    """What one tab shows: curves over time or over the crush."""

    title: str
    file_name: str
    x_label: str
    y_label: str
    unit: str  # of the values
    time: np.ndarray
    x: np.ndarray
    curves: tuple[Curve, ...]
    missing: str  # said in place of a chart without curves
    facts: tuple[tuple[str, str], ...] = ()  # of the whole run
    level: tuple[str, float] | None = None  # a horizontal line and its name
    fill: bool = False  # the area below the first curve has a meaning

    def x_at(self, time_ms: float) -> float:
        return float(np.interp(time_ms, self.time, self.x))

    def time_at(self, x: float) -> float:
        """The time that belongs to a place on the x axis."""
        if self.x is self.time:
            return float(np.clip(x, self.time[0], self.time[-1]))
        return float(self.time[int(np.argmin(np.abs(self.x - x)))])


@dataclass
class CrashHistory:
    """The channels of a crash result by name; a channel it lacks is empty."""

    result: dict[str, Any]
    channels: dict[str, np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        histories = self.result.get("histories") or {}
        raw, processed = histories.get("raw") or {}, histories.get("processed") or {}
        self._measurement = histories.get("measurement") or {}

        def channel(name: str, *sources: dict[str, Any]) -> np.ndarray:
            return np.asarray(next((source[name] for source in sources if name in source), []), dtype=float)

        body = self._measurement.get("scenario") == "moving_body_fixed_wall"
        self.velocity_of = tr("Moving body") if body else tr("Rigid wall")
        self.channels = {
            "time": channel("time_ms", raw),
            "crush": channel("crush_displacement_mm", raw),
            "force": channel("rigid_wall_force_kN", processed, raw),
            "raw_force": channel("rigid_wall_force_kN", raw),
            "velocity": channel("moving_body_velocity_m_s" if body else "rigid_wall_velocity_m_s", raw),
            "acceleration": channel("acceleration_g", processed, raw),
            "raw_acceleration": channel("acceleration_g", raw),
            "kinetic": channel("kinetic_energy_kj", raw),
            "internal": channel("internal_energy_kj", raw),
            "contact": channel("contact_energy_kj", raw),
            "total": channel("total_energy_kj", raw),
            "plastic": channel("plastic_work_kj", raw),
            "added_mass": channel("added_mass_kg", raw),
            "added_mass_share": channel("added_mass_pct", raw),
        }
        self.force_filter = crash_filter(self.result, "force")
        self.acceleration_filter = crash_filter(self.result, "acceleration")

    # -- charts -----------------------------------------------------------------------
    def _chart(self, title: str, file_name: str, y_label: str, unit: str, missing: str,
               curves: list[tuple[str, str, int]], *, over_crush: bool = False,
               raw: str = "", **details: Any) -> Chart:
        """A chart of the *curves* (name, channel, color) that the result has."""
        lines = [Curve(name, self.channels[channel], color) for name, channel, color in curves if self.channels[channel].size]
        if raw and lines:
            lines.append(Curve(tr("Unfiltered"), self.channels[raw], is_raw=True))
        time = self.channels["time"]
        return Chart(
            title, file_name, tr("Crush distance (mm)") if over_crush else tr("Time (ms)"), f"{y_label} ({unit})", unit,
            time, self.channels["crush"] if over_crush else time, tuple(lines), missing, **details,
        )

    def charts(self) -> list[Chart]:
        facts = {measure.key: (measure.title, measure.text) for measure in crash_measures(self.result)}

        def of_run(*keys: str, filtered: str = "") -> tuple[tuple[str, str], ...]:
            rows = [facts[key] for key in keys if key in facts]
            return (*rows, (tr("Filter"), filtered)) if filtered else tuple(rows)

        mean = self.result.get("mean_force")
        no_force = tr("The solver wrote no force at the rigid wall.")
        force_unfiltered = "raw_force" if self.force_filter else ""
        charts = [
            self._chart(
                tr("Force over displacement"), "crash_force_crush", tr_c("crash", "Force"), "kN", no_force,
                [(tr_c("crash", "Force"), "force", 0)], over_crush=True, raw=force_unfiltered,
                facts=of_run("peak_force", "mean_force", "crush_force_efficiency", "crush_distance", filtered=self.force_filter),
                level=(facts["mean_force"][0], mean) if mean else None, fill=True,
            ),
            self._chart(
                tr("Force over time"), "crash_force", tr_c("crash", "Force"), "kN", no_force,
                [(tr_c("crash", "Force"), "force", 0)], raw=force_unfiltered,
                facts=of_run("peak_force", "mean_force", "contact_duration_ms", filtered=self.force_filter),
            ),
            self._chart(
                tr("Energy"), "crash_energy", tr("Energy"), "kJ", tr("The solver wrote no energies."),
                [(tr_c("energy", "Total"), "total", 6), (tr("Kinetic"), "kinetic", 0), (tr("Internal"), "internal", 1),
                 (tr("Plastic work"), "plastic", 2), (tr_c("energy", "Contact"), "contact", 3)],
                facts=of_run("absorbed_energy_kj", "specific_energy_absorption"),
            ),
        ]
        if wall_keeps_speed(self.result):
            return charts
        return [
            *charts,
            self._chart(
                tr("Velocity"), "crash_velocity", tr("Velocity"), "m/s", tr("The solver wrote no velocity."),
                [(self.velocity_of, "velocity", 0)], facts=of_run("delta_v"),
            ),
            self._chart(
                tr("Deceleration"), "crash_deceleration", tr("Deceleration"), "g",
                tr("The solver wrote no motion of the impactor."),
                [(tr("Deceleration"), "acceleration", 0)], raw="raw_acceleration" if self.acceleration_filter else "",
                facts=of_run("peak_acceleration_g", filtered=self.acceleration_filter),
            ),
        ]

    def table(self) -> tuple[list[str], list[np.ndarray]]:
        """Headings and columns of all channels, for a spreadsheet."""
        columns = (
            ("Time [ms]", "time"),
            ("Crush distance [mm]", "crush"),
            (f"Force ({self.force_filter or 'unfiltered'}) [kN]", "force"),
            ("Unfiltered force [kN]", "raw_force"),
            (f"{english(self.velocity_of)} velocity [m/s]", "velocity"),
            (f"Deceleration ({self.acceleration_filter or 'unfiltered'}) [g]", "acceleration"),
            ("Unfiltered deceleration [g]", "raw_acceleration"),
            ("Kinetic energy [kJ]", "kinetic"),
            ("Internal energy [kJ]", "internal"),
            ("Total energy [kJ]", "total"),
            ("Contact energy [kJ]", "contact"),
            ("Plastic work [kJ]", "plastic"),
            ("Added mass [kg]", "added_mass"),
            ("Added mass [%]", "added_mass_share"),
        )
        return [head for head, _name in columns], [self.channels[name] for _head, name in columns]
