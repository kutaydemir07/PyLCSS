# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Crush force, crush distance, energy and deceleration of a crash.

Peaks come from signals with a channel class filter. Work, impulse and the unfiltered values come
from the signals of the solver, because force and deceleration use different filters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline

from pylcss.cae.crash.signals import as_array, cfc_filter

STANDARD_GRAVITY_M_S2 = 9.80665
# tonne mm/ms² in kN, and tonne in kg
_FORCE_TO_KN = 1000.0
_TONNE_TO_KG = 1000.0
_ENERGIES = (
    "kinetic_energy_kj", "rotational_kinetic_energy_kj", "internal_energy_kj", "contact_energy_kj",
    "plastic_work_kj", "external_work_kj",
)


@dataclass(frozen=True)
class _Motion:
    """How the moving side of a crash travels along the impact axis."""

    travel_mm: np.ndarray  # of the end that shortens the part
    moved_mm: np.ndarray  # of the mass on which the wall force works
    velocity_m_s: np.ndarray
    acceleration_m_s2: np.ndarray | None  # against the motion; None at constant speed
    mass_kg: float
    raw: dict[str, np.ndarray]


def is_prescribed_wall(measurement: Mapping[str, Any]) -> bool:
    """A wall that keeps its speed. Results of older releases do not say so for an impactor without mass."""
    scenario = measurement.get("scenario")
    return bool(measurement.get("effective_prescribed_wall")) or scenario == "prescribed_moving_wall" or (
        scenario == "fixed_specimen_moving_impactor" and not float(measurement.get("impactor_mass_kg") or 0.0) > 0.0)


def _spline(time: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> CubicHermiteSpline:
    """Motion between the animation frames, from the position and velocity of each frame."""
    if time.size < 2:
        raise ValueError("The crash animation has fewer than two frames.")
    return CubicHermiteSpline(time, position - position[0], velocity)


def _node_motion(frames: Sequence[Mapping[str, Any]], node_ids: Sequence[int], axis: np.ndarray) -> CubicHermiteSpline:
    """Mean motion of some mesh nodes."""
    rows = np.asarray(node_ids, dtype=int) - 1

    def mean(name: str) -> np.ndarray:
        return np.array([np.mean(np.reshape(frame[name], (-1, 3))[rows] @ axis) for frame in frames])

    return _spline(np.array([frame["time"] for frame in frames]), mean("displacement"), mean("velocity"))


def _wall_motion(frames: Sequence[Mapping[str, Any]], axis: np.ndarray) -> CubicHermiteSpline:
    """Motion of the main node of the moving rigid wall."""
    walls = [(frame["time"], frame["rigid_wall_reference"]) for frame in frames if frame.get("rigid_wall_reference")]
    if not walls:
        raise ValueError("The animation has no main node of the moving rigid wall, so its travel is unknown.")
    return _spline(np.array([time for time, _ in walls]),
                   *(np.array([as_array(wall[name]) @ axis for _, wall in walls]) for name in ("displacement", "velocity")))


def _body(history: Mapping[str, Any], frames: Sequence[Mapping[str, Any]], measurement: Mapping[str, Any],
          time: np.ndarray, axis: np.ndarray) -> _Motion:
    """A body that hits a fixed wall. Its mass is spread over the part, so there is no impactor node:
    the momentum of the model by its mass is the velocity of the center of mass."""
    channels = [as_array(history.get(name)) for name in ("momentum_x", "momentum_y", "momentum_z", "mass_tonne")]
    if any(channel.size != time.size for channel in channels):
        raise ValueError("The OpenCourant time history has no global momentum and mass, "
                         "so the motion of the body is unknown.")
    velocity = np.column_stack(channels[:3]) @ axis / channels[3]
    moved = cumulative_trapezoid(velocity, time, initial=0.0)
    rear = measurement.get("rear_node_ids")
    # A result of an older release has no nodes of the rear end.
    travel = _node_motion(frames, rear, axis)(np.clip(time, None, frames[-1]["time"])) if rear else moved
    return _Motion(travel, moved, velocity, np.gradient(velocity, time * 1.0e-3, edge_order=2),
                   float(measurement["structural_mass_kg"]) + float(measurement.get("impactor_mass_kg") or 0.0),
                   {"moving_body_velocity_m_s": velocity})


def _impactor(frames: Sequence[Mapping[str, Any]], mass_kg: float, force_kn: np.ndarray,
              time: np.ndarray, axis: np.ndarray) -> _Motion:
    """A rigid wall with a mass. The contact force is its only load, so force by mass is its exact
    deceleration, at every sample of the time history instead of every animation frame."""
    motion = _wall_motion(frames, axis)
    inside = np.clip(time, None, motion.x[-1])
    travel, velocity = motion(inside), motion(inside, 1)
    return _Motion(travel, travel, velocity, -force_kn * 1000.0 / mass_kg, mass_kg,
                   {"rigid_wall_displacement_mm": travel, "rigid_wall_velocity_m_s": velocity})


def _prescribed_wall(speed_m_s: float, time: np.ndarray) -> _Motion:
    travel, velocity = speed_m_s * time, np.full(time.size, speed_m_s)
    return _Motion(travel, travel, velocity, None, 0.0,
                   {"rigid_wall_displacement_mm": travel, "rigid_wall_velocity_m_s": velocity})


def _wall_force(history: Mapping[str, Any], axis: np.ndarray) -> np.ndarray:
    """Force of the rigid wall along the impact axis in kN. A wall only pushes, so the main sign is
    compression and the rest is numerical noise."""
    components = [as_array(history.get(f"rigid_wall_force_{name}_raw")) for name in "xyz"]
    if not all(component.size for component in components):
        raise ValueError("The OpenCourant time history has no force of the rigid wall, so the impact force is unknown.")
    force = np.column_stack(components) @ axis
    return np.maximum(np.copysign(1.0, np.sum(force)) * force, 0.0) * _FORCE_TO_KN


def _since_contact(travel_mm: np.ndarray, force_kn: np.ndarray) -> np.ndarray:
    """Travel since the wall first pushes the part; before that only the gap closes."""
    touching = np.flatnonzero(force_kn > 1.0e-3 * np.max(force_kn))
    return np.maximum(travel_mm - travel_mm[touching[0]], 0.0) if touching.size else np.zeros_like(travel_mm)


def _global_channels(history: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Energies, mass and time step of the whole model."""
    channels = {name: as_array(history[name]) for name in (*_ENERGIES, "timestep_ms", "added_mass_pct") if name in history}
    for name in ("mass", "added_mass"):
        if f"{name}_tonne" in history:
            channels[f"{name}_kg"] = _TONNE_TO_KG * as_array(history[f"{name}_tonne"])
    if not {"internal_energy_kj", "kinetic_energy_kj"} <= channels.keys():
        raise ValueError("The OpenCourant time history has no internal energy, so the absorbed energy is unknown.")
    # The solver keeps the energy of the contacts, with their friction, apart from the internal energy.
    channels["total_energy_kj"] = sum(
        channels[name] for name in ("kinetic_energy_kj", "rotational_kinetic_energy_kj", "internal_energy_kj",
                                    "contact_energy_kj") if name in channels)
    return channels


def _work_kj(force_kn: np.ndarray, travel_mm: np.ndarray) -> float:
    return float(np.trapezoid(force_kn, travel_mm)) / 1000.0


def _contact_duration(time: np.ndarray, force_kn: np.ndarray) -> float:
    """Time from the first to the last force above 5 % of the unfiltered peak. A filter stretches a short contact."""
    active = np.flatnonzero(force_kn > 0.05 * np.max(force_kn))
    return float(time[active[-1]] - time[active[0]]) if active.size else 0.0


def build_crash_measurements(
    solver_history: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    measurement: Mapping[str, Any],
    acceleration_cfc: int = 60,
    force_cfc: int = 600,
) -> dict[str, Any]:
    """Histories and crash measures of a run.

    ``raw`` holds the signals of the solver, ``processed`` the filtered force and deceleration,
    ``processing`` the filters, ``metrics`` the measures, and ``measurement`` the setup of the crash.
    """
    axis = as_array(measurement.get("impact_axis"))
    if axis.size != 3 or not np.linalg.norm(axis) > 0.0:
        raise ValueError("The impact axis of the crash measurement must be a direction with three components.")
    axis = axis / np.linalg.norm(axis)
    time = as_array(solver_history.get("time_ms"))
    if time.size < 2:
        raise ValueError("The OpenCourant time history has no samples.")

    force = _wall_force(solver_history, axis)
    speed = abs(float(measurement.get("initial_speed_m_s") or 0.0))
    scenario = measurement["scenario"]
    prescribed = is_prescribed_wall(measurement)
    if prescribed:
        motion = _prescribed_wall(speed, time)
    elif scenario == "moving_body_fixed_wall":
        motion = _body(solver_history, frames, measurement, time, axis)
    elif scenario == "fixed_specimen_moving_impactor":
        motion = _impactor(frames, float(measurement["impactor_mass_kg"]), force, time, axis)
    else:
        raise ValueError(f"Unknown crash scenario {scenario!r}.")

    crush = _since_contact(motion.travel_mm, force)
    energies = _global_channels(solver_history)
    raw = {"time_ms": time, "rigid_wall_force_kN": force, "crush_displacement_mm": crush, **motion.raw, **energies}
    filtered, force_filter = cfc_filter(time, force, force_cfc)
    filtered = np.maximum(filtered, 0.0)
    processed = {"rigid_wall_force_kN": filtered}
    processing = {"force_filter": force_filter, "acceleration_filter": {"cfc": acceleration_cfc, "applied": False}}

    structure_kg = float(measurement["structural_mass_kg"])
    absorbed = float(energies["internal_energy_kj"][-1])
    deepest = int(np.argmax(crush))
    loading = slice(0, deepest + 1)
    stroke = float(crush[deepest])
    peak = float(np.max(filtered))
    # Work up to the largest crush distance by that distance. It comes from the unfiltered force:
    # a filter flattens the ends of the record and with them the work.
    mean = 1000.0 * _work_kj(force[loading], crush[loading]) / stroke if stroke > 0.0 else 0.0
    first, last = float(motion.velocity_m_s[0]), float(motion.velocity_m_s[-1])
    metrics = {
        "peak_crushing_force_kN": peak,
        "mean_crushing_force_kN": mean,
        "raw_peak_crushing_force_kN": float(np.max(force)),
        "crush_force_efficiency": min(mean / peak, 1.0) if peak > 0.0 else 0.0,
        "absorbed_energy_kJ": absorbed,
        "specific_energy_absorption_kJ_kg": absorbed / structure_kg,
        "structural_mass_kg": structure_kg,
        "useful_crush_stroke_mm": stroke,
        "delta_v_m_s": abs(first - last),
        "contact_duration_ms": _contact_duration(time, force),
        "initial_speed_m_s": speed,
        # Positive while the moving side still closes on the other.
        "final_closing_speed_m_s": last,
        "effective_moving_mass_kg": motion.mass_kg,
        # Over the whole record, so the rebound counts as negative work. kN ms = N s.
        "force_displacement_energy_kJ": _work_kj(force, motion.moved_mm),
        "impactor_kinetic_energy_loss_kJ": 0.5 * motion.mass_kg * (first**2 - last**2) / 1000.0,
        "force_impulse_N_s": float(np.trapezoid(force, time)),
    }
    if motion.acceleration_m_s2 is not None:
        raw["acceleration_g"] = np.maximum(-motion.acceleration_m_s2 / STANDARD_GRAVITY_M_S2, 0.0)
        pulse, processing["acceleration_filter"] = cfc_filter(time, raw["acceleration_g"], acceleration_cfc)
        processed["acceleration_g"] = np.maximum(pulse, 0.0)
        metrics["peak_acceleration_g"] = float(np.max(processed["acceleration_g"]))
    return {
        "measurement": {**measurement, "impact_axis": axis.tolist(), "effective_prescribed_wall": prescribed},
        "raw": {name: values.tolist() for name, values in raw.items()},
        "processed": {name: values.tolist() for name, values in processed.items()},
        "processing": processing,
        "metrics": metrics,
    }
