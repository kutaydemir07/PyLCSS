# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Checks that tell whether the numbers of a crash run can be trusted.

The limits of energy, contact energy and added mass are those of the Altair Radioss User Guide,
"Computation Checks". Work and impulse of the wall force take the limits of the energy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from pylcss.cae.crash.signals import CFC_CUTOFF_HZ, as_array, shortest_pulse_ms

SCHEMA_VERSION = 2
_ORDER = ("pass", "warning", "fail")
_ENERGY_LIMITS = (5.0, 15.0)
_STILL_CLOSING = 0.05


@dataclass
class _Run:
    """The measurements of a run, and the checks made of them."""

    measurements: Mapping[str, Any]
    end_time_ms: float
    checks: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.setup = self.measurements["measurement"]
        self.metrics = self.measurements["metrics"]
        self.prescribed = bool(self.setup.get("effective_prescribed_wall"))
        speed = float(self.metrics["initial_speed_m_s"])
        # Share of the impact speed with which both sides still close at the end
        self.closing = 0.0 if self.prescribed or not speed > 0.0 else float(self.metrics["final_closing_speed_m_s"]) / speed

    def channel(self, name: str) -> np.ndarray:
        return as_array(self.measurements["raw"].get(name))

    def add(self, name: str, title: str, value: str, status: str, limit: str = "", message: str = "", **more: float) -> None:
        self.checks.append({"id": name, "title": title, "value": value, "limit": limit, "status": status,
                            "message": "" if status == "pass" else message, **more})

    def add_percent(self, name: str, title: str, value: float, limits: tuple[float, float], message: str) -> None:
        """A percentage that must stay below the first limit; above the second one it fails."""
        review, failure = limits
        status = "pass" if value <= review else "warning" if value <= failure else "fail"
        self.add(name, title, f"{value:.2f}%", status, f"≤ {review:g}%", message, percent=value)


def _solver_messages(run: _Run) -> None:
    stages = run.setup.get("solver_messages")
    if not stages:  # a result of an older release
        return
    errors = sum(int(stage["errors"]) for stage in stages.values())
    warnings = [text for stage in stages.values() for text in stage["warnings"]]
    finished = all(stage["finished"] for stage in stages.values())
    status = "fail" if errors or not finished else "warning" if warnings else "pass"
    run.add("solver_messages", "Solver messages", f"{errors} errors, {len(warnings)} warnings", status,
            message="OpenCourant did not finish normally." if not finished
            else "OpenCourant reports: " + "; ".join(warnings) + "." if warnings
            else "OpenCourant reports errors. Read the .out files in the run folder.")


def _end_time(run: _Run) -> None:
    reached = float(run.channel("time_ms")[-1])
    run.add("analysis_duration", "Simulated time", f"{reached:.3g} ms",
            "pass" if reached >= 0.98 * run.end_time_ms else "fail", f"{run.end_time_ms:.3g} ms",
            "The solver stopped before the end time.")


def _contact(run: _Run) -> None:
    duration = float(run.metrics["contact_duration_ms"])
    title = "Contact duration"
    if not duration > 0.0:
        run.add("contact", title, "0 ms", "fail", "",
                "The wall and the part do not touch. Check the direction and the distance of the impact, and the end time.")
        return
    filters = run.measurements["processing"]
    coarse = sorted({used["cfc"] for used in (filters["force_filter"], filters["acceleration_filter"])
                     if used["applied"] and duration < shortest_pulse_ms(used["cfc"])})
    if run.closing > _STILL_CLOSING:  # the end time cuts the contact short
        coarse = []
    fitting = next((cfc for cfc in sorted(CFC_CUTOFF_HZ) if shortest_pulse_ms(cfc) <= duration), max(CFC_CUTOFF_HZ))
    run.add("contact", title, f"{duration:.3g} ms", "warning" if coarse else "pass", "",
            f"The contact is too short for CFC {', '.join(map(str, coarse))}: the filter lowers the peak by more than 5%. "
            f"Use CFC {fitting}.")


def _impact_is_over(run: _Run) -> None:
    if run.prescribed:
        return
    run.add("event_completion", "Closing speed at the end", f"{100.0 * max(run.closing, 0.0):.0f}% of the impact speed",
            "pass" if run.closing <= _STILL_CLOSING else "warning", "≤ 5%",
            "The impact is not over at the end time, so crush distance and energy are not final. Increase the end time.")


def _energy_balance(run: _Run) -> None:
    """The energies of the model against the work that enters it."""
    total, external = run.channel("total_energy_kj"), run.channel("external_work_kj")
    supplied = external - external[0] if external.size else np.zeros_like(total)
    if run.prescribed:
        # The solver does not count the work of a wall that keeps its speed.
        supplied = supplied + cumulative_trapezoid(
            run.channel("rigid_wall_force_kN"), run.channel("rigid_wall_displacement_mm"), initial=0.0) / 1000.0
    reference = max(float(np.max(np.abs(total))), 1.0e-12)
    run.add_percent("energy_balance", "Energy balance error",
                    100.0 * float(np.max(np.abs(total - total[0] - supplied))) / reference, _ENERGY_LIMITS,
                    "The model gains or loses energy. Refine the mesh in the folds, or lower the time-step safety factor.")


def _contact_energy(run: _Run) -> None:
    contact, total = run.channel("contact_energy_kj"), run.channel("total_energy_kj")
    if contact.size:
        run.add_percent("contact_energy", "Contact energy, share of the total energy",
                        100.0 * float(np.max(np.abs(contact))) / max(float(np.max(np.abs(total))), 1.0e-12), (15.0, np.inf),
                        "The contacts take up much energy. Check the friction and whether parts overlap at the start.")


def _added_mass(run: _Run) -> None:
    """The part to which mass scaling adds most; an impactor would hide it in the mass of the model."""
    parts = run.setup.get("part_added_mass_pct") or {}
    if parts:
        name = max(parts, key=parts.get)
        value, of = float(parts[name]), f" of {name}"
    else:
        added = run.channel("added_mass_kg")
        value = 100.0 * max(float(np.max(added)), 0.0) / float(run.metrics["structural_mass_kg"]) if added.size else 0.0
        of = ""
    run.add_percent("added_mass", "Added mass" + of, value, (1.0, 3.0),
                    "Mass scaling makes the part too heavy, so force and energy are too high. Lower its time step.")


def _time_step(run: _Run) -> None:
    steps = run.channel("timestep_ms")
    steps = steps[steps > 0.0]
    if steps.size:
        ratio = float(np.min(steps) / steps[0])
        run.add("time_step_evolution", "Smallest time step, share of the first", f"{100.0 * ratio:.0f}%",
                "pass" if ratio >= 0.1 else "warning", "≥ 10%",
                "The time step falls strongly, so some elements are badly distorted.")


def _wall_force(run: _Run) -> None:
    """Work and impulse of the wall force against the motion, which the solver writes separately."""
    metrics = run.metrics
    mass = float(metrics["effective_moving_mass_kg"])
    if run.prescribed or not mass > 0.0:
        return
    work, lost = float(metrics["force_displacement_energy_kJ"]), float(metrics["impactor_kinetic_energy_loss_kJ"])
    # After an elastic rebound both are near zero, so the energy at the impact is the reference.
    entered = 0.5 * mass * float(metrics["initial_speed_m_s"]) ** 2 / 1000.0
    reference = max(abs(work), abs(lost), entered)
    advice = "Do not use the force before you know why."
    if reference > 0.0:
        run.add_percent("work_energy_consistency", "Work of the wall force, difference to the lost kinetic energy",
                        100.0 * abs(work - lost) / reference, _ENERGY_LIMITS,
                        f"The work of the wall force does not match the kinetic energy that the moving mass lost. {advice}")
    impulse, momentum = float(metrics["force_impulse_N_s"]), mass * float(metrics["delta_v_m_s"])
    if max(impulse, momentum) > 0.0:
        run.add_percent("impulse_momentum_consistency", "Impulse of the wall force, difference to the change of momentum",
                        100.0 * abs(impulse - momentum) / max(impulse, momentum), _ENERGY_LIMITS,
                        f"The impulse of the wall force does not match the change of momentum. {advice}")


def _failure_strain(run: _Run) -> None:
    """Plastic strain above the failure strain of the material although no element is deleted."""
    records = run.setup.get("failure_strain_use") or []
    if not records:
        return
    worst = max(records, key=lambda record: record["peak_plastic_strain"] / record["failure_strain"])
    above = worst["peak_plastic_strain"] > worst["failure_strain"]
    run.add("failure_strain_exceeded", f"Maximum plastic strain of {worst['part']}", f"{worst['peak_plastic_strain']:.2f}",
            "warning" if above else "pass", f"≤ {worst['failure_strain']:g}, the failure strain",
            f"{worst['elements_above']} of {worst['elements']} elements are above the failure strain, so the real part can "
            "crack there. Turn on element deletion.")


def evaluate_crash_quality(measurements: Mapping[str, Any], end_time_ms: float) -> dict[str, Any]:
    """Return the checks and their worst status. A check that says nothing about the run is left out."""
    run = _Run(measurements, end_time_ms)
    for check in (_solver_messages, _end_time, _contact, _impact_is_over, _energy_balance, _contact_energy,
                  _added_mass, _time_step, _wall_force, _failure_strain):
        check(run)
    return {"schema_version": SCHEMA_VERSION, "status": worst_status(check["status"] for check in run.checks),
            "checks": run.checks}


def worst_status(statuses: Iterable[str]) -> str:
    return max(statuses, key=_ORDER.index)


def crash_quality_warnings(quality: Mapping[str, Any]) -> list[str]:
    """What the checks that did not pass mean for the user."""
    return [f"{check['title']}: {check['value']}. {check['message']}" for check in quality["checks"]
            if check["status"] != "pass"]
