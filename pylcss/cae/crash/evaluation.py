# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Measure a crash result: after the run, with other filters, or when an older release saved it."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from pylcss.cae.crash.measures import build_crash_measurements
from pylcss.cae.crash.quality import SCHEMA_VERSION, crash_quality_warnings, evaluate_crash_quality

# Name in the result, name in the crash metrics
_MEASURES = {
    "peak_force": "peak_crushing_force_kN",
    "mean_force": "mean_crushing_force_kN",
    "crush_force_efficiency": "crush_force_efficiency",
    "contact_duration_ms": "contact_duration_ms",
    "specific_energy_absorption": "specific_energy_absorption_kJ_kg",
    "structural_mass_kg": "structural_mass_kg",
    "crush_distance": "useful_crush_stroke_mm",
    "delta_v": "delta_v_m_s",
    "absorbed_energy_kj": "absorbed_energy_kJ",
    "peak_acceleration_g": "peak_acceleration_g",
}
# Name in the result, id of the check. The result has the error as a ratio, the check in percent.
_ERRORS = {"energy_balance_max_error": "energy_balance", "mass_balance_max_error": "added_mass"}
REMEASURED_NOTE = (
    "An older release saved this result. Force, crush distance and checks were calculated again from the "
    "saved solver output."
)
NOT_MEASURED_NOTE = (
    "An older release saved this result without the solver output that the checks need. Run the study again "
    "to check it."
)
# Warnings about a wrong wall force and about a check, as older releases wrote them
_OLD_WARNING = re.compile(r"Wrong wall force: |[A-Z][A-Za-z -]+ (failed|needs review): ")
# Name and title of a reaction in the columns of an older release: the name is padded to ten characters and
# followed by one blank. Any other character there shows that the column still holds the impulse.
_OLD_REACTION = re.compile(r"  (F[NT][XYZ] {7})")


def measure_crash_result(payload: dict[str, Any], measurement: dict[str, Any], *,
                         acceleration_cfc: int, force_cfc: int) -> None:
    """Set the histories, measures and checks of a result from the output of the solver."""
    measured = build_crash_measurements(
        payload["solver_history"], payload["frames"], measurement, acceleration_cfc, force_cfc)
    quality = evaluate_crash_quality(measured, float(payload["end_time"]))
    metrics = measured["metrics"]
    old_warnings = crash_quality_warnings(payload["quality"]) if payload.get("quality") else []
    payload["warnings"] = [text for text in payload.get("warnings") or [] if text not in old_warnings]
    payload["warnings"] += crash_quality_warnings(quality)
    payload.update(histories=measured, crash_metrics=metrics, quality=quality, quality_status=quality["status"],
                   absorbed_energy=1.0e6 * metrics["absorbed_energy_kJ"])
    # A wall that keeps its speed has no deceleration.
    payload.update({name: metrics[source] for name, source in _MEASURES.items() if source in metrics})
    percent = {check["id"]: check["percent"] for check in quality["checks"] if "percent" in check}
    payload.update({name: 0.01 * percent[check] for name, check in _ERRORS.items() if check in percent})


def crash_values(result: dict[str, Any]) -> dict[str, Any]:
    """The numbers of a crash result and the state of its checks, for output without the user interface."""
    names = (*_MEASURES, "peak_stress", "peak_displacement", "n_failed", "failed_spot_welds", "quality_status")
    return {name: result[name] for name in names if name in result}


def crash_result_filters(payload: dict[str, Any]) -> tuple[int, int] | None:
    """Classes of the acceleration and the force filter of a result."""
    processing = (payload.get("histories") or {}).get("processing")
    if not processing:
        return None
    return int(processing["acceleration_filter"]["cfc"]), int(processing["force_filter"]["cfc"])


def refilter_crash_result(payload: dict[str, Any], *, acceleration_cfc: int, force_cfc: int) -> bool:
    """Measure a result again with other filters; returns whether anything changed."""
    if crash_result_filters(payload) in (None, (acceleration_cfc, force_cfc)) or not payload.get("solver_history"):
        return False
    measure_crash_result(payload, payload["histories"]["measurement"],
                         acceleration_cfc=acceleration_cfc, force_cfc=force_cfc)
    return True


def _restore_wall_force(history: dict[str, Any]) -> None:
    """Bring the wall reactions of an older release to forces.

    The solver writes them as impulses. The converter of that time differentiated them only where it
    recognised their name, and the release saved the column as it was, first under the name of an
    impulse, later under the name of a force. The saved column title tells which of the two it is.
    """
    if "column_map" not in history or "impulse_columns" in history:
        return  # a later release, or restored before
    time = np.asarray(history["time_ms"], dtype=float)
    for axis in "xyz":
        name = f"rigid_wall_force_{axis}_raw"
        saved = name if name in history else name.replace("_force_", "_impulse_")
        if saved not in history:
            continue
        values = np.asarray(history.pop(saved), dtype=float)
        title = str(history["column_map"].get(saved, ""))
        found = _OLD_REACTION.search(title)
        if found and title[found.end(1):].strip(" "):
            values = np.gradient(values, time)
        history[name] = values.tolist()
    history["impulse_columns"] = []


def update_saved_crash_result(payload: dict[str, Any]) -> str | None:
    """Bring a result of an older release to the present measures and checks; returns a note for the user."""
    if (payload.get("quality") or {}).get("schema_version") == SCHEMA_VERSION:
        return None
    payload["warnings"] = [text for text in payload.get("warnings") or [] if not _OLD_WARNING.match(str(text))]
    payload.pop("quality", None)
    payload.pop("time_history", None)
    filters = crash_result_filters(payload)
    try:
        if filters is None:
            raise ValueError("The result has no histories.")
        _restore_wall_force(payload["solver_history"])
        measure_crash_result(payload, payload["histories"]["measurement"], acceleration_cfc=filters[0], force_cfc=filters[1])
    except (KeyError, TypeError, ValueError):
        payload.update(quality={"schema_version": SCHEMA_VERSION, "status": "", "checks": []}, quality_status="")
        return NOT_MEASURED_NOTE
    return REMEASURED_NOTE
