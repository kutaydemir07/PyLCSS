# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shared numerical and physical consistency assessment for crash results."""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
from pylcss.cae.crash_utils import as_array as _array, assessment_status


def _check(
    check_id: str,
    status: str,
    value: object,
    limit: object,
    message: str,
    basis: str,
) -> Dict[str, object]:
    return {
        "id": check_id,
        "status": status,
        "value": value,
        "limit": limit,
        "message": message,
        "basis": basis,
    }


def crash_quality_warnings(quality: Mapping[str, object]) -> list[str]:
    """Describe energy and mass issues using the assessment's own decisions."""
    labels = {"energy_balance": "Energy balance", "added_mass": "Added mass"}
    return [
        f"{labels[check['id']]} "
        f"{'failed' if check['status'] == 'fail' else 'needs review'}: {check['message']} "
        f"Value: {check['value']}; expected {check['limit']}."
        for check in quality.get("checks", [])
        if check["id"] in labels
        and check["status"] in {"warning", "fail"}
    ]


def _threshold_status(
    value: float,
    pass_limit: float,
    warning_limit: float,
) -> str:
    if not np.isfinite(value):
        return "not_evaluated"
    if value <= pass_limit:
        return "pass"
    if value <= warning_limit:
        return "warning"
    return "fail"


def _energy_error_percent(
    raw: Mapping[str, object],
    units: Mapping[str, str] | None = None,
) -> tuple[float | None, str]:
    relative = _array(raw.get("delta_total_energy_relative"))
    relative = relative[np.isfinite(relative)]
    unit = str(
        (units or raw.get("units", {})).get("delta_total_energy_relative", "")
    ).lower()
    if relative.size and unit in {"fraction", "1", "dimensionless", "percent", "%"}:
        max_abs = float(np.max(np.abs(relative)))
        return (
            max_abs * 100.0 if unit in {"fraction", "1", "dimensionless"} else max_abs,
            "OpenCourant DTE_REL",
        )

    ke = _array(raw.get("kinetic_energy_kj"))
    ie = _array(raw.get("internal_energy_kj"))
    rke = _array(raw.get("rotational_kinetic_energy_kj"))
    external = _array(raw.get("external_work_kj"))
    delta = _array(raw.get("delta_total_energy_kj"))
    total_channel = _array(raw.get("total_energy_kj"))
    if (
        delta.size
        and total_channel.size
        and np.isfinite(total_channel[0])
        and abs(total_channel[0]) > 1.0e-12
    ):
        finite_delta = delta[np.isfinite(delta)]
        if finite_delta.size:
            return 100.0 * float(np.max(np.abs(finite_delta))) / abs(
                float(total_channel[0])
            ), "OpenCourant DTE / initial total energy"
    if not ke.size or not ie.size:
        return None, "energy channels unavailable or relative-energy units unspecified"
    n = min(ke.size, ie.size)
    total = ke[:n] + ie[:n]
    if rke.size >= n:
        total = total + rke[:n]
    if not np.all(np.isfinite(total)):
        return None, "non-finite energy channels"
    reference = float(total[0])
    if abs(reference) <= 1.0e-12:
        reference = max(float(np.max(np.abs(total))), 1.0e-12)
    expected = np.full(n, float(total[0]))
    if external.size >= n:
        expected = expected + external[:n] - external[0]
    error = 100.0 * (total - expected) / abs(reference)
    return float(np.max(np.abs(error))), "reconstructed KE+RKE+IE balance"


_PHYSICAL_CHECK_IDS = {"material_validation", "physical_benchmark"}
_MEASUREMENT_CHECK_IDS = {"filter_class_suitability", "event_completion"}


def _shortest_pulse_ms(cfc: int) -> float | None:
    """Shortest pulse a channel class reports with at most 5 % peak loss."""
    from pylcss.cae.crash.signals import CFC_CUTOFF_HZ, _MIN_FILTER_PERIODS_PER_PULSE

    cutoff = CFC_CUTOFF_HZ.get(int(cfc))
    if not cutoff:
        return None
    return 1000.0 * _MIN_FILTER_PERIODS_PER_PULSE / cutoff


def _filter_suitability_check(
    metrics: Mapping[str, object],
    processing: Mapping[str, object],
    prescribed_wall: bool,
) -> Dict[str, object]:
    """Compare the contact duration with the response time of each CFC filter."""
    from pylcss.cae.crash.signals import CFC_CUTOFF_HZ

    duration = float(metrics.get("contact_duration_ms") or 0.0)
    channels = [("force", processing.get("force_filter", {}))]
    if not prescribed_wall:
        channels.append(("acceleration", processing.get("acceleration_filter", {})))
    if duration <= 0.0:
        return _check(
            "filter_class_suitability", "not_evaluated", None,
            "contact lasts at least one period of the -3 dB frequency",
            "The contact duration could not be read from the wall force.",
            "SAE J211/1 channel class selection",
        )
    too_coarse = []
    for name, flt in channels:
        cfc = flt.get("cfc") if isinstance(flt, Mapping) else None
        shortest = _shortest_pulse_ms(int(cfc)) if cfc else None
        if shortest is not None and duration < shortest:
            fitting = [
                c for c in sorted(CFC_CUTOFF_HZ)
                if (_shortest_pulse_ms(c) or 0.0) <= duration
            ]
            hint = f"CFC {fitting[0]} or higher" if fitting else "a higher sampling rate"
            too_coarse.append(f"{name} CFC {int(cfc)} needs {shortest:.0f} ms; use {hint}")
    return _check(
        "filter_class_suitability",
        "warning" if too_coarse else "pass",
        {"contact_duration_ms": duration, "too_coarse": too_coarse},
        "contact lasts at least one period of the -3 dB frequency",
        (
            f"The contact lasts {duration:.1f} ms, too short for: "
            + "; ".join(too_coarse)
            + ". The filter flattens the pulse, so the reported peak is low by 5 % or more."
            if too_coarse
            else "Each channel class resolves the contact pulse."
        ),
        "SAE J211/1 channel class selection",
    )


def _event_completion_check(
    metrics: Mapping[str, object],
    prescribed_wall: bool,
) -> Dict[str, object]:
    """Warn when the moving mass is still closing on the structure at the end."""
    if prescribed_wall:
        return _check(
            "event_completion", "not_applicable", None, "not applicable to a prescribed-speed wall",
            "A prescribed-speed wall keeps its speed by definition.",
            "PyLCSS crash measurement contract",
        )
    initial = abs(float(metrics.get("initial_speed_m_s") or 0.0))
    final = metrics.get("final_closing_speed_m_s")
    if initial <= 0.0 or final is None:
        return _check(
            "event_completion", "not_evaluated", None,
            "closing speed at end time <= 5 % of the impact speed",
            "The impactor speed at the end time is unavailable.",
            "PyLCSS crash measurement contract",
        )
    ratio = float(final) / initial
    still_moving = ratio > 0.05
    return _check(
        "event_completion",
        "warning" if still_moving else "pass",
        100.0 * ratio,
        "closing speed at end time <= 5 % of the impact speed",
        (
            f"The impactor still closes at {float(final):.2f} m/s at the end time "
            f"({100.0 * ratio:.0f} % of the impact speed). Increase the end time: "
            "stroke, absorbed energy and peak values are not final."
            if still_moving
            else "The impactor has stopped or rebounds before the end time."
        ),
        "PyLCSS crash measurement contract",
    )


def evaluate_crash_quality(
    measurements: Mapping[str, object],
    external_status: str,
    end_time_ms: float,
    required_history_samples: int = 200,
) -> Dict[str, object]:
    """Evaluate a result against conservative explicit-crash quality gates.

    Thresholds are intentionally visible in the returned checks.  They are
    defaults for model screening, not universal homologation limits; a project
    validation plan may tighten them.
    """
    if external_status == "deck_written":
        return {
            "schema": "pylcss.crash.quality",
            "schema_version": "1.2.0",
            "status": "not_evaluated",
            "numerical_status": "not_evaluated",
            "measurement_status": "not_evaluated",
            "physical_validation_status": "not_evaluated",
            "ml_eligible": False,
            "checks": [],
            "summary": "Deck generated; no solver result exists to qualify.",
        }

    raw = measurements.get("raw", {}) if isinstance(measurements, Mapping) else {}
    processed = (
        measurements.get("processed", {}) if isinstance(measurements, Mapping) else {}
    )
    metrics = (
        measurements.get("metrics", {}) if isinstance(measurements, Mapping) else {}
    )
    measurement_meta = measurements.get("measurement", {})
    scenario = str(measurement_meta.get("scenario") or "")
    impactor_mass_meta = float(measurement_meta.get("impactor_mass_kg") or 0.0)
    prescribed_wall = (
        bool(measurement_meta.get("effective_prescribed_wall"))
        or scenario == "prescribed_moving_wall"
        or (scenario == "fixed_specimen_moving_impactor" and impactor_mass_meta <= 0.0)
    )
    checks = []

    terminated = external_status == "engine_completed"
    checks.append(
        _check(
            "normal_termination",
            "pass" if terminated else "fail",
            external_status,
            "engine_completed",
            "OpenCourant Engine must exit successfully.",
            "OpenCourant model debugging/result-checking guidance",
        )
    )

    diagnostics = measurement_meta.get("solver_diagnostics", {})
    starter_diagnostics = diagnostics.get("starter", {})
    engine_diagnostics = diagnostics.get("engine", {})
    diagnostic_errors = [
        value
        for value in (
            starter_diagnostics.get("error_count"),
            engine_diagnostics.get("error_count"),
        )
        if value is not None
    ]
    diagnostic_warnings = [
        value
        for value in (
            starter_diagnostics.get("warning_count"),
            engine_diagnostics.get("warning_count"),
        )
        if value is not None
    ]
    diagnostics_complete = (
        starter_diagnostics.get("available") is True
        and engine_diagnostics.get("available") is True
        and starter_diagnostics.get("normal_termination") is True
        and engine_diagnostics.get("normal_termination") is True
        and len(diagnostic_errors) == 2
        and len(diagnostic_warnings) == 2
    )
    if any(count > 0 for count in diagnostic_errors) or any(
        stage.get("available") is True and stage.get("normal_termination") is False
        for stage in (starter_diagnostics, engine_diagnostics)
    ):
        diagnostic_status = "fail"
    elif not diagnostics_complete:
        diagnostic_status = "not_evaluated"
    elif any(count > 0 for count in diagnostic_warnings):
        diagnostic_status = "warning"
    else:
        diagnostic_status = "pass"
    checks.append(
        _check(
            "solver_model_check",
            diagnostic_status,
            {
                "starter_errors": starter_diagnostics.get("error_count"),
                "starter_warnings": starter_diagnostics.get("warning_count"),
                "engine_errors": engine_diagnostics.get("error_count"),
                "engine_warnings": engine_diagnostics.get("warning_count"),
            },
            "normal termination with 0 errors and 0 warnings",
            (
                "Starter and Engine OUT summaries must be present; warnings "
                "remain visible and prevent an unconditional qualification pass."
            ),
            "OpenCourant Starter model-check guidance",
        )
    )

    material_validation = measurement_meta.get("material_validation", {})
    material_status = str(material_validation.get("status") or "missing")
    material_check_status = (
        "pass"
        if material_status == "pass"
        else "unverified"
        if material_status in {"unverified", "missing"}
        else "fail"
    )
    checks.append(
        _check(
            "material_validation",
            material_check_status,
            material_status,
            "pass with traceable lot/rate dossier",
            (
                material_validation.get("reason")
                or "The exact material lot and strain-rate range are not validated."
            ),
            "PyLCSS material traceability policy",
        )
    )

    time_ms = _array(raw.get("time_ms"))
    finite_time = time_ms[np.isfinite(time_ms)]
    completion = (
        float(finite_time[-1] / end_time_ms)
        if finite_time.size and end_time_ms > 0.0
        else 0.0
    )
    checks.append(
        _check(
            "analysis_duration",
            "not_evaluated"
            if not finite_time.size
            else "pass"
            if completion >= 0.98
            else "fail",
            completion,
            ">= 0.98",
            "The imported history must reach the requested termination time.",
            "PyLCSS trace completeness policy",
        )
    )

    sample_count = int(finite_time.size)
    sample_status = (
        "pass"
        if sample_count >= required_history_samples
        else "warning"
        if sample_count > 0
        else "not_evaluated"
    )
    checks.append(
        _check(
            "history_resolution",
            sample_status,
            sample_count,
            f">= {required_history_samples} samples for qualification",
            "Force and acceleration peaks require a resolved physical time axis.",
            "SAE J211/ISO 6487 measurement contract",
        )
    )

    force = _array(processed.get("rigid_wall_force_kN"))
    pulse = _array(processed.get("acceleration_g"))
    force_source = str(measurement_meta.get("force_source") or "")
    physical_wall_force = (
        "rigid-wall" in force_source.lower() or "/th/rwall" in force_source.lower()
    ) and "fallback" not in force_source.lower()
    for check_id, values, label in (
        ("rigid_wall_force_channel", force, "rigid-wall force"),
        ("crash_pulse_channel", pulse, "reference acceleration"),
    ):
        finite = values[np.isfinite(values)]
        available = finite.size == sample_count and finite.size > 0
        nonzero = available and float(np.max(np.abs(finite))) > 1.0e-12
        acceleration_not_required = (
            check_id == "crash_pulse_channel" and prescribed_wall
        )
        qualified = acceleration_not_required or (
            nonzero
            and (
                physical_wall_force if check_id == "rigid_wall_force_channel" else True
            )
        )
        checks.append(
            _check(
                check_id,
                "pass" if qualified else "not_evaluated" if not values.size else "fail",
                (
                    {"samples": int(finite.size), "source": force_source}
                    if check_id == "rigid_wall_force_channel"
                    else (
                        {
                            "samples": int(finite.size),
                            "required": False,
                            "reason": "massless prescribed-speed wall",
                        }
                        if acceleration_not_required
                        else int(finite.size)
                    )
                ),
                (
                    f"{sample_count} finite, non-zero samples from a "
                    "native rigid-wall channel"
                    if check_id == "rigid_wall_force_channel"
                    else (
                        "not required for a massless prescribed-speed wall"
                        if acceleration_not_required
                        else f"{sample_count} finite, non-zero samples"
                    )
                ),
                (
                    "A prescribed-speed platen has no inertial crash pulse."
                    if acceleration_not_required
                    else f"A qualified crash result requires a physical {label} channel."
                ),
                "PyLCSS crash measurement contract",
            )
        )

    processing = measurements.get("processing", {})
    units = measurements.get("units", {})
    force_filter = processing.get("force_filter", {})
    acceleration_filter = processing.get("acceleration_filter", {})
    required_units = {
        "time_ms": "ms",
        "rigid_wall_force_kN": "kN",
        "crush_displacement_mm": "mm",
        "acceleration_g": "g",
    }
    if prescribed_wall:
        required_units.pop("acceleration_g")
    unit_contract_valid = all(
        units.get(channel) == unit for channel, unit in required_units.items()
    )
    signal_processing_valid = (
        processing.get("raw_preserved") is True
        and force_filter.get("applied") is True
        and (prescribed_wall or acceleration_filter.get("applied") is True)
        and unit_contract_valid
    )
    checks.append(
        _check(
            "signal_processing_contract",
            "pass"
            if signal_processing_valid
            else "unverified"
            if unit_contract_valid
            else "fail",
            {
                "raw_preserved": bool(processing.get("raw_preserved")),
                "force_filter_applied": bool(force_filter.get("applied")),
                "force_cfc": force_filter.get("cfc"),
                "acceleration_filter_applied": bool(acceleration_filter.get("applied")),
                "acceleration_cfc": acceleration_filter.get("cfc"),
                "unit_contract_valid": unit_contract_valid,
            },
            "raw preserved; scenario-required CFC profiles applied; SI-derived units labelled",
            (
                "Processed peaks must be derived from resolved, labelled "
                "signals while the original solver channels remain available."
            ),
            "SAE J211/ISO 6487-aligned PyLCSS measurement contract",
        )
    )

    impactor_mass_kg = float(measurement_meta.get("impactor_mass_kg") or 0.0)
    independent_required = (
        scenario
        in {
            "fixed_specimen_moving_impactor",
            "moving_body_fixed_wall",
        }
        and impactor_mass_kg > 0.0
    )
    independent_kinematics = processing.get("independent_impactor_kinematics") is True
    checks.append(
        _check(
            "independent_impactor_kinematics",
            (
                "pass"
                if independent_kinematics or not independent_required
                else "not_evaluated"
            ),
            independent_kinematics,
            (
                "required for a finite-mass moving impactor"
                if independent_required
                else "not required for this scenario"
            ),
            (
                "Work-energy and impulse-momentum closure must use independent "
                "solver motion (rigid-wall main-node motion or moving-body "
                "global momentum), not motion reconstructed from the same "
                "force history."
            ),
            "Independent measurement-channel consistency policy",
        )
    )

    if prescribed_wall:
        # A massless prescribed wall supplies external work instead of carrying
        # initial kinetic energy. OpenCourant' global-energy histories do not
        # include that wall work as an external-work channel, so close the
        # balance against the independently integrated wall force-displacement
        # history. This is the physically meaningful balance for a controlled
        # platen test.
        kinetic = _array(raw.get("kinetic_energy_kj"))
        internal = _array(raw.get("internal_energy_kj"))
        rotational = _array(raw.get("rotational_kinetic_energy_kj"))
        wall_work = abs(float(metrics.get("force_displacement_energy_kJ") or 0.0))
        if kinetic.size and internal.size and wall_work > 1.0e-12:
            count = min(kinetic.size, internal.size)
            total = kinetic[:count] + internal[:count]
            if rotational.size >= count:
                total = total + rotational[:count]
            system_energy_change = abs(float(total[-1] - total[0]))
            energy_error_pct = (
                100.0
                * abs(system_energy_change - wall_work)
                / max(system_energy_change, wall_work, 1.0e-12)
            )
            energy_source = "prescribed-wall work versus system-energy change"
        else:
            energy_error_pct = None
            energy_source = "prescribed-wall work unavailable"
    else:
        energy_error_pct, energy_source = _energy_error_percent(raw, units)
    if energy_error_pct is None:
        energy_status = "not_evaluated"
        energy_value = None
    else:
        energy_status = _threshold_status(energy_error_pct, 5.0, 15.0)
        energy_value = energy_error_pct
    checks.append(
        _check(
            "energy_balance",
            energy_status,
            energy_value,
            "<= 5% pass; <= 15% warning",
            f"Maximum absolute energy-balance error ({energy_source}).",
            "Explicit-solver computation checks",
        )
    )

    ke = _array(raw.get("kinetic_energy_kj"))
    ie = _array(raw.get("internal_energy_kj"))
    rke = _array(raw.get("rotational_kinetic_energy_kj"))
    ce = _array(raw.get("contact_energy_kj"))
    he = _array(raw.get("hourglass_energy_kj"))
    denominator = np.asarray([], dtype=float)
    active_energy_mask = np.asarray([], dtype=bool)
    if ke.size and ie.size:
        n = min(ke.size, ie.size)
        denominator = np.abs(ke[:n] + ie[:n])
        if rke.size >= n:
            denominator += np.abs(rke[:n])
        peak_energy = float(np.max(denominator)) if denominator.size else 0.0
        # Skip pre-contact zero-energy samples (e.g. prescribed platen closing gap)
        # so tiny numerical noise does not divide by 1e-12.
        active_floor = max(1.0e-6 * peak_energy, 1.0e-12)
        active_energy_mask = denominator >= active_floor
        denominator = np.maximum(denominator, 1.0e-12)

    hourglass_modes = measurement_meta.get("hourglass_modes")
    physical_stabilization = measurement_meta.get("hourglass_stabilization") == "physical"
    if hourglass_modes is False or physical_stabilization:
        # Three-node shells and one-point tetrahedra have no hourglass modes;
        # QEPH quads stabilize them physically and the solver books that
        # energy as internal energy.  Either way the hourglass channel stays
        # zero, which proves nothing about the model.
        hourglass_ratio = None
        hg_status = "not_applicable"
    elif denominator.size and he.size >= denominator.size and np.any(active_energy_mask):
        hourglass_ratio = 100.0 * float(
            np.max(
                np.abs(he[: denominator.size][active_energy_mask])
                / denominator[active_energy_mask]
            )
        )
        hg_status = _threshold_status(hourglass_ratio, 10.0, 15.0)
    elif denominator.size and he.size >= denominator.size:
        hourglass_ratio = 0.0
        hg_status = "pass"
    else:
        hourglass_ratio = None
        hg_status = "not_evaluated"
    checks.append(
        _check(
            "hourglass_energy",
            hg_status,
            (
                "QEPH physical stabilization" if physical_stabilization
                else "No hourglass modes"
            ) if hg_status == "not_applicable" else hourglass_ratio,
            "<= 10% pass; <= 15% warning",
            (
                "Not applicable: the QEPH quadrilateral shells stabilize hourglass "
                "modes physically and the solver counts that energy as internal "
                "energy, so no hourglass energy is reported. Inspect the deformed "
                "shape for zig-zag patterns instead."
                if physical_stabilization
                else "Not applicable: the mesh has no under-integrated quadrilateral "
                "shells, so no hourglass modes exist."
                if hg_status == "not_applicable"
                else "Hourglass energy must remain a small part of system energy."
            ),
            "Explicit-solver computation checks",
        )
    )

    if (
        denominator.size
        and he.size >= denominator.size
        and ce.size >= denominator.size
        and np.any(active_energy_mask)
    ):
        artificial_ratio = 100.0 * float(
            np.max(
                (
                    np.abs(he[: denominator.size][active_energy_mask])
                    + np.abs(ce[: denominator.size][active_energy_mask])
                )
                / denominator[active_energy_mask]
            )
        )
        artificial_status = "pass" if artificial_ratio <= 15.0 else "fail"
    elif denominator.size and he.size >= denominator.size and ce.size >= denominator.size:
        artificial_ratio = 0.0
        artificial_status = "pass"
    else:
        artificial_ratio = None
        artificial_status = "not_evaluated"
    checks.append(
        _check(
            "hourglass_plus_contact_energy",
            artificial_status,
            artificial_ratio,
            "<= 15%",
            "Combined hourglass and contact energy is checked against total energy.",
            "Explicit-solver computation checks",
        )
    )

    added_mass_pct = _array(raw.get("added_mass_pct"))
    mass_kg = _array(raw.get("mass_kg"))
    added_mass_kg = _array(raw.get("added_mass_kg"))
    if not np.isfinite(added_mass_pct).any() and added_mass_kg.size == mass_kg.size:
        # Native total mass includes artificial mass, including at the first sample.
        original_mass = mass_kg - added_mass_kg
        valid = np.isfinite(original_mass) & np.isfinite(added_mass_kg) & (original_mass > 0.0)
        added_mass_pct = 100.0 * added_mass_kg[valid] / original_mass[valid]
    values = added_mass_pct[np.isfinite(added_mass_pct)]
    engine_ratio = measurement_meta.get("engine_added_mass_ratio")
    mass_error_pct = (
        max(0.0, float(np.max(values))) if values.size
        else 100.0 * engine_ratio if engine_ratio is not None
        else None
    )
    mass_status = _threshold_status(mass_error_pct, 1.0, 3.0) if mass_error_pct is not None else "not_evaluated"
    checks.append(
        _check(
            "added_mass",
            mass_status,
            mass_error_pct,
            "<= 1% pass; <= 3% warning",
            "Peak solver-reported added mass, relative to the original system mass.",
            "Explicit-solver nodal time-step and results-checking practice",
        )
    )

    timestep = _array(raw.get("timestep_ms"))
    positive_dt = timestep[np.isfinite(timestep) & (timestep > 0.0)]
    if positive_dt.size:
        reference_dt = max(float(positive_dt[0]), 1.0e-15)
        dt_ratio = float(np.min(positive_dt) / reference_dt)
        dt_status = "pass" if dt_ratio >= 0.1 else "warning"
    else:
        dt_ratio = None
        dt_status = "not_evaluated"
    checks.append(
        _check(
            "time_step_evolution",
            dt_status,
            dt_ratio,
            "minimum / initial >= 0.10",
            "A severe time-step collapse can indicate unstable element distortion.",
            "Explicit-solver computation checks",
        )
    )

    structural_mass = float(
        metrics.get("structural_mass_kg")
        or measurement_meta.get("structural_mass_kg")
        or 0.0
    )
    impactor_mass = float(measurement_meta.get("impactor_mass_kg") or 0.0)
    effective_moving_mass = float(
        metrics.get("effective_moving_mass_kg")
        or (
            structural_mass + impactor_mass
            if scenario == "moving_body_fixed_wall"
            else impactor_mass
        )
    )

    fd_energy = float(metrics.get("force_displacement_energy_kJ") or 0.0)
    absorbed = float(metrics.get("absorbed_energy_kJ") or 0.0)
    if prescribed_wall and ke.size and ie.size:
        n_e = min(ke.size, ie.size)
        mech = ke[:n_e] + ie[:n_e]
        if rke.size >= n_e:
            mech = mech + rke[:n_e]
        transferred = abs(float(mech[-1] - mech[0]))
    elif (
        not prescribed_wall
        and effective_moving_mass > 0.0
        and metrics.get("impactor_kinetic_energy_loss_kJ") is not None
    ):
        transferred = float(metrics["impactor_kinetic_energy_loss_kJ"])
    else:
        transferred = absorbed
    if max(abs(fd_energy), abs(transferred)) > 1.0e-9:
        energy_consistency_pct = (
            100.0 * abs(fd_energy - transferred) / max(abs(fd_energy), abs(transferred))
        )
        consistency_status = _threshold_status(energy_consistency_pct, 10.0, 20.0)
    else:
        energy_consistency_pct = None
        consistency_status = "not_evaluated"
    checks.append(
        _check(
            "work_energy_consistency",
            consistency_status,
            energy_consistency_pct,
            "<= 10% pass; <= 20% warning",
            (
                "Net area under force-displacement (subtracting elastic rebound) is "
                "compared with the moving mass's centre-of-mass kinetic-energy loss "
                "(or total mechanical energy change for a prescribed-speed wall)."
            ),
            "Work-energy theorem and PyLCSS consistency policy",
        )
    )

    impulse = float(metrics.get("force_impulse_N_s") or 0.0)
    delta_v = float(metrics.get("delta_v_m_s") or 0.0)
    if prescribed_wall:
        momentum_error_pct = None
        momentum_status = "pass"
        momentum_limit = "not applicable to a massless prescribed-speed wall"
    elif (
        effective_moving_mass > 0.0
        and max(abs(impulse), effective_moving_mass * abs(delta_v)) > 1.0e-9
    ):
        momentum_delta = effective_moving_mass * abs(delta_v)
        momentum_error_pct = (
            100.0
            * abs(impulse - momentum_delta)
            / max(abs(impulse), abs(momentum_delta))
        )
        momentum_status = _threshold_status(momentum_error_pct, 5.0, 15.0)
        momentum_limit = "<= 5% pass; <= 15% warning"
    else:
        momentum_error_pct = None
        momentum_status = "not_evaluated"
        momentum_limit = "<= 5% pass; <= 15% warning"
    checks.append(
        _check(
            "impulse_momentum_consistency",
            momentum_status,
            momentum_error_pct,
            momentum_limit,
            (
                "Momentum closure is not applicable to a massless "
                "prescribed-speed wall."
                if prescribed_wall
                else "Rigid-wall impulse is compared with total moving-mass momentum change."
            ),
            "Impulse-momentum theorem",
        )
    )

    checks.append(_filter_suitability_check(metrics, processing, prescribed_wall))
    checks.append(_event_completion_check(metrics, prescribed_wall))

    checks.append(
        _check(
            "physical_benchmark", "unverified", None, "correlation to a physical impact test",
            "No physical impact test correlation is attached to this run.",
            "PyLCSS crash benchmark policy",
        )
    )
    overall = assessment_status(str(check["status"]) for check in checks)
    numerical_checks = [
        check for check in checks
        if check["id"] not in _PHYSICAL_CHECK_IDS | _MEASUREMENT_CHECK_IDS
    ]
    numerical_status = assessment_status(
        str(check["status"]) for check in numerical_checks
    )
    # Whether the event length and filter classes suit the reported KPIs; a
    # sound solution can still be cut short or filtered too hard.
    measurement_status = assessment_status(
        str(check["status"]) for check in checks if check["id"] in _MEASUREMENT_CHECK_IDS
    )
    physical_validation_status = assessment_status(
        str(check["status"]) for check in checks if check["id"] in _PHYSICAL_CHECK_IDS
    )
    failed = [check["id"] for check in checks if check["status"] == "fail"]
    warned = [check["id"] for check in checks if check["status"] == "warning"]
    unavailable = [
        check["id"]
        for check in checks
        if check["status"] in {"not_evaluated", "unverified"}
    ]
    return {
        "schema": "pylcss.crash.quality",
        "schema_version": "1.2.0",
        "status": overall,
        "numerical_status": numerical_status,
        "measurement_status": measurement_status,
        "physical_validation_status": physical_validation_status,
        "ml_eligible": overall == "pass" and physical_validation_status == "pass",
        "checks": checks,
        "failed_checks": failed,
        "warning_checks": warned,
        "unavailable_checks": unavailable,
        "energy_balance_max_error": (
            energy_error_pct / 100.0 if energy_error_pct is not None else None
        ),
        "hourglass_energy_ratio": (
            hourglass_ratio / 100.0 if hourglass_ratio is not None else None
        ),
        "contact_hourglass_energy_ratio": (
            artificial_ratio / 100.0 if artificial_ratio is not None else None
        ),
        "added_mass_ratio": (
            mass_error_pct / 100.0 if mass_error_pct is not None else None
        ),
        "summary": (
            f"{overall.upper()}: {len(failed)} failed, {len(warned)} warning, {len(unavailable)} unavailable "
            f"checks out of {len(checks)}."
        ),
    }
