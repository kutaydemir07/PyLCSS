# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The numbers that a finite element analysis answers, in one place for the screen and the report."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.cae.user_interface.cad.result_fields import ply_label
from pylcss.cae.user_interface.cad.result_presentation import factor_value, metric_value
from pylcss.translation import percentage, tr, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import dotted


@dataclass(frozen=True)
class Quantity:
    """One result: "Maximum von Mises stress", "101 MPa", "at the edge of a support"."""

    label: str
    text: str
    note: str = ""  # When, where or by which criterion.
    meaning: str = ""  # Shown when the mouse rests on it.
    main: bool = True  # Shown beside the model; the others only in the tables.
    alert: bool = False  # The part fails, or the loads and the reactions are not in balance.


# Percent. Above it the mesh is too coarse at the maximum stress.
STRESS_ERROR_LIMIT = 5.0


def stress_error(data: Mapping[str, Any]) -> float | None:
    """The error of the maximum stress in percent, when a finer mesh is worth it.

    Where the stress has no limit a finer mesh does not help, and a mesh convergence check knows more.
    """
    if data.get("mesh_convergence"):
        return None
    error = float(data.get("peak_stress_error_pct") or 0.0)
    return error if error >= STRESS_ERROR_LIMIT and not data.get("singular_peak") else None


def fea_quantities(data: Mapping[str, Any]) -> list[Quantity]:
    """The results of one load case or of the envelope, the most important one first."""
    if str(data.get("type") or "") == "modal":
        return _modal_quantities(data)
    factor = _buckling_factor(data) if data.get("analysis_type") == "Linear Buckling" else None
    found = [factor, _safety_factor(data), *_peaks(data)]
    if factor is None:
        found.append(_buckling_factor(data))
    found += [
        *_contact_and_wear(data),
        *_thermal(data),
        _complex_frequency(data),
        _value(tr("Strain energy"), data.get("strain_energy"), "N·mm", main=False),
        _value(tr("Error estimate at the maximum stress"), data.get("peak_stress_error_pct"), "%", main=False,
               meaning=tr("Estimated from the jumps of the strain between elements (Zienkiewicz-Zhu).")),
        *_balance(data),
        _value(tr("Volume"), data.get("volume"), "mm³", main=False),
        _value(tr("Mass"), data.get("mass"), "kg", 1000.0),
    ]
    return [quantity for quantity in found if quantity is not None]


def _value(label: str, value: Any, unit: str = "", scale: float = 1.0, **rest: Any) -> Quantity | None:
    return None if value is None else Quantity(label, metric_value(value, unit, scale), **rest)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def maximum(data: Mapping[str, Any], scalar: str, field: str = "", *, vector: bool = False) -> float | None:
    """A maximum that the solver stored, or the largest value of its field."""
    if data.get(scalar) is not None:
        return float(data[scalar])
    values = data.get(field)
    if values is None or not np.size(values):
        return None
    values = np.asarray(values, dtype=float)
    if vector:
        values = np.linalg.norm(values.reshape(-1, 3), axis=1)
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else None


def _place(data: Mapping[str, Any], key: str) -> str:
    """At which time, frequency or load step the value was reached."""
    label = _mapping(_mapping(data.get("peak_increments")).get(key)).get("label")
    return tr("At {place}", place=tr_message(label)) if label else ""


def _is_amplitude(data: Mapping[str, Any], key: str) -> bool:
    return _mapping(_mapping(data.get("peak_increments")).get(key)).get("kind") == "frequency"


def _peaks(data: Mapping[str, Any]) -> list[Quantity | None]:
    """Stress, displacement and plastic strain, with the place or the load case of the maximum."""
    singular = _mapping(data.get("singular_peak"))
    site = {"support": tr("At the edge of a support"), "inner edge": tr("At a sharp inner edge")}.get(singular.get("site"))
    stress_note = [tr_name(data.get("peak_stress_case") or ""), _place(data, "peak_stress_nodal"), site]
    displacement_note = [tr_name(data.get("peak_displacement_case") or ""), _place(data, "peak_displacement")]
    ranges = data.get("material_stress_ranges")
    stresses = _ply_stresses(ranges) if ranges else [
        _value(
            tr("Maximum von Mises stress amplitude") if _is_amplitude(data, "peak_stress_nodal")
            else tr("Maximum von Mises stress"),
            maximum(data, "peak_stress_nodal", "stress"), "MPa", note=dotted(*stress_note),
            meaning=tr("The stress there rises with every refinement of the mesh.") if site else "")]
    return [
        *stresses,
        _value(
            tr("Maximum displacement amplitude") if _is_amplitude(data, "peak_displacement")
            else tr("Maximum displacement"),
            maximum(data, "peak_displacement", "displacement", vector=True), "mm",
            note=dotted(*displacement_note)),
        _value(tr("Maximum equivalent plastic strain"), data.get("peak_plastic_strain"),
               note=_place(data, "peak_plastic_strain")),
    ]


def _safety_factor(data: Mapping[str, Any]) -> Quantity | None:
    factor = data.get("minimum_yield_safety_factor", data.get("min_safety_factor"))
    basis = str(data.get("safety_factor_basis") or "Von Mises (Ductile)")
    if factor is None:
        return None
    text, fails = factor_value(factor), float(factor) < 1.0
    if basis.startswith("Von Mises"):
        return Quantity(tr("Minimum yield safety factor"), text, alert=fails,
                        meaning=tr("Yield strength divided by the maximum stress."))
    if basis.startswith("Maximum Principal"):
        meaning = tr("Tensile strength divided by the largest principal stress.")
    elif basis.startswith("Mohr"):
        meaning = tr("Mohr-Coulomb: tension against the tensile strength plus compression against the compressive strength.")
    else:
        meaning = tr("Factor on the load at which the criterion is reached.")
    notes = [shown_value(basis)]
    ply, angles = data.get("critical_ply"), data.get("ply_angles") or []
    if ply and ply <= len(angles):
        notes.append(ply_label(ply, angles[ply - 1]))
    return Quantity(tr("Minimum safety factor"), text, note=dotted(*notes), meaning=meaning, alert=fails)


def _ply_stresses(ranges: Mapping[str, Any]) -> list[Quantity]:
    """Lowest and highest stress along and across the fibers and the shear between them."""
    return [Quantity(tr("Stress {directions}", directions=name),
                     tr("{lowest} to {highest} MPa", lowest=metric_value(low), highest=metric_value(high)),
                     meaning=meaning)
            for (name, (low, high)), meaning in zip(ranges.items(), (
                tr("Along direction 1 of the material"), tr("Along direction 2 of the material"),
                tr("Shear in the plane of the directions 1 and 2")))]


def _buckling_factor(data: Mapping[str, Any]) -> Quantity | None:
    factor = (data.get("buckling_factors") or [{}])[0].get("factor")
    return _value(tr("Buckling load factor"), factor, note=tr("Mode {mode}", mode=1),
                  alert=factor is not None and 0.0 < float(factor) < 1.0,
                  meaning=tr("Factor on the applied loads at which the part buckles."))


def _complex_frequency(data: Mapping[str, Any]) -> Quantity | None:
    modes = data.get("complex_eigenvalues") or [{}]
    return _value(tr("Frequency"), modes[0].get("freq_hz_real"), "Hz", note=tr("Mode {mode}", mode=1))


def _contact_and_wear(data: Mapping[str, Any]) -> list[Quantity | None]:
    return [
        _value(tr("Maximum contact pressure"), maximum(data, "", "contact_pressure_mpa"), "MPa"),
        _value(tr("Maximum contact shear stress"), maximum(data, "", "contact_shear_mpa"), "MPa"),
        _value(tr("Maximum contact slip"), maximum(data, "", "contact_slip_mm"), "mm"),
        _value(tr("Maximum wear depth"), maximum(data, "max_wear_depth", "wear_depth"), "mm"),
    ]


def _thermal(data: Mapping[str, Any]) -> list[Quantity | None]:
    return [
        _value(tr("Maximum temperature"), data.get("max_temperature"), "°C", note=_place(data, "max_temperature")),
        _value(tr("Minimum temperature"), data.get("min_temperature"), "°C", note=_place(data, "min_temperature")),
        _value(tr("Maximum heat flux"), data.get("peak_heat_flux"), "kW/m²", note=_place(data, "peak_heat_flux")),
    ]


# Loads and reactions that differ by less are in balance.
_BALANCE_LIMIT_PCT = 1.0


def _balance(data: Mapping[str, Any]) -> list[Quantity | None]:
    """What the loads and the reactions leave over. Beside the model only when it is too much."""
    found = []
    for label, key in ((tr("Force equilibrium error"), "equilibrium_error_pct"),
                       (tr("Moment equilibrium error"), "moment_equilibrium_error_pct")):
        error = data.get(key)
        too_much = error is not None and float(error) >= _BALANCE_LIMIT_PCT
        found.append(_value(label, error, "%", main=too_much, alert=too_much,
                            meaning=tr("Sum of the loads and the reactions as a share of the loads.")))
    return found


def _modal_quantities(data: Mapping[str, Any]) -> list[Quantity]:
    modes = [mode for mode in data.get("modes") or [] if mode.get("frequency_hz") is not None]
    found = []
    if modes:
        found.append(_value(tr("Lowest natural frequency"), modes[0]["frequency_hz"], "Hz",
                            note=tr("Mode {mode}", mode=modes[0]["mode"])))
    if any(mode.get("effective_mass_pct") for mode in modes):
        shares = [(list(mode.get("effective_mass_pct") or []) + [0.0] * 3)[:3] for mode in modes]
        found.append(Quantity(
            tr("Effective mass in X, Y, Z"),
            ", ".join(percentage(f"{share:.0f}%") for share in np.sum(np.asarray(shares, dtype=float), axis=0)),
            meaning=tr("Share of the mass that moves in each direction in the modes found.")))
    mass = data.get("mass")
    if mass is None and np.size(data.get("modal_mass_totals") or []):
        mass = float(np.max(np.asarray(data["modal_mass_totals"], dtype=float)[:3]))
    found.append(_value(tr("Mass"), mass, "kg", 1000.0))
    return [quantity for quantity in found if quantity is not None]
