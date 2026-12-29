# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Turn the CalculiX fields of a study into its engineering results.

The fields go to the nodes the result is shown on, load increments are told from mode shapes, and
the peaks over all increments, the volume, the mass, the strain energy and the safety factor follow.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import (
    BUCKLING_PRELOAD,
    FREQUENCY,
    PHYSICAL_KINDS,
    STATIC,
    increment_label,
    increment_peaks,
)
from pylcss.cae.solver_backends.calculix_modes import mode_shapes
from pylcss.cae.solver_backends.calculix_post import activate_result_increment
from pylcss.cae.solver_backends.calculix_result_nodes import result_nodes
from pylcss.cae.solver_backends.calculix_strength import failure_criterion, safety_factors
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart, shell_plies
from pylcss.cae.solver_backends.material_directions import (
    cell_plies,
    critical_ply,
    is_composite,
    material_axes,
    stress_ranges,
)

MODE_SHAPE_ANALYSES = frozenset({"Modal", "Complex Frequency"})


def finish_study_result(
    result: dict[str, Any], model: DeckModel, volumes: list[np.ndarray | None], *,
    hidden_steps: int, active_mode: int = 1, deformation_scale: Any = "Auto",
) -> None:
    """Complete the *result* of :func:`run_calculix` in place.

    The peaks cover every load increment, time step and frequency; the fields shown are those of the
    last increment of a static analysis, and of the increment with the peak stress in a time or
    frequency one. ``volumes`` are the nodal volumes of the parts; ``hidden_steps`` counts the leading
    steps that only prepare the others.
    """
    parts, expanded = model.parts, model.has_sections
    solver_nodes = len(result["nodes"])
    nodes = result_nodes(result, parts, expanded)
    increments = [snap for snap in result["increments"] if int(snap.get("deck_step") or 1) > hidden_steps]
    for snap in increments:
        nodes.place(snap, solver_nodes, parts)
    result["stress_location"] = "expanded_section" if expanded else "nodal_extrapolated"
    if expanded:
        result["structural_elements"] = " + ".join(dict.fromkeys(etype for part in parts for etype, _cells in part.blocks))

    modes = mode_shapes(result, increments)
    for snap in increments:
        if snap.get("kind") == BUCKLING_PRELOAD:
            snap["label"] = increment_label(snap)
            snap["kind"] = STATIC
    # A mode shape is no state of the part: it stays out of the increments.
    increments = result["increments"] = [snap for snap in increments if snap.get("kind") in PHYSICAL_KINDS]

    _add_volume_and_mass(result, parts, volumes)
    axes, plies = material_axes(result, parts, nodes.owned), cell_plies(result, parts)
    if axes is not None:
        result["material_axes"] = axes
    if plies is not None:
        result["cell_plies"] = plies
        result["ply_angles"] = [
            float(ply.get("angle") or 0.0) for part in parts if part.kind == "shell" for ply in shell_plies(part.mesh)]
    if increments:
        factors = _add_safety_factors(result, parts, nodes.owned)
        if "volume" in result and all(part.kind == "solid" for part in parts):
            _add_strain_energy(increments, volumes, nodes.owned)
        _add_peaks(result, parts, factors)
        if len(parts) > 1 and not expanded:
            result["components"] = _part_rows(parts, volumes, nodes.owned, increments, factors)
        _show_an_increment(result, deformation_scale)
    if modes:
        _add_modes(result, modes, active_mode, deformation_scale)


def _add_volume_and_mass(result: dict[str, Any], parts: list[DeckPart], volumes: list[np.ndarray | None]) -> None:
    if any(volume is None for volume in volumes):
        return
    result["volume"] = float(sum(volume.sum() for volume in volumes))
    densities = [float(part.material.get("rho") or 0.0) for part in parts]
    if all(density > 0.0 for density in densities):
        result["mass"] = float(sum(volume.sum() * rho for volume, rho in zip(volumes, densities)))


def _add_safety_factors(
    result: dict[str, Any], parts: list[DeckPart], owned: list[np.ndarray],
) -> list[list[float | None]]:
    """Give every increment its safety factor. Returns the smallest one of each part, by increment."""
    axes, notes = result.get("material_axes"), {}
    factors: list[list[float | None]] = []
    for snap in result["increments"]:
        # The harmonic stress leaves out the static load it swings about.
        field, smallest = (None, []) if snap.get("kind") == FREQUENCY else safety_factors(
            snap, parts, owned, axes, notes)
        if field is not None:
            snap["safety_factor"] = field
        factors.append(smallest)
    result["warnings"].extend(f"{name}: {note}" for name, note in notes.items())
    listed = [value for row in factors for value in row if value is not None]
    if listed:
        result["min_safety_factor"] = min(listed)
        result["safety_factor_basis"] = ", ".join(dict.fromkeys(failure_criterion(part.material) for part in parts))
    return factors


def _add_strain_energy(
    increments: list[dict[str, Any]], volumes: list[np.ndarray | None], owned: list[np.ndarray],
) -> None:
    for snap in increments:
        energy = snap.get("ener")
        if "strain_energy" not in snap and energy is not None and energy.size:
            snap["strain_energy"] = float(sum(np.dot(volume, energy[mine]) for volume, mine in zip(volumes, owned)))


def _add_peaks(result: dict[str, Any], parts: list[DeckPart], factors: list[list[float | None]]) -> None:
    increments = result["increments"]
    peaks, places = increment_peaks(increments)
    result.update(peaks)
    # A static analysis that ends at its peak needs no remark.
    result["peak_increments"] = {
        key: place for key, place in places.items()
        if not (place["kind"] == STATIC and place["increment"] == len(increments) - 1)
    }
    if all(is_composite(part) for part in parts):
        result["material_stress_ranges"] = stress_ranges(result)
    if "cell_plies" in result:
        result["critical_ply"] = critical_ply(result)
    if len(parts) == 1 and not is_composite(parts[0]) and not any(snap.get("kind") == FREQUENCY for snap in increments):
        result["yield_strength"] = float(parts[0].material.get("yield_strength") or 0.0)


def _show_an_increment(result: dict[str, Any], deformation_scale: Any) -> None:
    """Take the fields of the last static increment, or of the one with the peak stress, as those of the result."""
    increments = result["increments"]
    last, shown = increments[-1], len(increments) - 1
    if any(snap.get("kind") != STATIC for snap in increments):
        shown = result["peak_increments"].get("peak_stress_nodal", {}).get("increment", shown)
    if len(increments) > 1:
        step_count = len({snap.get("analysis_step") for snap in increments})
        for snap in increments:
            snap.setdefault("label", increment_label(snap, step_count))
    for key in ("compliance", "strain_energy"):
        if last.get("kind") == STATIC and last.get(key) is not None:
            result[key] = last[key]
    result.update(activate_result_increment(result, shown))
    largest = float(result.get("peak_displacement") or 0.0)
    result["auto_deformation_scale"] = (
        float(np.clip(0.05 * _span(result) / largest, 1.0, 200.0)) if largest > 1e-9 else 1.0)
    result["deformation_scale"] = _chosen_scale(deformation_scale, result["auto_deformation_scale"])


def _add_modes(
    result: dict[str, Any], modes: list[dict[str, Any]], active_mode: int, deformation_scale: Any,
) -> None:
    """Add the modes, and make the *active* one what a modal result shows."""
    result["modes"] = modes
    result["mode_displacements_flat"] = {mode["mode"]: mode["displacement"] for mode in modes}
    frequencies = [mode["frequency_hz"] for mode in modes if "frequency_hz" in mode]
    if frequencies:
        result["modal_frequencies_hz"] = frequencies
    active = next((mode for mode in modes if mode["mode"] == active_mode), modes[0])
    if result["analysis_type"] == "Linear Buckling":
        # The fields are those under the applied load; the mode is the view opened first.
        result["visualization_mode"] = f"Mode {active['mode']} (BLF={active['buckling_factor']:.3g})"
    if result["analysis_type"] not in MODE_SHAPE_ANALYSES:
        return
    peak = active["peak_displacement"]
    auto_scale = 0.05 * _span(result) / peak if peak > 0.0 else 1.0
    result.update(
        type="modal",
        active_mode=active["mode"],
        displacement=active["displacement"],
        displacement_xyz=active["displacement"].reshape(-1, 3),
        peak_displacement=peak,
        frequency_hz=active["frequency_hz"],
        num_modes=len(modes),
        frequencies_hz=frequencies,
        auto_deformation_scale=auto_scale,
        deformation_scale=_chosen_scale(deformation_scale, auto_scale),
        visualization_mode=f"Mode {active['mode']} ({active['frequency_hz']:.1f} Hz)",
    )


def _span(result: dict[str, Any]) -> float:
    """Largest side of the bounding box of the model (mm)."""
    return max(float(np.max(np.ptp(np.asarray(result["mesh"].p, dtype=float), axis=1))), 1e-9)


def _chosen_scale(requested: Any, automatic: float) -> float:
    """The factor of the drawn deformation: a number such as ``10x``, or the automatic one."""
    try:
        value = float(str(requested or "").strip().lower().removesuffix("x"))
    except ValueError:
        return automatic
    return value if math.isfinite(value) and value > 0.0 else automatic


def _part_rows(
    parts: list[DeckPart], volumes: list[np.ndarray | None], owned: list[np.ndarray],
    increments: list[dict[str, Any]], factors: list[list[float | None]],
) -> list[dict[str, Any]]:
    """Table of the parts of an assembly with their peaks over all increments."""
    table = []
    for index, (part, volume, rows) in enumerate(zip(parts, volumes, owned)):
        peaks, _places = increment_peaks([
            {key: value[rows] if isinstance(value, np.ndarray) and key in
             ("von_mises", "displacement", "displacement_imag") else value for key, value in snap.items()
             if key in ("kind", "time", "von_mises", "displacement", "displacement_imag")}
            for snap in increments
        ])
        smallest = [row[index] for row in factors if row and row[index] is not None]
        total = float(volume.sum()) if volume is not None else 0.0
        table.append({
            "name": part.name,
            "material": str(part.material.get("name") or "Material"),
            "nodes": part.node_count,
            "elements": part.element_count,
            "volume_mm3": total,
            "mass_tonne": total * float(part.material.get("rho") or 0.0),
            "peak_displacement_mm": peaks.get("peak_displacement"),
            "peak_stress_mpa": peaks.get("peak_stress_nodal"),
            "yield_safety_factor": min(smallest) if smallest else None,
            "safety_factor_basis": failure_criterion(part.material),
        })
    return table
