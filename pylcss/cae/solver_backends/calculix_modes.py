# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Natural frequencies, buckling factors and their mode shapes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_increments import BUCKLING_MODE, MODE
from pylcss.cae.solver_backends.calculix_steps import Step

_MASS_COLUMNS = ("participation", "effective_mass", "effective_mass_pct")


def check_modes(result: dict[str, Any], steps: list[Step]) -> None:
    """Refuse modes that mean nothing, and say when the frequency range may hold more than were found."""
    if any(step.step_type == "Complex Frequency" for step in steps):
        return  # A spin above the critical speed has unstable modes until the Coriolis forces join them.
    rows = result.get("eigenvalues") or []
    _refuse_negative_eigenvalues(rows, loaded=any(step.perturbation for step in steps))
    modal = [step for step in steps if step.step_type == "Modal"]
    if not modal:
        return
    step, count = modal[-1], modal[-1].num_modes
    low, high = step.min_freq_hz, step.max_freq_hz
    limited = low > 0.0 or high > 0.0
    if not rows:
        raise SolverBackendError(
            f"None of the {count} lowest modes lies between {low:g} and {high or math.inf:g} Hz. "
            "Raise the number of modes or widen the frequency range."
            if limited else f"CalculiX found no natural frequencies. Solver files: {result['work_dir']}")
    if limited:
        # CalculiX finds the lowest modes and leaves out those outside the range. The range holds
        # every mode only when one above it was found. The shares of the mass count the others too.
        result.pop("modal_mass_fractions", None)
        if high > 0.0 and rows[-1]["mode"] >= count and rows[-1]["frequency_hz"] < high:
            result["warnings"].append(
                f"All {count} modes up to {rows[-1]['frequency_hz']:.1f} Hz lie in the frequency range, so it may "
                "hold more. Raise the number of modes to find them.")


def _refuse_negative_eigenvalues(rows: list[dict[str, Any]], *, loaded: bool) -> None:
    """The stiffness and the mass are positive, unless a load makes the part unstable."""
    if not rows:
        return
    highest = max(math.sqrt(abs(row["eigenvalue"])) for row in rows) / (2.0 * math.pi)
    round_off = max(0.1, 1e-3 * highest)
    for row in rows:
        value = row["eigenvalue"]
        if value < 0.0 and math.sqrt(-value) / (2.0 * math.pi) > round_off:
            raise SolverBackendError(
                f"Mode {row['mode']} has a negative eigenvalue ({value:.4g} rad²/s²): "
                + ("the load is above the load at which the part buckles. Reduce it or run a linear buckling analysis."
                   if loaded else "the frequencies are wrong. Check the mesh for inverted or collapsed elements."))


def mode_shapes(result: dict[str, Any], increments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The mode shapes among the *increments*, with the numbers and values that CalculiX lists them under."""
    modes: list[dict[str, Any]] = []
    without_shape: list[str] = []
    for kind, table, value_key in (
        (MODE, result.get("eigenvalues") or [], "frequency_hz"),
        (BUCKLING_MODE, result.get("buckling_factors") or [], "factor"),
    ):
        shapes = [snap for snap in increments if snap.get("kind") == kind and snap.get("displacement") is not None]
        listed = len(table) == len(shapes)
        for order, snap in enumerate(shapes):
            row = table[order] if listed else {}
            number = int(row.get("mode") or order + 1)
            if any(mode["mode"] == number for mode in modes):
                number = max(mode["mode"] for mode in modes) + 1
            value = float(row.get(value_key, snap.get("time", 0.0)))
            shape = snap["displacement"]
            if not np.isfinite(shape).all():  # Seen in a Coriolis step of parts in contact.
                without_shape.append(f"{number} ({value:.5g} Hz)")
                continue
            peak = float(np.max(np.linalg.norm(shape, axis=1))) if shape.size else 0.0
            mode: dict[str, Any] = {"mode": number, "displacement": shape.ravel(), "peak_displacement": peak}
            if kind == BUCKLING_MODE:
                mode["buckling_factor"] = value
            else:
                mode.update(
                    frequency_hz=value, frequency_rad_s=2.0 * np.pi * value,
                    period_s=1.0 / value if value > 1e-9 else None,
                    **{name: row[name] for name in _MASS_COLUMNS if name in row},
                )
            modes.append(mode)
    if without_shape:
        result["warnings"].append(
            f"CalculiX found no shape for mode {', '.join(without_shape)}, so the list leaves it out.")
    return modes
