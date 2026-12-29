# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What each CalculiX result increment holds, and the peaks over all of them.

A result file mixes load increments, time steps, frequencies of a harmonic
sweep and mode shapes. Only the first three hold physical stress and
displacement: a mode shape has no absolute size.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

# Kinds of an increment. The physical ones take part in peak values.
STATIC, TIME, FREQUENCY = "static", "time", "frequency"
MODE, BUCKLING_MODE, BUCKLING_PRELOAD = "mode", "buckling mode", "buckling preload"
PHYSICAL_KINDS = frozenset({STATIC, TIME, FREQUENCY})

_PROCEDURE_KINDS = {
    "STATIC": STATIC,
    "VISCO": STATIC,
    "DYNAMIC": TIME,
    "MODAL DYNAMIC": TIME,
    "HEAT TRANSFER": TIME,
    "COUPLED TEMPERATURE-DISPLACEMENT": TIME,
    "UNCOUPLED TEMPERATURE-DISPLACEMENT": TIME,
    "STEADY STATE DYNAMICS": FREQUENCY,
    "FREQUENCY": MODE,
    "COMPLEX FREQUENCY": MODE,
    "BUCKLE": BUCKLING_MODE,
}
SHORT_TIME_S = 0.1  # below it times are given in milliseconds
# FRD ICTYPE of an increment whose step is unknown.
_ICTYPE_KINDS = {0: STATIC, 1: TIME, 2: MODE, 4: BUCKLING_MODE}


class DeckStep(NamedTuple):
    """Kind of one ``*STEP`` and the time it runs over (0 without a time)."""

    period: float
    kind: str


def read_deck_steps(deck_text: str) -> list[DeckStep]:
    """The analysis steps of a CalculiX input deck, in order."""
    steps: list[DeckStep] = []
    inside = False
    lines = [line.strip() for line in deck_text.splitlines()]
    for index, line in enumerate(lines):
        if not line.startswith("*") or line.startswith("**"):
            continue
        words = [" ".join(word.split()) for word in line[1:].upper().split(",")]
        if words[0] == "STEP":
            inside = True
            steps.append(DeckStep(0.0, STATIC))
        elif words[0] == "END STEP":
            inside = False
        elif inside and words[0] in _PROCEDURE_KINDS:
            kind = _PROCEDURE_KINDS[words[0]]
            if kind == TIME and "STEADY STATE" in words:
                kind = STATIC
            period = 0.0
            if kind in (STATIC, TIME):
                # initial increment, step time, ...; without a data line 1.
                data = next((text for text in lines[index + 1:] if text and not text.startswith("**")), "*")
                values = [] if data.startswith("*") else data.split(",")
                try:
                    period = float(values[1]) if len(values) > 1 and values[1].strip() else 1.0
                except ValueError:
                    period = 1.0
            steps[-1] = DeckStep(period, kind)
    return steps


def classify_increments(increments: list[dict[str, Any]], steps: list[DeckStep]) -> None:
    """Set the ``kind`` of every increment from the deck step that wrote it.

    A ``*BUCKLE`` step first writes the static solution under its loads, at
    time zero, and then the mode shapes.
    """
    previous_step = None
    for snap in increments:
        number = int(snap.get("deck_step") or 0)
        if 1 <= number <= len(steps):
            kind = steps[number - 1].kind
        else:
            kind = _ICTYPE_KINDS.get(int(snap.get("ictype", 0)), STATIC)
            if kind == TIME and "displacement_imag" in snap:
                kind = FREQUENCY
        if kind == BUCKLING_MODE and number != previous_step and float(snap.get("time", 0.0)) == 0.0:
            kind = BUCKLING_PRELOAD
        snap["kind"] = kind
        previous_step = number


def cycle_peak(real_square: np.ndarray, imag_square: np.ndarray, product: np.ndarray) -> np.ndarray:
    """Largest size of ``Re cos(wt) - Im sin(wt)`` over a cycle.

    *real_square*, *imag_square* and *product* are the squared sizes of both
    parts and their scalar product. The root of the sum of squares would be
    an upper bound: components out of phase do not peak together.
    """
    mean = 0.5 * (real_square + imag_square)
    return np.sqrt(np.maximum(mean + np.hypot(0.5 * (real_square - imag_square), product), 0.0))


def displacement_amplitude(real: np.ndarray, imag: np.ndarray | None = None) -> np.ndarray:
    """Displacement magnitude; for a harmonic response the largest over a cycle."""
    real = np.asarray(real, dtype=float)
    if imag is None or np.shape(imag) != real.shape:
        return np.linalg.norm(real, axis=1)
    imag = np.asarray(imag, dtype=float)
    return cycle_peak(np.sum(real**2, axis=1), np.sum(imag**2, axis=1), np.sum(real * imag, axis=1))


def nodal_values(snap: dict[str, Any], field_key: str) -> np.ndarray | None:
    """Values of *field_key* at the nodes; ``displacement_mag`` is the displacement amplitude."""
    if field_key == "displacement_mag" and field_key not in snap:
        if snap.get("displacement") is None:
            return None
        return displacement_amplitude(snap["displacement"], snap.get("displacement_imag"))
    value = snap.get(field_key)
    return None if value is None else np.asarray(value, dtype=float)


def physical_increments(increments: list[dict[str, Any]]) -> list[int]:
    """Indices of the increments that hold physical fields rather than a mode shape."""
    return [
        index for index, snap in enumerate(increments)
        if snap.get("kind", _ICTYPE_KINDS.get(int(snap.get("ictype", 0)), STATIC)) in PHYSICAL_KINDS
    ]


# Result key, increment field and whether the peak is the largest value.
_PEAKS = (
    ("peak_stress_nodal", "von_mises", True),
    ("peak_displacement", "displacement_mag", True),
    ("peak_plastic_strain", "peeq", True),
    ("max_temperature", "temperature", True),
    ("min_temperature", "temperature", False),
    ("peak_heat_flux", "heat_flux_mag", True),
)


def increment_label(snap: dict[str, Any], steps: int = 1) -> str:
    """Where an increment lies: a frequency, a time, a share of its step or a mode.

    With several *steps* it starts with the name of its step.
    """
    value = float(snap.get("time", 0.0))
    kind = snap.get("kind")
    if kind == FREQUENCY:
        return f"{value:.4g} Hz"
    if kind == MODE:
        return f"mode shape, {value:.5g} Hz"
    if kind == BUCKLING_MODE:
        return f"buckling mode, factor {value:.4g}"
    if kind == BUCKLING_PRELOAD:
        return "applied load of the buckling step"
    name, share = snap.get("step_name") if steps > 1 else None, float(snap.get("step_share", 1.0))
    if name and kind != TIME and share == 1.0:
        return str(name)
    time = f"{value:.4g} s" if value >= SHORT_TIME_S or not value else f"{1000.0 * value:.4g} ms"
    place = f"t = {time}" if kind == TIME else f"{100.0 * share:.3g}% of the step"
    return f"{name}, {place}" if name else place


def increment_peaks(
    increments: list[dict[str, Any]], node_count: int | None = None
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Peak values over all physical increments, and the increment of each peak."""
    indices = physical_increments(increments)
    step_count = len({increments[index].get("analysis_step") for index in indices})
    peaks: dict[str, float] = {}
    places: dict[str, dict[str, Any]] = {}
    for key, field_key, largest in _PEAKS:
        for index in indices:
            values = nodal_values(increments[index], field_key)
            if values is None or not values.size:
                continue
            values = values[:node_count]
            value = float(np.max(values) if largest else np.min(values))
            if key in peaks:
                # The last increment is the state shown: it wins a tie, as when a load is held.
                slack = 1e-6 * abs(peaks[key]) if index == indices[-1] else 0.0
                if not (value > peaks[key] - slack if largest else value < peaks[key] + slack):
                    continue
            snap = increments[index]
            peaks[key] = value
            places[key] = {
                "increment": index,
                "kind": str(snap.get("kind") or STATIC),
                "time": float(snap.get("time", 0.0)),
                "step": int(snap.get("analysis_step") or 1),
                "label": snap.get("label") or increment_label(snap, step_count),
            }
    return peaks, places


__all__ = [
    "BUCKLING_MODE",
    "BUCKLING_PRELOAD",
    "DeckStep",
    "FREQUENCY",
    "MODE",
    "PHYSICAL_KINDS",
    "STATIC",
    "TIME",
    "classify_increments",
    "cycle_peak",
    "displacement_amplitude",
    "SHORT_TIME_S",
    "increment_label",
    "increment_peaks",
    "nodal_values",
    "physical_increments",
    "read_deck_steps",
]
