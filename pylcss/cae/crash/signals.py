# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Channel class filter for the signals of a crash (SAE J211/1, ISO 6487)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

# -3 dB frequency of each Channel Frequency Class.
CFC_CUTOFF_HZ = {60: 100.0, 180: 300.0, 600: 1000.0, 1000: 1650.0}
# SAE J211/1 Appendix C designs each two-pole Butterworth pass at 2.0775 x CFC. Run forward and
# backward, the response is then -3 dB at 1.667 x CFC, the frequency listed above.
J211_DESIGN_FACTOR = 2.0775
SMALLEST_RECORD = 8


def as_array(value: object) -> np.ndarray:
    """A flat float array; an empty one for missing input."""
    return np.asarray(value if value is not None else [], dtype=float).reshape(-1)


def longest_sampling_interval_ms(cfc: int) -> float:
    """Longest time between two samples that the filter of a channel class accepts."""
    if cfc not in CFC_CUTOFF_HZ:
        raise ValueError(f"Unknown channel class CFC {cfc}. Choose {', '.join(map(str, CFC_CUTOFF_HZ))}.")
    return 1000.0 * 0.95 * 0.5 / (J211_DESIGN_FACTOR * cfc)


def shortest_pulse_ms(cfc: int) -> float:
    """Shortest pulse whose peak the filter keeps.

    A half-sine as long as one period of the -3 dB frequency loses 4.9 % of its peak, one of half
    that length 30 %.
    """
    return 1000.0 / CFC_CUTOFF_HZ[cfc]


def cfc_filter(time_ms: Iterable[float], values: Iterable[float], cfc: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Filter a signal without a phase shift; returns it at the same times, and how it was filtered.

    A crash record starts at the contact and the signal is zero before it, so the record is
    extended by zeros in front and by its last value behind. Mirrored values in front would treat
    the first contact spike as a lasting load and report it as the peak. A record that the class
    cannot filter raises ValueError, because an unfiltered peak is not a CFC peak.
    """
    longest_ms = longest_sampling_interval_ms(cfc)
    time, first = np.unique(as_array(time_ms), return_index=True)
    signal = as_array(values)[first]
    if time.size < SMALLEST_RECORD:
        raise ValueError(f"The time history has {time.size} samples; CFC {cfc} needs at least {SMALLEST_RECORD}.")
    step = float(np.median(np.diff(time)))
    if step >= longest_ms:
        raise ValueError(
            f"The time history has one sample every {step:.3g} ms. CFC {cfc} needs one at least every "
            f"{longest_ms:.3g} ms. Choose a lower class.")
    rate_hz, design_hz = 1000.0 / step, J211_DESIGN_FACTOR * cfc
    even_time = np.arange(time[0], time[-1] + 0.25 * step, step)
    even = np.interp(even_time, time, signal)
    pad = int(np.ceil(3.0 * rate_hz / design_hz))
    padded = np.concatenate([np.zeros(pad), even, np.full(pad, even[-1])])
    sections = butter(2, design_hz, btype="low", fs=rate_hz, output="sos")
    filtered = sosfiltfilt(sections, padded, padtype=None)[pad:-pad]
    return np.interp(as_array(time_ms), even_time, filtered), {
        "cfc": cfc, "applied": True, "cutoff_hz": CFC_CUTOFF_HZ[cfc], "sample_rate_hz": rate_hz}
