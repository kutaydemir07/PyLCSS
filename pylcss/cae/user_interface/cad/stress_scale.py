# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Range of the color scale for stresses."""

from __future__ import annotations

import numpy as np

from pylcss.cae.user_interface.number_input import NumberFormatError, parse_decimal
from pylcss.translation import tr
from pylcss.user_interface.common.choices import shown_value

STRESS_SCALE_CHOICES = ("Auto", "Peak", "P99.5", "P99", "P95")
_PERCENTILES = {"P99.5": 99.5, "P99": 99.0, "P95": 95.0}
_AUTO_PERCENTILE = "P99.5"


def parse_stress_scale(text):
    """Normalize a stress scale choice: a preset name or an upper limit in MPa.

    Returns the preset name, the limit as a positive float, or None if invalid.
    """
    raw = str(text or "").strip()
    for name in STRESS_SCALE_CHOICES:
        if raw.lower() in (name.lower(), shown_value(name).lower()):
            return name
    try:
        limit = parse_decimal(raw, "MPa")
    except NumberFormatError:
        return None
    return limit if limit > 0.0 else None


def stress_range(values, location="", scale="Auto"):
    """``(minimum, maximum, note)`` of the color scale for a von Mises stress.

    *scale* is one of ``STRESS_SCALE_CHOICES`` or an upper limit in MPa. *note* names the upper end
    of a clipped scale and is "" for the full range. Tables and marks always show the true maximum.

    ``Auto`` leaves out single extreme values: CalculiX solid stresses are extrapolated from
    integration points to nodes, so at idealized fixed or bonded free edges one or two nodal values
    can be far above the surrounding field. With such a value as the maximum almost the whole part
    would be blue, so the range ends at P99.5 if the maximum is more than three times higher.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if not values.size:
        return 0.0, 1.0, ""
    low, high = float(values.min()), float(values.max())
    if isinstance(scale, (int, float)):
        if scale <= low:
            return low, high, ""
        return low, float(scale), "" if scale >= high else tr("max {scale:g} MPa", scale=scale)
    if scale in _PERCENTILES:
        limit = float(np.percentile(values, _PERCENTILES[scale]))
        return (low, limit, scale) if low < limit < high else (low, high, "")
    location = str(location or "").strip().lower()
    at_nodes = location == "nodal_extrapolated" or "element-nodal" in location
    if scale == "Auto" and at_nodes and values.size >= 200:
        limit = float(np.percentile(values, _PERCENTILES[_AUTO_PERCENTILE]))
        if low < limit and high > 3.0 * limit:
            return low, limit, _AUTO_PERCENTILE
    return low, high, ""
