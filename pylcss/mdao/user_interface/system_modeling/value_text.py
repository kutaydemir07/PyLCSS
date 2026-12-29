# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How the cards and tables of the model print numbers and units."""

from __future__ import annotations

import math
import re

from pylcss.translation import tr

__all__ = ["number_text", "read_number", "unit_text"]

_GAP = "\u202f"  # between the thousands; a comma would be a decimal point to many readers


def number_text(value: float, digits: int = 6) -> str:
    """The number as short as it can be read, for example 0.25, 210\u202f000 or 2.1e11."""
    if not math.isfinite(value):
        return tr("no number")
    text = f"{value:.{digits}g}"
    if value == 0 or 1e-3 <= abs(value) < 1e7:
        return f"{float(text):,.0f}".replace(",", _GAP) if abs(float(text)) >= 1e4 else text
    return re.sub(r"e([-+])0*", lambda found: "e" + found[1].strip("+"), text)


def read_number(text: str) -> float | None:
    """The finite number that was typed, or nothing."""
    try:
        value = float(text.replace(_GAP, ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def unit_text(unit: str) -> str:
    """The unit as it is printed: m/s^2 becomes m/s\u00b2."""
    unit = str(unit or "").strip().replace("**", "^")
    if unit in ("", "-"):
        return ""
    for plain, shown in (("^2", "\u00b2"), ("^3", "\u00b3"), ("^4", "\u2074"), ("*", "\u00b7"),
                         ("degC", "\u00b0C"), ("degF", "\u00b0F"), ("g_0", "g")):
        unit = unit.replace(plain, shown)
    return unit
