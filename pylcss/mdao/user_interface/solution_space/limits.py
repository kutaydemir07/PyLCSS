# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Read and show the numbers in the solution-space tables.

Every calculation mode reads limits through this module, so an empty cell, a
typing error, or a crossed pair means the same thing everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from pylcss.translation import tr

__all__ = ["check_range", "number_text", "read_number", "short_number", "with_unit"]


_WRITTEN_OUT = 1e7  # numbers from here on have an exponent


def read_number(text: object, blank: float | None = None) -> float:
    """Return the number in ``text``; empty text means ``blank``.

    ``blank=None`` marks a cell that must hold a number. Raises ``ValueError``
    with a sentence that can be shown to the user.
    """
    cleaned = str(text).strip()
    if not cleaned:
        if blank is None:
            raise ValueError(tr("Enter a number."))
        return blank
    try:
        value = float(cleaned)
    except ValueError:
        message = tr("'{text}' is not a number.", text=cleaned)
        if "," in cleaned:
            message += " " + tr("Use a point as the decimal separator.")
        raise ValueError(message) from None
    if math.isnan(value):
        raise ValueError(tr("'{text}' is not a number.", text=cleaned))
    return value


def check_range(
    lower_text: object, upper_text: object, *, finite: bool
) -> tuple[tuple[float, float] | None, dict[int, str]]:
    """Read a lower/upper pair.

    Returns the pair and an empty dict, or ``None`` and one message per faulty
    side (0 = lower, 1 = upper). Requirements may be empty or infinite, which
    means "no limit"; ``finite=True`` is for bounds that are sampled between.
    """
    values: dict[int, float] = {}
    errors: dict[int, str] = {}
    for side, (text, blank) in enumerate(
        ((lower_text, -math.inf), (upper_text, math.inf))
    ):
        try:
            values[side] = read_number(text, None if finite else blank)
        except ValueError as exc:
            errors[side] = str(exc)
            if not finite:
                errors[side] += " " + tr("Leave the cell empty for no limit.")
            continue
        if finite and math.isinf(values[side]):
            errors[side] = tr("Enter a finite number. Designs are sampled in this range.")
        elif values[side] == -blank:
            errors[side] = tr("No value can satisfy a limit of {value}.", value=values[side])
    if not errors and values[0] > values[1]:
        message = (
            tr("The lower value {number_text} is above the upper value "
            "{number_text_2}.", number_text=number_text(values[0]), number_text_2=number_text(values[1]))
        )
        errors = {0: message, 1: message}
    if errors:
        return None, errors
    return (values[0], values[1]), {}


def number_text(value: float) -> str:
    """Short text that reads back as exactly the same number."""
    if abs(value) < _WRITTEN_OUT and value == int(value):
        return str(int(value))
    for precision in (6, 12):
        text = f"{value:.{precision}g}"
        if float(text) == value:
            return text
    return repr(float(value))


def short_number(value: float) -> str:
    """Four significant digits, or all digits of a large number that needs no exponent."""
    if 1e4 <= abs(value) < _WRITTEN_OUT:
        return f"{value:.0f}"
    return f"{value:.4g}"


def range_text(low: float, high: float, write: Callable[[float], str] = short_number) -> str:
    """Both sides of a range, or its one value."""
    first, last = write(low), write(high)
    return first if first == last else tr("{low} to {high}", low=first, high=last)


def with_unit(text: str, item: Mapping[str, Any]) -> str:
    """A name with the unit of its variable, as on the axis of a plot."""
    unit = item.get("unit") or "-"
    return text if unit == "-" else f"{text} ({unit})"
