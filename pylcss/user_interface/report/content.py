# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What a report says, without its look. All texts are shown as they are given."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from PySide6 import QtCore, QtGui

from pylcss.translation import percentage

__all__ = ["Card", "ColorScale", "Facts", "Figure", "Html", "Legend", "Painting", "Report", "Section", "Table",
           "printed_number", "typeset"]

# Draws into a rectangle; the painter comes back as it was given.
Painting = Callable[[QtGui.QPainter, QtCore.QRectF], None]


class Html(str):
    """A text with subscripts and entities, as ``format_html`` makes it from a name."""


def typeset(text: str) -> str:
    """Numbers and units as print sets them: "1.2e-05 m^2" gives "1.2×10⁻⁵ m²", and it stays on one line."""
    text = re.sub(r"(?<=[A-Za-z)])\^([+-]?)(\d+)", lambda match: (
        "⁻" if match[1] == "-" else "") + match[2].translate(_RAISED), text)
    text = re.sub(r"(?<![\d.,])([+-]?\d[\d.,]*(?<=\d)) ?%", lambda match: percentage(match[1] + "%"), text)
    text = re.sub(r"(?<=\d)e([+-]?)0*(\d+)", lambda match: "×10" + (
        ("⁻" if match[1] == "-" else "") + match[2].translate(_RAISED)), text)
    return re.sub(r"(?<=[\d⁰¹²³⁴⁵⁶⁷⁸⁹]) (?=[^\s\d(])", "\u00a0", text)


_RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def printed_number(value: float | None, unit: str = "", *, digits: int = 4) -> str:
    """A number with *digits* significant digits, "308,828 N" or "1.2×10⁻⁵"; "—" if there is none."""
    if value is None or not math.isfinite(value):
        return "—"
    size = abs(value)
    if size and not 1e-4 <= size < 1e9:
        text = f"{value:.{digits}g}"
    else:
        decimals = max(digits - 1 - math.floor(math.log10(size)), 0) if size else 0
        text = f"{value:,.{decimals}f}"
        text = text.rstrip("0").rstrip(".") if "." in text else text
    return typeset(f"{text} {unit}" if unit else text)


@dataclass(frozen=True)
class Card:
    """One of the main results at the top of the first page."""

    label: str
    value: str
    note: str = ""


@dataclass(frozen=True)
class ColorScale:
    """The legend of a picture, drawn beside it. Colors and labels run from low to high."""

    title: str
    colors: Sequence[str]
    labels: Sequence[str]
    above: str = ""  # color of the values above the scale
    above_label: str = ""  # beside that color, such as "max 1900"
    mark: float | None = None  # where an arrow points at the scale, from 0 at its lower end to 1
    note: str = ""  # below the scale: what the arrow stands for
    below: str = ""  # color of the values below the scale
    below_label: str = ""


@dataclass(frozen=True)
class Figure:
    """A picture, or a drawing that stays sharp at every size."""

    title: str
    png_bytes: bytes = b""
    caption: str = ""
    scale: ColorScale | None = None
    paint: Painting | None = None
    aspect: float = 1.6  # width by height of a drawing; a picture has its own


@dataclass(frozen=True)
class Legend:
    """What the symbols and colors of the figures below it mean."""

    items: Sequence[tuple[str, Painting]]


@dataclass(frozen=True)
class Facts:
    """Names and values, set in two columns."""

    title: str
    rows: Sequence[Sequence[str]]


@dataclass(frozen=True)
class Table:
    title: str
    headers: Sequence[str]
    rows: Sequence[Sequence[str]]
    note: str = ""


@dataclass(frozen=True)
class Section:
    """Everything below one heading. Figures that follow each other share rows."""

    title: str
    blocks: Sequence[Figure | Legend | Facts | Table]


@dataclass(frozen=True)
class Report:
    kind: str  # such as "Static structural analysis"
    title: str
    facts: Sequence[tuple[str, str]] = ()
    cards: Sequence[Card] = ()
    warnings: Sequence[str] = ()
    sections: Sequence[Section] = ()
    created: datetime = field(default_factory=datetime.now)
