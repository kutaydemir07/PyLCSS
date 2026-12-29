# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The colors of violated limits and of boxes on the white plots."""

from __future__ import annotations

from PySide6 import QtGui

__all__ = ["color_of", "color_of_limit"]

# Chosen for the largest distance to each other, to the green of good designs and to the
# gray of failed ones, for normal, protanopic and deuteranopic vision (OKLab).
_COLORS = (
    "#257de0", "#ff6900", "#5a00b4", "#b40000", "#f087a5", "#d22db4",
    "#0000ff", "#96a5ff", "#781e69", "#b46987", "#004b87", "#b45a00",
)
_GREEN_HUES = range(75, 171)  # degrees


def color_of(index: int) -> str:
    return _COLORS[index % len(_COLORS)]


def color_of_limit(index: int, chosen: str | None) -> str:
    """The color that the model gives to an output, unless it looks like a good design."""
    color = QtGui.QColor(chosen or "")
    if color.isValid() and not (color.hslHue() in _GREEN_HUES and color.hslSaturation() > 60):
        return color.name()
    return color_of(index)
