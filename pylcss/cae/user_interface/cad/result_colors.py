# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The color tables of the result fields.

With bands a value can be read off the picture, and the borders of the colors are contour lines.
``bands=None`` gives a smooth scale.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import vtk

__all__ = ["CONTOUR_BANDS", "SAFETY_FACTOR_TOP", "density_colors", "result_colors", "safety_factor_colors"]

_Stops = Sequence[tuple[float, tuple[float, float, float]]]

# From blue over cyan, green and yellow to red, as in other FEA programs. With the hue scale of VTK
# most of the range would be cyan and green.
_RAINBOW: _Stops = (
    (0.00, (0.00, 0.00, 0.60)),
    (0.25, (0.00, 0.70, 0.95)),
    (0.50, (0.20, 0.85, 0.25)),
    (0.75, (0.98, 0.85, 0.10)),
    (1.00, (0.70, 0.02, 0.02)),
)
# Viridis: equal steps in value look equally large, its lightness only rises, and it stays
# readable in gray and with a color vision deficiency.
_VIRIDIS: _Stops = (
    (0.000, (0.267, 0.005, 0.329)),
    (0.125, (0.279, 0.175, 0.483)),
    (0.250, (0.230, 0.322, 0.546)),
    (0.375, (0.173, 0.449, 0.558)),
    (0.500, (0.128, 0.567, 0.551)),
    (0.625, (0.158, 0.684, 0.502)),
    (0.750, (0.369, 0.789, 0.383)),
    (0.875, (0.678, 0.864, 0.190)),
    (1.000, (0.993, 0.906, 0.144)),
)
CONTOUR_BANDS = 12  # until the user chooses another number or a smooth scale
SAFETY_FACTOR_TOP = 5.0
# By the factor itself: red below 1, then orange, green from 2.5 and blue from 4.
_SAFETY_FACTOR: _Stops = tuple((factor / SAFETY_FACTOR_TOP, color) for factor, color in (
    (0.0, (0.85, 0.10, 0.10)),
    (1.0, (0.85, 0.10, 0.10)),
    (1.0 + 1e-6, (0.95, 0.35, 0.08)),
    (1.5, (0.95, 0.85, 0.10)),
    (2.5, (0.15, 0.75, 0.25)),
    (4.0, (0.05, 0.35, 0.85)),
    (5.0, (0.05, 0.35, 0.85)),
))
# Of the design variable of a topology optimization: brown and orange are gray material, steel is solid.
_DENSITY: _Stops = (
    (0.00, (0.32, 0.13, 0.02)),
    (0.50, (0.90, 0.50, 0.08)),
    (0.80, (0.97, 0.80, 0.42)),
    (1.00, (0.70, 0.76, 0.84)),
)
_ABOVE, _BELOW, _NO_VALUE = (0.85, 0.35, 0.85), (0.35, 0.35, 0.38), (0.55, 0.55, 0.58)


def _table(stops: _Stops, bands: int | None) -> vtk.vtkLookupTable:
    count = max(int(bands), 2) if bands else 256
    # A band has the color of its middle, so that the outer bands do not fall on the ends.
    places = (np.arange(count) + 0.5) / count if bands else np.linspace(0.0, 1.0, count)
    positions = [position for position, _color in stops]
    colors = np.array([color for _position, color in stops])
    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(count)
    channels = [np.interp(places, positions, colors[:, channel]) for channel in range(3)]
    for index, color in enumerate(zip(*channels)):
        table.SetTableValue(index, *color, 1.0)
    table.SetNanColor(*_NO_VALUE, 1.0)
    table.SetBelowRangeColor(*_BELOW, 1.0)
    return table


def result_colors(
    bands: int | None = None, *, uniform: bool = False, below: bool = False, above: bool = False,
) -> vtk.vtkLookupTable:
    """The colors of a result field.

    *below* and *above* say that there are values outside the scale. These have a color of their
    own, so that they do not read as an end of the scale.
    """
    table = _table(_VIRIDIS if uniform else _RAINBOW, bands)
    table.SetAboveRangeColor(*_ABOVE, 1.0)
    table.SetUseAboveRangeColor(above)
    table.SetUseBelowRangeColor(below)
    table.Build()
    return table


def safety_factor_colors(bands: int | None = None) -> vtk.vtkLookupTable:
    """The colors of a safety factor from 0 to ``SAFETY_FACTOR_TOP``; larger factors are blue too."""
    table = _table(_SAFETY_FACTOR, 10 if bands else None)  # borders at 0.5, 1, 1.5, ...
    table.SetAboveRangeColor(*_SAFETY_FACTOR[-1][1], 1.0)
    table.SetUseAboveRangeColor(True)
    table.Build()
    return table


def density_colors(bands: int | None = None, *, uniform: bool = False) -> vtk.vtkLookupTable:
    """The colors of the element densities from 0 to 1, in which intermediate densities stand out."""
    table = _table(_VIRIDIS if uniform else _DENSITY, bands)
    table.Build()
    return table
