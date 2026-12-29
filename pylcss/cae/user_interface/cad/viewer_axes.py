# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The axes of a coordinate system and the axis of a body of revolution in the 3D view."""

from __future__ import annotations

from typing import Any

import numpy as np
import vtk

from .condition_symbols import SYMBOL_PIXELS, ConditionSymbolLayer
from .vtk_mesh import line_polydata

__all__ = ["AxesMixin"]

# The colors of the axes in the corner of the view.
_AXIS_COLOR = (0.45, 0.50, 0.58)
_COLORS = ((0.90, 0.25, 0.25), (0.25, 0.70, 0.30), (0.25, 0.45, 0.95))


class AxesMixin:
    """Draws one coordinate system over the model."""

    def _init_axes(self) -> None:
        self._axes_layer = None  # the coordinate system on screen
        self._axes_actors = []
        self._turning_axis = None  # (lower end, upper end, actor)

    def show_axes(self, origin: Any, basis: np.ndarray, *, only_axis: bool = False) -> None:
        """Arrows along the columns of *basis*, or along the last one of a cylindrical system."""
        self.hide_axes()
        layer = ConditionSymbolLayer()
        for name, direction, color in list(zip("XYZ", np.asarray(basis).T, _COLORS))[2 if only_axis else 0:]:
            layer.add("pull", [origin], [direction], color, on_top=True)
            label = self._text_label(name, color)
            layer.add_label(label, [origin], shifts=(1.15 * SYMBOL_PIXELS["pull"] * direction))
            self._axes_actors.append(label)
        self._axes_actors += [actor for actor, _on_top in layer.build()]
        for actor in self._axes_actors:
            self.bc_renderer.AddViewProp(actor)
        self._axes_layer = layer
        self._request_render()

    def show_turning_axis(self, ends: tuple[float, float] | None) -> None:
        """A dash-dot line along the Y axis between two heights, or nothing."""
        if ends == (self._turning_axis and self._turning_axis[:2]):
            return
        if self._turning_axis is not None:
            self.renderer.RemoveActor(self._turning_axis[2])
            self._turning_axis = None
        if ends is not None:
            low, high = ends
            starts = np.arange(low, high, (high - low) / 12.0)[:, None]
            step = (high - low) / 12.0
            heights = np.minimum((starts + step * np.array([0.0, 0.62, 0.76, 0.86])).ravel(), high)
            points = np.column_stack((np.zeros_like(heights), heights, np.zeros_like(heights)))
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(line_polydata(points, np.arange(len(points)).reshape(-1, 2)))
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.PickableOff()
            actor.GetProperty().LightingOff()
            actor.GetProperty().SetColor(*_AXIS_COLOR)
            actor.GetProperty().SetLineWidth(1.6)
            self.renderer.AddActor(actor)
            self._turning_axis = (low, high, actor)
        self._show_drawn_model()

    def hide_axes(self) -> None:
        if self._axes_layer is not None:
            for actor in self._axes_actors:
                self.bc_renderer.RemoveViewProp(actor)
            self._axes_layer, self._axes_actors = None, []
            self._request_render()
