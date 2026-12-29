# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Highlights the face, edge or point under the pointer while something is picked."""

from __future__ import annotations

import vtk
from PySide6 import QtCore

__all__ = ["HoverMixin"]

_INTERVAL_MS = 45
# Light cyan; the selection is orange, so both can be seen on one face.
_COLOR = (0.55, 0.85, 1.0)


class HoverMixin:
    """Preselection as in CAD programs."""

    def _init_hover(self):
        self._hover_kind = None  # what is highlighted: "face", "edge", "vertex", "any" or nothing
        self._hovered = None  # (kind, index)
        self._hover_actor = None
        self._hover_place = None
        self._hover_timer = QtCore.QTimer(self)
        self._hover_timer.setInterval(_INTERVAL_MS)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.timeout.connect(self._resolve_hover)

    def _enable_hover_preselect(self, kind):
        self._hover_kind = kind

    def _disable_hover_preselect(self):
        self._hover_kind = None
        self._clear_hover()

    def _on_hover_move(self, place):
        """Wait for a pause; picking at every mouse move takes too long."""
        if self._hover_kind is None:
            return
        self._hover_place = place
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _resolve_hover(self):
        if self._hover_kind is None or self._hover_place is None:
            return
        if self._hover_kind == "value":
            self._show_value_under(self._hover_place)
            return
        target = self._entity_under(self._hover_kind, self._hover_place.x(), self._hover_place.y())
        if target == self._hovered:
            return
        self._clear_hover_actor()
        self._hovered = target
        if target is not None:
            self._hover_actor = self._entity_actor(*target, _COLOR)
            if self._hover_actor is not None:
                self._entity_renderer(target[0]).AddActor(self._hover_actor)
        self._request_render()

    def _clear_hover(self):
        self._hover_timer.stop()
        self._hover_place = None
        if self._hover_actor is not None:
            self._clear_hover_actor()
            self._request_render()

    def _clear_hover_actor(self):
        self._hovered = None
        if self._hover_actor is not None:
            for renderer in (self.renderer, self.bc_renderer):
                renderer.RemoveActor(self._hover_actor)
            self._hover_actor = None

    def _entity_under(self, kind, x, y):
        """The kind and index of the entity that a click would take."""
        if kind == "any":
            target = self._measure_target(x, y)
            return None if target is None or target[1] is None else target[:2]
        index = self._entity_index_at(kind, x, y)
        return None if index is None else (kind, index)

    def _entity_renderer(self, kind):
        """Edges and points are drawn over the model, or the outline of a load would hide them."""
        return self.renderer if kind == "face" else self.bc_renderer

    def _entity_actor(self, kind, index, color):
        """A light copy of one face, edge or vertex, or None."""
        if kind == "vertex":
            points = self._vertex_points()
            return self._dots([points[index]], color, 14.0) if 0 <= index < len(points) else None
        datasets = self._face_polydata_list if kind == "face" else self._edge_pd_list
        if not 0 <= index < len(datasets) or datasets[index] is None:
            return None
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(datasets[index])
        mapper.ScalarVisibilityOff()
        self._cut_with_section(mapper)
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-3.0, -3.0)
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-6.0, -6.0)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        look = actor.GetProperty()
        look.SetColor(*color)
        look.LightingOff()
        if kind == "face":
            look.SetOpacity(0.55)
        else:
            look.SetLineWidth(5.0 * self._pixel_ratio())
        return actor

    def _dots(self, points, color, size=10.0):
        """Points of the model that keep their size on the screen."""
        cloud, cells = vtk.vtkPoints(), vtk.vtkCellArray()
        for point in points:
            cells.InsertNextCell(1, [cloud.InsertNextPoint(*(float(value) for value in point))])
        data = vtk.vtkPolyData()
        data.SetPoints(cloud)
        data.SetVerts(cells)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-9.0)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        actor.UseBoundsOff()
        look = actor.GetProperty()
        look.SetColor(*color)
        look.SetPointSize(size * self._pixel_ratio())
        look.RenderPointsAsSpheresOn()
        return actor
