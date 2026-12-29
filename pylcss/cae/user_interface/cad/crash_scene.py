# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The rigid wall and the spot welds of a crash result, drawn beside the deformed part."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from pylcss.translation import tr

from .boundary_visuals import BC_PALETTE, pole_surface
from .scene_text import scene_text, use_scene_font
from .viewer_boundaries import _plane_axes, _polydata

__all__ = ["CrashScene"]

_LABELS = {
    "stationary": tr("FIXED WALL"),
    "moving": tr("IMPACTOR"),
    "prescribed": tr("MOVING WALL"),
}
_INTACT, _BROKEN = (60, 200, 120), (230, 60, 50)


def _flat_wall(shapes: list[np.ndarray], place: np.ndarray, normal: np.ndarray) -> tuple[Any, Any, np.ndarray]:
    """Surface, outline and place of the name of a plane through *place* that covers the part in all its *shapes*.

    The plane of the solver has no end, so its picture lies in front of the part. Nodes that
    fly away from deleted elements do not make it larger.
    """
    normal = normal / np.linalg.norm(normal)
    smallest = 0.035 * float(np.linalg.norm(np.ptp(shapes[0], axis=0)))
    center, sides = float(np.dot(place, normal)) * normal, []
    for axis in _plane_axes(normal):
        ends = np.array([np.percentile(shape @ axis, (1, 99)) for shape in shapes])
        low, high = float(ends[:, 0].min()), float(ends[:, 1].max())
        center = center + 0.5 * (low + high) * axis
        sides.append(max(0.56 * (high - low), smallest) * axis)
    first, second = sides
    corners = center + np.array([-first - second, first - second, first + second, second - first])
    return (_polydata(corners, polygons=[[0, 1, 2, 3]]), _polydata(corners, lines=[[0, 1], [1, 2], [2, 3], [3, 0]]),
            center + 0.78 * first + 0.92 * second)


def _pole(wall: Mapping[str, Any], center: np.ndarray) -> tuple[Any, Any, np.ndarray]:
    axis, half_length = np.asarray(wall["axis"], dtype=float), float(wall["half_length"])
    points, quads = pole_surface(center, axis, float(wall["radius"]), half_length)
    ring = np.arange(len(quads))
    edges = np.column_stack([ring, np.roll(ring, -1)])
    return (_polydata(points, polygons=quads), _polydata(points, lines=np.vstack([edges, edges + len(quads)])),
            center + 0.92 * half_length * axis)


def _actor(data: Any, *, opacity: float = 1.0) -> Any:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.PickableOff()
    look = actor.GetProperty()
    look.SetColor(*BC_PALETTE["impact"])
    look.SetOpacity(opacity)
    look.SetLineWidth(2.5)
    look.LightingOff()
    return actor


class CrashScene:
    """Wall and spot welds of one result, placed for the time of a frame by :meth:`show`."""

    def __init__(self, result: Mapping[str, Any]) -> None:
        self._points = np.asarray(result["mesh"].p, dtype=float).T
        self._welds = list(result.get("spot_welds") or [])
        self._raw = (result.get("histories") or {}).get("raw") or {}
        self._path = np.asarray((result.get("wall") or {}).get("velocity_dir") or (0.0, 0.0, 0.0), dtype=float)
        self.wall_actors: list[Any] = []  # the surface, and in front of the part the outline and the name
        self.weld_actor = self._make_welds() if self._welds else None
        if result.get("wall"):
            shapes = [self._points] + [
                self._points + np.reshape(frame["displacement"], (-1, 3)) for frame in result.get("frames") or ()]
            self._make_wall(result["wall"], shapes)

    @property
    def actors(self) -> list[Any]:
        return [*self.wall_actors, *([self.weld_actor] if self.weld_actor is not None else [])]

    def _make_wall(self, wall: Mapping[str, Any], shapes: list[np.ndarray]) -> None:
        center = np.asarray(wall["pt"], dtype=float)
        fixed = wall["type"] == "stationary"
        if wall.get("shape") == "pole":
            surface, outline, place = _pole(wall, center)
            name = tr("FIXED POLE") if fixed else tr("MOVING POLE")
        else:
            surface, outline, place = _flat_wall(shapes, center, np.asarray(wall["normal"], dtype=float))
            name = _LABELS[wall["type"]]
        label = vtk.vtkBillboardTextActor3D()
        label.SetInput(scene_text(name))
        label.PickableOff()
        label._bc_text_label = True
        look = label.GetTextProperty()
        use_scene_font(look)
        look.SetFontSize(14)
        look.BoldOn()
        look.SetBackgroundOpacity(0.88)
        self._label_place = place
        self.wall_actors = [_actor(surface, opacity=0.14), _actor(outline), label]

    def _make_welds(self) -> Any:
        self._weld_nodes = np.array([weld["node"] for weld in self._welds], dtype=int)
        # Time at which a weld breaks; a broken weld without a time counts as broken from the start.
        self._weld_ends = np.array([
            (float(weld["failure_time_ms"]) if weld.get("failure_time_ms") is not None else -np.inf)
            if weld.get("failed") else np.inf for weld in self._welds])
        actor = _actor(_polydata(self._points[self._weld_nodes], vertices=np.arange(len(self._welds))[:, None]))
        actor.GetMapper().SetColorModeToDirectScalars()
        actor.GetProperty().SetPointSize(9)
        actor.GetProperty().RenderPointsAsSpheresOn()
        return actor

    def show(self, time_ms: float, shift: np.ndarray, scale: float) -> None:
        """Place wall and welds for a time; *shift* (nodes, 3) is the drawn displacement."""
        if self.wall_actors:
            travel = scale * self._travel(time_ms) * self._path
            surface, outline, label = self.wall_actors
            surface.SetPosition(*travel)
            outline.SetPosition(*travel)
            label.SetPosition(*(self._label_place + travel))
        if self.weld_actor is not None:
            data = self.weld_actor.GetMapper().GetInput()
            places = self._points[self._weld_nodes] + shift[self._weld_nodes]
            data.GetPoints().SetData(numpy_to_vtk(places, deep=True))
            colors = np.where((self._weld_ends <= time_ms)[:, None], _BROKEN, _INTACT).astype(np.uint8)
            data.GetPointData().SetScalars(numpy_to_vtk(colors, deep=True))
            data.Modified()

    def _travel(self, time_ms: float) -> float:
        """Distance that a moving wall has covered."""
        travel = self._raw.get("rigid_wall_displacement_mm")
        if not np.any(self._path) or travel is None:
            return 0.0
        return float(np.interp(time_ms, self._raw["time_ms"], travel))

    def set_text_colors(self, color: tuple[float, ...], background: tuple[float, ...]) -> None:
        if self.wall_actors:
            look = self.wall_actors[2].GetTextProperty()
            look.SetColor(*color)
            look.SetBackgroundColor(*background)
