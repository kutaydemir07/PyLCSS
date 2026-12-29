# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Sizes and distances read off the model with two clicks."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import vtk
from PySide6 import QtCore

from pylcss.translation import tr
from pylcss.user_interface.common.language import dotted

from .boundary_visuals import format_number
from .condition_symbols import ConditionSymbolLayer
from .viewer_mesh_faces import MeshFace

__all__ = ["MeasureMixin", "describe_entity", "measure_between"]

logger = logging.getLogger(__name__)

_COLOR = (0.45, 0.66, 1.0)
_HINT = tr("Click a point, an edge or a face · Drag to orbit")
_PARALLEL = 1.0 - 1e-6


def _millimetres(value: float) -> str:
    """A length to a thousandth of a millimeter."""
    # Adding zero turns a rounded -0.0 into 0.0.
    return f"{round(float(value), 3) + 0.0:.3f}".rstrip("0").rstrip(".") + " mm"


def _axis_of(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """A point on the axis of a cylinder or circle, and its direction."""
    try:
        if entity.ShapeType() == "Edge":
            if entity.geomType() != "CIRCLE":
                return None
            circle = entity._geomAdaptor().Circle()
            axis = circle.Axis()
        else:
            if entity.geomType() != "CYLINDER":
                return None
            axis = entity._geomAdaptor().Cylinder().Axis()
    except Exception:
        return None
    place, direction = axis.Location(), axis.Direction()
    return (np.array([place.X(), place.Y(), place.Z()]),
            np.array([direction.X(), direction.Y(), direction.Z()]))


def _direction_of(entity: Any) -> tuple[str, np.ndarray] | None:
    """The normal of a flat face or the direction of a straight edge."""
    if entity.geomType() == "PLANE":
        normal = entity.normalAt()
        return "plane", np.array([normal.x, normal.y, normal.z])
    if entity.geomType() == "LINE":
        tangent = entity.tangentAt(0.5)
        return "line", np.array([tangent.x, tangent.y, tangent.z])
    return None


def describe_entity(kind: str, entity: Any, point: np.ndarray) -> str:
    """The size of one face, edge or vertex, or the position of a point."""
    if kind == "edge":
        length = _millimetres(entity.Length())
        if entity.geomType() == "CIRCLE":
            radius = entity._geomAdaptor().Circle().Radius()
            if entity.IsClosed():
                return tr("Circle Ø {diameter}", diameter=_millimetres(2.0 * radius))
            return tr("Arc R {radius} · length {length}", radius=_millimetres(radius), length=length)
        if entity.geomType() == "LINE":
            return tr("Line · length {length}", length=length)
        return tr("Curve · length {length}", length=length)
    if kind == "face":
        area = format_number(entity.Area())
        if entity.geomType() == "CYLINDER":
            diameter = _millimetres(2.0 * entity._geomAdaptor().Cylinder().Radius())
            return tr("Cylinder Ø {diameter} · area {area} mm²", diameter=diameter, area=area)
        if entity.geomType() == "PLANE":
            return tr("Flat face · area {area} mm²", area=area)
        return tr("Face · area {area} mm²", area=area)
    position = " · ".join(f"{axis} {_millimetres(value)}" for axis, value in zip("XYZ", point))
    return tr("Point · {position}", position=position)


def measure_between(first: Any, second: Any) -> tuple[str, np.ndarray, np.ndarray]:
    """The shortest distance of two shapes in words, and its end points."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    extrema = BRepExtrema_DistShapeShape(first.wrapped, second.wrapped)
    if not extrema.IsDone() or extrema.NbSolution() < 1:
        raise ValueError("No distance found.")
    start, end = (np.array([p.X(), p.Y(), p.Z()])
                  for p in (extrema.PointOnShape1(1), extrema.PointOnShape2(1)))
    parts = [tr("Distance {millimetres}", millimetres=_millimetres(extrema.Value())), _offsets(end - start)]
    axes = [_axis_of(entity) for entity in (first, second)]
    if all(axis is not None for axis in axes):
        (place, direction), (other, other_direction) = axes
        if abs(float(direction @ other_direction)) > _PARALLEL:
            across = (other - place) - direction * float((other - place) @ direction)
            parts.append(tr("Axes {distance} apart", distance=_millimetres(float(np.linalg.norm(across)))))
    if "Vertex" not in (first.ShapeType(), second.ShapeType()):
        directions = [_direction_of(entity) for entity in (first, second)]
        if all(item is not None for item in directions):
            (kind, one), (other_kind, two) = directions
            cosine = min(abs(float(one @ two)) / float(np.linalg.norm(one) * np.linalg.norm(two)), 1.0)
            angle = float(np.degrees(np.arccos(cosine)))
            # The normal of a face stands across it.
            angle = 90.0 - angle if kind != other_kind else angle
            parts.append(tr("Angle {angle:.4g}°", angle=angle))
    return dotted(*parts), start, end


def _offsets(step: np.ndarray) -> str:
    """The distance along the axes, when it is not along a single one."""
    if np.count_nonzero(np.abs(step) > 5e-4) < 2:
        return ""
    return " ".join(f"Δ{axis} {_millimetres(value)}" for axis, value in zip("XYZ", step))


class MeasureMixin:
    """The Measure tool of the 3D view."""

    def _init_measuring(self):
        self._measuring = False
        self._measured = []  # (kind, shape or None, point)
        self._measure_actors = []
        self._measure_layer = None

    def _toggle_measuring(self, enabled):
        if not enabled:
            self.stop_measuring()
            return
        if self.face_placement_active or self._picking_kind() is not None:
            self._on_pick_cancel()
        self.stop_probing()
        self._measuring = True
        self._pick_icon_lbl.setText(tr("Measure"))
        self._pick_hint_lbl.setText(_HINT)
        self._pick_count_lbl.hide()
        self._btn_pick_done.hide()
        self._btn_pick_box.hide()
        self._btn_pick_tangent.hide()
        self._btn_pick_cancel.setText(tr("Stop measuring (Esc)"))
        self._stop_placement.setEnabled(True)
        self._picking_toolbar.show()
        self._enable_hover_preselect("any")
        self.vtkWidget.setCursor(QtCore.Qt.CrossCursor)

    def stop_measuring(self):
        """Close the tool and remove what it drew."""
        if not self._measuring:
            return
        self._measuring = False
        self._clear_measurement()
        self._pick_count_lbl.show()
        self._btn_pick_done.show()
        self._btn_pick_cancel.setText(tr("Cancel"))
        self._stop_placement.setEnabled(False)
        self._picking_toolbar.hide()
        self._btn_measure.setChecked(False)
        self._disable_hover_preselect()
        self.vtkWidget.setCursor(QtCore.Qt.ArrowCursor)
        self._request_render()

    def _clear_measurement(self):
        for actor in self._measure_actors:
            for renderer in (self.renderer, self.bc_renderer):
                renderer.RemoveViewProp(actor)
        self._measure_actors = []
        self._measured = []
        self._measure_layer = None

    def _measure_target(self, x, y):
        """What a click means: the vertex next to it, else the edge, else the surface."""
        found = self._vertex_at(x, y, 9.0)
        if found is not None:
            return "vertex", found[0], found[1]
        found = self._edge_at(x, y, 6.0)
        if found is not None:
            return "edge", found[0], found[1]
        hit = self._surface_hit(x, y)
        if hit is None:
            return None
        index = self._face_of_hit(hit)
        if index is not None and not isinstance(self._all_occ_faces[index], MeshFace):
            return "face", index, hit[0]
        return "point", None, self._unloaded_node(hit[0])

    def _unloaded_node(self, point):
        """The mesh node next to a point of a deformed result, where it is without load."""
        anim = self._result_anim
        if not anim or anim.get("actor") is not self.current_actor:
            return point
        node = anim["poly"].FindPoint(*(float(value) for value in point))
        return np.asarray(anim["base"][node]) if node >= 0 else point

    def _measure_click(self, x, y):
        target = self._measure_target(x, y)
        if target is None:
            return
        if len(self._measured) >= 2:
            self._clear_measurement()
        kind, index, point = target
        entities = {"face": self._all_occ_faces, "edge": self._all_occ_edges, "vertex": self._all_occ_vertices}
        shape = entities[kind][index] if index is not None else None
        self._measured.append((kind, shape, np.asarray(point, dtype=float)))
        actor = self._entity_actor(kind, index, _COLOR) if index is not None else self._dots([point], _COLOR)
        if actor is not None:
            self._entity_renderer(kind).AddViewProp(actor)
            self._measure_actors.append(actor)
        try:
            text = describe_entity(kind, shape, self._measured[-1][2])
            if len(self._measured) == 2:
                text = self._show_distance()
        except Exception:
            logger.debug("Measuring failed.", exc_info=True)
            text = tr("This pair cannot be measured. Click another point, edge or face.")
        self._pick_hint_lbl.setText(text)
        self._request_render()

    def _show_distance(self):
        """Draw the shortest distance of the two picks and say it in words."""
        from cadquery import Vertex

        shapes = [shape if shape is not None else Vertex.makeVertex(*(float(v) for v in point))
                  for _kind, shape, point in self._measured]
        text, start, end = measure_between(*shapes)
        if any(kind == "point" for kind, _shape, _point in self._measured) and self._result_anim:
            text = dotted(text, tr("without the deformation"))
        line = vtk.vtkLineSource()
        line.SetPoint1(*start)
        line.SetPoint2(*end)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(line.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*_COLOR)
        actor.GetProperty().SetLineWidth(2.5)
        actor.GetProperty().LightingOff()
        label = self._text_label(_millimetres(float(np.linalg.norm(end - start))), _COLOR)
        for prop3d in (actor, self._dots([start, end], _COLOR), label):
            prop3d.PickableOff()
            prop3d.UseBoundsOff()
            self.bc_renderer.AddViewProp(prop3d)
            self._measure_actors.append(prop3d)
        self._measure_layer = ConditionSymbolLayer()
        self._measure_layer.add_label(label, 0.5 * (start + end))
        return text
