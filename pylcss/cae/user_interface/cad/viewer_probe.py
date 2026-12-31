# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Values of the drawn result, read under the pointer and pinned with a click."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from vtkmodules.util.numpy_support import vtk_to_numpy

from pylcss.cae.solver_backends.vtk_grid import MeshSampler, cell_shares
from pylcss.cae.user_interface.number_input import NumberFormatError, parse_number_list
from pylcss.translation import tr, tr_message

from .condition_symbols import ConditionSymbolLayer
from .fea_probe import ProbeReading, line_through
from .panels import ElidedLabel
from .result_presentation import format_number
from .vtk_mesh import NODE_ARRAY

__all__ = ["DrawnField", "ProbeMixin"]

_COLOR = (1.0, 0.82, 0.25)
_PIN_REACH = 9.0  # logical pixels


class DrawnField(NamedTuple):
    """The nodal values that color the model."""

    mesh: Any  # with its nodes in p; one that finds its cells itself has shares() and read(), as MeshSampler
    quantity: str
    unit: str
    values: np.ndarray
    places: np.ndarray  # of the nodes as they are drawn
    playing: bool = False  # one frame of a motion, so it has no table


class _Pin(NamedTuple):
    nodes: np.ndarray
    weights: np.ndarray
    point: np.ndarray  # without the deformation


class ProbeMixin:
    """The Probe tool of the 3D view."""

    def _init_probing(self) -> None:
        self._probing = False
        self._probed = None  # the DrawnField
        self._pins = []
        self._pin_marks = []  # position, nodes and actors of each pin
        self._pin_layer = None
        self._mesh_sampler = None  # (mesh, MeshSampler)

    def _build_probe_row(self) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget(self)
        row.setObjectName("picking_toolbar")
        row.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(12, 6, 12, 6)
        title = QtWidgets.QLabel(tr("Probe"))
        title.setObjectName("PickTitle")
        layout.addWidget(title)
        self._probe_hint = ElidedLabel()
        self._probe_hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._probe_hint.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        layout.addWidget(self._probe_hint, 1)
        self._probe_entry = QtWidgets.QLineEdit()
        self._probe_entry.setPlaceholderText("X, Y, Z (mm)")
        self._probe_entry.setToolTip(tr("A point of the model without its deformation. Enter pins it."))
        self._probe_entry.setFixedWidth(150)
        self._probe_entry.returnPressed.connect(self._pin_entered_point)
        layout.addWidget(self._probe_entry)
        self._btn_probe_table = QtWidgets.QPushButton(tr("Table"))
        self._btn_probe_table.setToolTip(tr("The values of the points, and along the line through them"))
        self._btn_probe_table.clicked.connect(self.probe_table_requested)
        layout.addWidget(self._btn_probe_table)
        self._btn_probe_clear = QtWidgets.QPushButton(tr("Clear"))
        self._btn_probe_clear.clicked.connect(self.clear_probes)
        layout.addWidget(self._btn_probe_clear)
        close = QtWidgets.QPushButton(tr("Close (Esc)"))
        close.clicked.connect(self.stop_probing)
        layout.addWidget(close)
        self._stop_probe = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self._stop_probe.setEnabled(False)
        self._stop_probe.activated.connect(self.stop_probing)
        row.hide()
        return row

    # -- the tool ------------------------------------------------------------------
    def _toggle_probing(self, enabled: bool) -> None:
        if not enabled:
            self.stop_probing()
            return
        self._exit_other_picking_modes(None)
        self._probing = True
        self._probe_row.show()
        self._stop_probe.setEnabled(True)
        self._refresh_probe_row()
        self._enable_hover_preselect("value")
        self.vtkWidget.setCursor(QtCore.Qt.CursorShape.CrossCursor)

    def stop_probing(self) -> None:
        """Close the tool; the pinned values stay."""
        if not self._probing:
            return
        self._probing = False
        self._probe_row.hide()
        self._stop_probe.setEnabled(False)
        self._btn_probe.setChecked(False)
        self._disable_hover_preselect()
        QtWidgets.QToolTip.hideText()
        self.vtkWidget.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def pinned_points(self) -> list[np.ndarray]:
        """The pinned points, without the deformation."""
        return [pin.point for pin in self._pins]

    def clear_probes(self) -> None:
        """Remove all pinned values."""
        if self._pins:
            self._pins = []
            self._pins_changed()

    def _refresh_probe_row(self, problem: str = "") -> None:
        self._probe_hint.setText(problem or tr("Click the model to pin a value, click a pin to remove it"))
        self._btn_probe_table.setEnabled(bool(self._pins))
        self._btn_probe_clear.setEnabled(bool(self._pins))

    # -- the drawn result ----------------------------------------------------------
    def _forget_probed_field(self) -> None:
        """The model that the values belong to is about to be replaced."""
        self._probed = None
        self._remove_pin_marks()
        QtCore.QTimer.singleShot(0, self, self._settle_probe_tool)

    def _settle_probe_tool(self) -> None:
        """Offer the tool if what was drawn has values."""
        self._btn_probe.setVisible(self._probed is not None)
        if self._probed is None:
            self.stop_probing()
        else:
            self._btn_probe_table.setVisible(not self._probed.playing)

    def _set_probed_field(self, field: DrawnField) -> None:
        """Read the pinned points in the result that was just drawn."""
        self._probed = field
        if not self._pins:
            return
        self._pins = [pin for pin in map(self._pin_on_mesh, self._pins) if pin is not None]
        self._draw_pins()
        if not field.playing:
            self.probes_changed.emit()

    def _pin_on_mesh(self, pin: _Pin) -> _Pin | None:
        """The same point of the mesh that is drawn now, which can be a new one."""
        points = np.asarray(self._probed.mesh.p, dtype=float).T
        if pin.nodes.max() < len(points) and np.allclose(pin.weights @ points[pin.nodes], pin.point, atol=1e-9):
            return pin
        return self._pin_at_point(pin.point)

    def _pin_at_point(self, point: np.ndarray) -> _Pin | None:
        shares = self._sampler().shares(point)
        return None if shares is None else self._pin(*shares)

    def _pin(self, nodes: np.ndarray, weights: np.ndarray) -> _Pin:
        return _Pin(nodes, weights, weights @ np.asarray(self._probed.mesh.p, dtype=float).T[nodes])

    def _sampler(self) -> MeshSampler:
        """Reads the mesh without its deformation."""
        mesh = self._probed.mesh
        if hasattr(mesh, "shares"):
            return mesh
        if self._mesh_sampler is None or self._mesh_sampler[0] is not mesh:
            self._mesh_sampler = mesh, MeshSampler(mesh)
        return self._mesh_sampler[1]

    def _value_text(self, nodes: np.ndarray, weights: np.ndarray) -> str:
        value = float(weights @ self._probed.values[nodes])
        return f"{format_number(value)} {self._probed.unit}".rstrip() if np.isfinite(value) else "–"

    # -- under the pointer ---------------------------------------------------------
    def _shares_under(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The nodes around the drawn point at a pixel and their shares in its value."""
        if self._probed is not None and self._flow_scene is not None:
            point = self._flow_scene.point_under(x, y)
            return None if point is None else self._sampler().shares(point)
        surface = self._drawn_surface()
        if self._probed is None or surface is None:
            return None
        hit = self._surface_hit(x, y)
        if hit is None:
            return None
        point, cell = hit
        nodes = surface.GetPointData().GetArray(NODE_ARRAY)
        if self._section_is_cut() or nodes is None:
            return MeshSampler(self._probed.mesh, self._probed.places).shares(point)
        corners, weights = cell_shares(surface.GetCell(cell), point)
        return vtk_to_numpy(nodes)[corners], weights

    def _show_value_under(self, place: QtCore.QPointF) -> None:
        """Say the value next to the pointer."""
        moves = self._animation_timer.isActive() or self._particle_timer.isActive()
        shares = None if moves else self._shares_under(place.x(), place.y())
        if shares is None:
            QtWidgets.QToolTip.hideText()
        else:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), self._value_text(*shares), self.vtkWidget)

    def _probe_click(self, x: float, y: float) -> None:
        """Pin the value at a pixel, or remove the pin that is there."""
        if self._probed is None:
            return
        self.set_result_animation(False)
        if self._pin_marks:
            away = np.linalg.norm(
                self._to_screen([mark["position"] for mark in self._pin_marks]) - (x, y), axis=1)
            nearest = int(np.nan_to_num(away, nan=np.inf).argmin())
            if away[nearest] <= _PIN_REACH * self._pixel_ratio():
                del self._pins[nearest]
                self._pins_changed()
                return
        shares = self._shares_under(x, y)
        if shares is not None:
            self._pins.append(self._pin(*shares))
            self._pins_changed()

    def _pin_entered_point(self) -> None:
        """Pin the point whose coordinates were typed."""
        try:
            pin = self._pin_at_point(np.asarray(parse_number_list(self._probe_entry.text(), 3), dtype=float))
        except NumberFormatError as exc:
            self._refresh_probe_row(tr_message(exc))
            return
        if pin is None:
            self._refresh_probe_row(tr("This point lies outside the model."))
            return
        self._probe_entry.clear()
        self._pins.append(pin)
        self._pins_changed()

    # -- the pins --------------------------------------------------------------------
    def _pins_changed(self) -> None:
        self._draw_pins()
        self._refresh_probe_row()
        self.probes_changed.emit()
        self._request_render()

    def _remove_pin_marks(self) -> None:
        for mark in self._pin_marks:
            for actor in mark["props"]:
                self.bc_renderer.RemoveViewProp(actor)
        self._pin_marks, self._pin_layer = [], None

    def _draw_pins(self) -> None:
        self._remove_pin_marks()
        if self._probed is None:
            return
        self._pin_layer = ConditionSymbolLayer()
        for number, pin in enumerate(self._pins, start=1):
            place = pin.weights @ self._probed.places[pin.nodes]
            dot = self._dots([place], _COLOR)
            self._cut_with_section(dot.GetMapper())
            label = self._text_label(f"P{number}  {self._value_text(pin.nodes, pin.weights)}", _COLOR)
            for actor in (dot, label):
                self.bc_renderer.AddViewProp(actor)
            self._pin_marks.append({
                "position": place, "nodes": pin.nodes, "weights": pin.weights, "props": (dot, label),
                "actors": (dot, self._pin_layer.add_label(label, place, offset=(0.0, 20.0)))})

    def probe_reading(self) -> ProbeReading | None:
        """The values of the pinned points, and along the line through them."""
        if self._probed is None or not self._pins:
            return None
        field, points = self._probed, np.array([pin.point for pin in self._pins])
        places, distances = line_through(points) if len(points) > 1 else (np.empty((0, 3)), np.empty(0))
        return ProbeReading(
            field.quantity, field.unit, points,
            np.array([pin.weights @ field.values[pin.nodes] for pin in self._pins], dtype=float),
            places, distances, self._sampler().read(field.values, places) if len(places) else np.empty(0))
