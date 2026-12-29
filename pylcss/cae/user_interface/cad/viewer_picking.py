# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Pick faces, edges and points in the viewer."""

from __future__ import annotations

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.mesh_surfaces import PATCH_NUMBER_BASE
from pylcss.cae.user_interface.entities import entity_count
from pylcss.translation import tr, tr_c
from pylcss.user_interface.common.theme_manager import make_primary

from .panels import ElidedLabel
from .viewer_mesh_faces import MeshFace

__all__ = ["PickingMixin"]

_PICK_HINT = tr("Drag to orbit · Ctrl+click add/remove · Shift+click remove")
_BOX_HINT = tr("Drag right: whole items · Drag left: every touched item · Ctrl add · Shift remove")
_SELECTED = (1.0, 0.55, 0.0)
# Faces that meet at a smaller angle than this, in degrees, count as tangent.
_TANGENT_ANGLE = 5.0


def tangent_neighbours(faces):
    """For each CAD face, the faces that continue it without a sharp edge."""
    owners = {}
    for index, face in enumerate(faces):
        for edge in face.Edges():
            bucket = owners.setdefault(edge.hashCode(), [])
            for known, members in bucket:
                if known.isSame(edge):
                    members.add(index)
                    break
            else:
                bucket.append((edge, {index}))
    neighbours = {index: set() for index in range(len(faces))}
    limit = np.cos(np.radians(_TANGENT_ANGLE))
    for edge, members in (item for bucket in owners.values() for item in bucket):
        if len(members) != 2:
            continue
        first, second = sorted(members)
        try:
            middle = edge.positionAt(0.5)
            smooth = faces[first].normalAt(middle).dot(faces[second].normalAt(middle)) > limit
        except Exception:
            # A degenerate edge, such as the tip of a cone, has no normal.
            continue
        if smooth:
            neighbours[first].add(second)
            neighbours[second].add(first)
    return neighbours


class PickingMixin:
    def _init_picking(self):
        self.face_placement_active = False
        self._picking_mode = self._edge_picking_mode = self._vertex_picking_mode = False
        # What the view shows, with the part of its surface or line that belongs to each entity.
        self._all_occ_faces, self._all_occ_edges, self._all_occ_vertices = [], [], []
        self._face_polydata_list, self._edge_pd_list = [], []
        self._face_map = {}  # drawn cell to face
        # What is picked, as indices and as entities, and its highlights.
        self._picked_face_indices, self._picked_edge_indices, self._picked_vertex_indices = [], [], []
        self._picked_occ_faces, self._picked_occ_edges, self._picked_occ_vertices = [], [], []
        self._highlight_actors, self._edge_highlight_actors, self._vertex_highlight_actors = [], [], []
        self._box_actor = None
        self._tangent_faces = None  # (faces, smooth neighbors of each)

    def _build_picking_toolbar(self):
        """The row above the model while something is picked or measured."""
        bar = QtWidgets.QWidget(self)
        bar.setObjectName("picking_toolbar")
        bar.setAttribute(QtCore.Qt.WA_StyledBackground)
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(12, 6, 12, 6)
        self._pick_icon_lbl = QtWidgets.QLabel(tr("Select faces"))
        self._pick_icon_lbl.setObjectName("PickTitle")
        self._pick_count_lbl = QtWidgets.QLabel()
        # In a narrow view only the hint gets shorter.
        self._pick_hint_lbl = ElidedLabel()
        self._pick_hint_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self._pick_hint_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        row.addWidget(self._pick_icon_lbl)
        row.addWidget(self._pick_count_lbl)
        row.addWidget(self._pick_hint_lbl, 1)

        self._btn_pick_box = QtWidgets.QPushButton(tr_c("selection", "Box"))
        self._btn_pick_box.setCheckable(True)
        self._btn_pick_box.setToolTip(
            tr("Select with a box. Drag to the right for what lies wholly inside, "
               "to the left for all it touches. Hidden items are left out."))
        self._btn_pick_box.toggled.connect(self._set_box_selection)
        self._btn_pick_tangent = QtWidgets.QPushButton(tr("Add tangent faces"))
        self._btn_pick_tangent.setToolTip(
            tr("Extend the picked faces over smooth edges, such as along a fillet."))
        self._btn_pick_tangent.clicked.connect(self._add_tangent_faces)
        self._btn_pick_done = make_primary(QtWidgets.QPushButton(tr("Done")))
        self._btn_pick_done.clicked.connect(self._on_pick_done)
        self._btn_pick_cancel = QtWidgets.QPushButton(tr("Cancel"))
        self._btn_pick_cancel.clicked.connect(self._on_pick_cancel)
        for button in (self._btn_pick_box, self._btn_pick_tangent, self._btn_pick_done, self._btn_pick_cancel):
            row.addWidget(button)
        self._stop_placement = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self._stop_placement.setEnabled(False)
        self._stop_placement.activated.connect(self._on_pick_cancel)
        bar.hide()
        return bar

    def _on_viewport_click(self, x, y, ctrl, shift):
        """Handle a click; the widget has checked that it is not a drag."""
        if self.face_placement_active:
            if not (ctrl or shift):
                self._on_placement_click(x, y)
        elif (kind := self._picking_kind()) is not None:
            index = self._entity_index_at(kind, x, y)
            if index is not None:
                self._set_picked(kind, self._apply_pick(self._picked_indices(kind), index, ctrl, shift))
        elif self._measuring:
            self._measure_click(x, y)
        elif self._probing:
            self._probe_click(x, y)

    def _picking_kind(self):
        """What the open picking session selects, or None."""
        if self._vertex_picking_mode:
            return "vertex"
        if self._edge_picking_mode:
            return "edge"
        return "face" if self._picking_mode else None

    def _picked_indices(self, kind):
        return {"face": self._picked_face_indices, "edge": self._picked_edge_indices,
                "vertex": self._picked_vertex_indices}[kind]

    def _set_picked(self, kind, indices):
        """Select the entities at *indices*, highlight them and tell the panel."""
        entities = {"face": self._all_occ_faces, "edge": self._all_occ_edges,
                    "vertex": self._all_occ_vertices}[kind]
        indices = [int(i) for i in dict.fromkeys(indices) if 0 <= int(i) < len(entities)]
        picked = [entities[i] for i in indices]
        if kind == "face":
            self._picked_face_indices, self._picked_occ_faces = indices, picked
            self._update_highlight_actors()
            self._report_pick_count(indices, "face")
        elif kind == "edge":
            self._picked_edge_indices, self._picked_occ_edges = indices, picked
            self._update_edge_highlight_actors()
            self._report_pick_count(indices, "edge")
        else:
            self._picked_vertex_indices, self._picked_occ_vertices = indices, picked
            self._update_vertex_highlight_actors()
            self._report_pick_count(indices, "vertex")

    # -- several at once -----------------------------------------------------------
    def _set_box_selection(self, enabled):
        """Let a drag with the left button draw a box instead of turning the view."""
        self._pick_hint_lbl.setText(_BOX_HINT if enabled else _PICK_HINT)
        self._draw_selection_box(None, None)

    def _on_box_dragged(self, start, end, finished, modifiers):
        """Draw the selection box and select what it holds when it is let go."""
        kind = self._picking_kind()
        if kind is None:
            return
        # Drawn to the right it takes whole items, to the left every touched one.
        touched = end.x() < start.x()
        if not finished:
            self._draw_selection_box(start, end, touched)
            return
        self._draw_selection_box(None, None)
        found = self._entities_in_box(kind, (start.x(), start.y()), (end.x(), end.y()), touched)
        current = self._picked_indices(kind)
        if modifiers & QtCore.Qt.ShiftModifier:
            found = [index for index in current if index not in found]
        elif modifiers & QtCore.Qt.ControlModifier:
            found = [*current, *found]
        self._set_picked(kind, found)

    def _draw_selection_box(self, start, end, touched=False):
        if self._box_actor is None:
            data = vtk.vtkPolyData()
            data.SetPoints(vtk.vtkPoints())
            data.GetPoints().SetNumberOfPoints(4)
            polygon, outline = vtk.vtkCellArray(), vtk.vtkCellArray()
            polygon.InsertNextCell(4, (0, 1, 2, 3))
            outline.InsertNextCell(5, (0, 1, 2, 3, 0))
            data.SetPolys(polygon)
            data.SetLines(outline)
            colors = vtk.vtkUnsignedCharArray()
            colors.SetNumberOfComponents(4)
            colors.InsertNextTuple4(140, 216, 255, 255)
            colors.InsertNextTuple4(140, 216, 255, 45)
            data.GetCellData().SetScalars(colors)
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetInputData(data)
            self._box_actor = vtk.vtkActor2D()
            self._box_actor.SetMapper(mapper)
            self._box_actor.GetProperty().SetLineWidth(1.5)
            self._box_actor.PickableOff()
            self.bc_renderer.AddViewProp(self._box_actor)
        self._box_actor.SetVisibility(start is not None)
        if start is not None:
            points = self._box_actor.GetMapper().GetInput().GetPoints()
            corners = ((start.x(), start.y()), (end.x(), start.y()), (end.x(), end.y()), (start.x(), end.y()))
            for index, (x, y) in enumerate(corners):
                points.SetPoint(index, x, y, 0.0)
            points.Modified()
            # Blue takes whole items, green every touched one.
            colors = self._box_actor.GetMapper().GetInput().GetCellData().GetScalars()
            rgb = (150, 235, 160) if touched else (140, 216, 255)
            colors.SetTuple4(0, *rgb, 255)
            colors.SetTuple4(1, *rgb, 45)
            colors.Modified()
            self._box_actor.GetMapper().GetInput().Modified()
        self._request_render()

    def _add_tangent_faces(self):
        """Extend the picked faces over every edge that is smooth."""
        if self._picking_kind() != "face" or not self._picked_face_indices:
            return
        if any(isinstance(face, MeshFace) for face in self._all_occ_faces):
            # Faces of a mesh part already end only at sharp edges.
            return
        if self._tangent_faces is None or self._tangent_faces[0] is not self._all_occ_faces:
            self._tangent_faces = (self._all_occ_faces, tangent_neighbours(self._all_occ_faces))
        neighbours = self._tangent_faces[1]
        picked, waiting = list(self._picked_face_indices), list(self._picked_face_indices)
        while waiting:
            for index in sorted(neighbours[waiting.pop()]):
                if index not in picked:
                    picked.append(index)
                    waiting.append(index)
        self._set_picked("face", picked)

    @staticmethod
    def _apply_pick(indices, index, ctrl_held, shift_held):
        """New picked list: click replaces, Ctrl+click toggles, Shift+click removes."""
        if shift_held:
            return [i for i in indices if i != index]
        if not ctrl_held:
            return [index]
        if index in indices:
            return [i for i in indices if i != index]
        return list(indices) + [index]

    def _report_pick_count(self, indices, entity):
        self._pick_count_lbl.setText(tr("{items} selected", items=entity_count(len(indices), entity)))
        self.pick_selection_changed.emit(list(indices))

    def finish_picking(self):
        """Confirm the picking session, as the Done button does."""
        if self._picking_mode or self._edge_picking_mode or self._vertex_picking_mode:
            self._on_pick_done()

    def _shown_face_indices(self, stored_indices):
        """Positions of the stored faces in the view; -1 for one that is not there."""
        # Faces of a mesh part are stored by the number of their surface.
        surfaces = {}
        for position, face in enumerate(self._all_occ_faces):
            if isinstance(face, MeshFace):
                surfaces[face.number] = surfaces[face.earlier_number] = position
        if not surfaces:
            return [int(index) for index in stored_indices]
        return [surfaces.get(int(index), -1) if int(index) >= PATCH_NUMBER_BASE else int(index)
                for index in stored_indices]

    def preset_picked(self, indices):
        """Start the active picking mode with *indices* already selected."""
        kind = self._picking_kind()
        if kind is None:
            return
        if kind == "face":
            indices = self._shown_face_indices(indices)
        self._set_picked(kind, indices)

    def _exit_other_picking_modes(self, keep):
        """Leave every picking mode except *keep* before entering it.

        Each mode has its own flag, and only one of them may be set. Otherwise the old mode would
        come back when the new one ends.
        """
        self.stop_measuring()
        self.stop_probing()
        if self.face_placement_active:
            self._on_pick_cancel()
        if keep != "face" and self._picking_mode:
            self.disable_picking_mode()
        if keep != "edge" and self._edge_picking_mode:
            self.disable_edge_picking_mode()
        if keep != "vertex" and self._vertex_picking_mode:
            self.disable_vertex_picking_mode()

    def _show_picking_controls(self, title):
        self._pick_icon_lbl.setText(title)
        self._pick_hint_lbl.setText(_PICK_HINT)
        self._report_pick_count([], self._picking_kind())
        self._btn_pick_box.show()
        self._btn_pick_tangent.setVisible(self._picking_mode)
        self._stop_placement.setEnabled(True)
        self._picking_toolbar.show()
        self.vtkWidget.setCursor(QtGui.QCursor(QtCore.Qt.CrossCursor))

    def _hide_picking_controls(self):
        self._btn_pick_box.setChecked(False)
        self._btn_pick_box.hide()
        self._btn_pick_tangent.hide()
        self._picking_toolbar.hide()
        self._stop_placement.setEnabled(False)
        self._disable_hover_preselect()
        self.vtkWidget.setCursor(QtGui.QCursor(QtCore.Qt.ArrowCursor))

    def enable_picking_mode(self):
        """Switch the viewer into face-selection picking mode."""
        self._exit_other_picking_modes("face")
        self._picking_mode = True
        self._picked_face_indices = []
        self._picked_occ_faces = []
        self._clear_highlight_actors()

        self._show_picking_controls(tr("Select faces"))
        self._enable_hover_preselect("face")

    def disable_picking_mode(self):
        """End face picking."""
        self._picking_mode = False
        self._hide_picking_controls()
        self._clear_highlight_actors()

    def enable_face_placement(self, title, *, once=False):
        """Place conditions with clicks while keeping normal camera controls; *once* takes one click."""
        self._exit_other_picking_modes(None)
        self.face_placement_active = True
        self._pick_icon_lbl.setText(title)
        self._pick_hint_lbl.setText(tr("Click a face · Drag to orbit"))
        self._pick_count_lbl.hide()
        self._btn_pick_done.hide()
        self._btn_pick_box.hide()
        self._btn_pick_tangent.hide()
        self._btn_pick_cancel.setText(tr("Cancel (Esc)") if once else tr("Stop adding (Esc)"))
        self._stop_placement.setEnabled(True)
        self._picking_toolbar.show()
        self._enable_hover_preselect("face")
        self.vtkWidget.setCursor(QtGui.QCursor(QtCore.Qt.CrossCursor))

    def disable_face_placement(self):
        if not self.face_placement_active:
            return
        self.face_placement_active = False
        self._picking_toolbar.hide()
        self._stop_placement.setEnabled(False)
        self._btn_pick_cancel.setText(tr("Cancel"))
        self._btn_pick_done.show()
        self._pick_count_lbl.show()
        self._pick_hint_lbl.setText(_PICK_HINT)
        self._disable_hover_preselect()
        self.vtkWidget.setCursor(QtGui.QCursor(QtCore.Qt.ArrowCursor))

    def _on_placement_click(self, x, y):
        if not self.face_placement_active:
            return
        index = self._face_near(x, y)
        if index is None or not 0 <= index < len(self._all_occ_faces):
            return
        self.placement_face_clicked.emit(int(index))

    def _highlight_faces(self, indices, color, edge_color, line_width):
        """Colored copies of faces with their outlines, drawn over the model."""
        surface, outline = vtk.vtkAppendPolyData(), vtk.vtkAppendPolyData()
        for index in indices:
            data = self._face_polydata_list[index] if 0 <= index < len(self._face_polydata_list) else None
            if data is None:
                continue
            border = vtk.vtkFeatureEdges()
            border.SetInputData(data)
            border.ColoringOff()
            border.FeatureEdgesOff()
            border.NonManifoldEdgesOff()
            border.Update()
            surface.AddInputData(data)
            outline.AddInputData(border.GetOutput())
        if not surface.GetNumberOfInputConnections(0):
            return
        for source, drawn_in, offset in ((surface, color, -2.0), (outline, edge_color, -4.0)):
            source.Update()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(source.GetOutput())
            mapper.ScalarVisibilityOff()
            # Draw the highlight slightly in front of its face, or it flickers when the view turns.
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(offset, offset)
            mapper.SetRelativeCoincidentTopologyLineOffsetParameters(offset, offset)
            self._cut_with_section(mapper)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            look = actor.GetProperty()
            look.SetColor(*drawn_in)
            look.SetLineWidth(line_width * self._pixel_ratio())
            # Partly unlit, so that a face turned from the light keeps its hue.
            look.SetAmbient(0.5 if source is surface else 1.0)
            look.SetDiffuse(0.6 if source is surface else 0.0)
            self.renderer.AddActor(actor)
            self._highlight_actors.append(actor)

    def _update_highlight_actors(self):
        """Re-render face highlights for currently selected faces."""
        self._clear_highlight_actors()
        self._highlight_faces(self._picked_face_indices, _SELECTED, (1.0, 0.85, 0.2), 2.5)
        self._request_render()

    def _clear_highlight_actors(self):
        """Remove all highlight actors from the scene."""
        for actor in self._highlight_actors:
            self.renderer.RemoveActor(actor)
        self._highlight_actors = []

    def enable_edge_picking_mode(self):
        """Begin picking CAD edges if the current geometry has any."""
        if self._edge_actor is None or not self._all_occ_edges:
            return False
        self._exit_other_picking_modes("edge")
        self._edge_picking_mode = True
        self._picked_edge_indices = []
        self._picked_occ_edges = []
        self._clear_edge_highlight_actors()

        self._show_picking_controls(tr("Select edges"))

        # The edges to choose from are shown even when the display hides them.
        self._edge_actor.SetVisibility(1)

        self._enable_hover_preselect("edge")
        return True

    def disable_edge_picking_mode(self):
        """End edge picking."""
        self._edge_picking_mode = False
        self._hide_picking_controls()
        self._clear_edge_highlight_actors()

        if self._edge_actor is not None:
            self._edge_actor.SetVisibility(1 if self._show_edges else 0)

    def _update_edge_highlight_actors(self):
        """Color the selected edges."""
        self._clear_edge_highlight_actors()
        self._edge_highlight_actors = self._highlighted("edge", self._picked_edge_indices)

    def _highlighted(self, kind, indices):
        actors = [self._entity_actor(kind, index, _SELECTED) for index in indices]
        actors = [actor for actor in actors if actor is not None]
        for actor in actors:
            self._entity_renderer(kind).AddActor(actor)
        self._request_render()
        return actors

    def _clear_edge_highlight_actors(self):
        """Remove all edge highlight actors from the scene."""
        for actor in self._edge_highlight_actors:
            self._entity_renderer("edge").RemoveActor(actor)
        self._edge_highlight_actors = []

    def enable_vertex_picking_mode(self):
        """Switch the viewer into CAD-vertex picking mode."""
        if self._vertex_actor is None or not self._all_occ_vertices:
            return False
        self._exit_other_picking_modes("vertex")
        self._vertex_picking_mode = True
        self._picked_vertex_indices = []
        self._picked_occ_vertices = []
        self._clear_vertex_highlight_actors()
        self._show_picking_controls(tr("Select vertices"))
        self._vertex_actor.SetVisibility(1)
        self._enable_hover_preselect("vertex")
        self._request_render()
        return True

    def disable_vertex_picking_mode(self):
        """End vertex picking."""
        self._vertex_picking_mode = False
        self._hide_picking_controls()
        self._clear_vertex_highlight_actors()
        self._pick_icon_lbl.setText(tr("Select faces"))
        if self._vertex_actor is not None:
            self._vertex_actor.SetVisibility(0)
        self._request_render()

    def _update_vertex_highlight_actors(self):
        self._clear_vertex_highlight_actors()
        self._vertex_highlight_actors = self._highlighted("vertex", self._picked_vertex_indices)

    def _clear_vertex_highlight_actors(self):
        for actor in self._vertex_highlight_actors:
            self._entity_renderer("vertex").RemoveActor(actor)
        self._vertex_highlight_actors = []

    def _on_pick_done(self):
        """Take over the picked entities and end the picking."""
        if self._vertex_picking_mode:
            picked = list(self._picked_occ_vertices)
            self.disable_vertex_picking_mode()
            self.vertex_picked.emit(picked)
            return
        if self._edge_picking_mode:
            picked = list(self._picked_occ_edges)
            self.disable_edge_picking_mode()
            self.edge_picked.emit(picked)
            return
        picked = list(self._picked_occ_faces)
        picked_indices = list(self._picked_face_indices)
        self.disable_picking_mode()
        # Keep the picked faces visible in a weaker color
        self._highlight_faces(picked_indices, (1.0, 0.6, 0.1), (1.0, 0.85, 0.2), 1.5)
        self._request_render()
        self.face_picked.emit(picked)

    def _on_pick_cancel(self):
        """User cancelled picking."""
        if self._measuring:
            self.stop_measuring()
            return
        if self.face_placement_active:
            self.disable_face_placement()
        elif self._vertex_picking_mode:
            self.disable_vertex_picking_mode()
        elif self._edge_picking_mode:
            self.disable_edge_picking_mode()
        else:
            self.disable_picking_mode()
        self.picking_cancelled.emit()

    def highlight_faces(self, face_indices):
        """Highlight faces by their index."""
        self._clear_highlight_actors()
        self._highlight_faces(self._shown_face_indices(face_indices), (1.0, 0.6, 0.1), (1.0, 0.85, 0.2), 1.5)
        self._request_render()

    def highlight_edges(self, edge_indices):
        """Highlight stored CAD-edge indices on the current shape."""
        self._picked_edge_indices = [
            int(index)
            for index in edge_indices
            if 0 <= int(index) < len(self._all_occ_edges)
        ]
        self._update_edge_highlight_actors()

    def highlight_vertices(self, vertex_indices):
        """Highlight stored CAD-vertex indices on the current shape."""
        self._picked_vertex_indices = [
            int(index)
            for index in vertex_indices
            if 0 <= int(index) < len(self._all_occ_vertices)
        ]
        self._update_vertex_highlight_actors()
