# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Section tool: cuts the shown model open with a plane."""

from __future__ import annotations

import numpy as np
import vtk
from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.number_input import TrimmedDoubleSpinBox
from pylcss.translation import tr

__all__ = ["SectionMixin"]

_AXES = ("X", "Y", "Z")
_MAX_CAPPED_LATTICE_FACES = 250_000
_LIGHT = "//VTK::Light::Impl"  # the place in the VTK shader where a pixel gets its color


class SectionMixin:
    """Cuts the drawn data; the study and its results stay whole."""

    def _init_section(self):
        self._section_enabled = False
        self._section_plane = vtk.vtkPlane()
        self._section_fraction = 0.5  # place of the plane between both ends of the model
        self._section_keeps_upper = True
        self._section_show_interior = False  # the shown body is a lattice
        self.forget_section_state()

    # -- the tools ---------------------------------------------------------------------
    def _build_section_tools(self):
        self._btn_section = self._tool(
            tr("Section"),
            tr("Cut the model open with a plane along X, Y or Z. Only the picture changes."),
            checkable=True,
        )
        self._btn_section.toggled.connect(self._toggle_section_cut)
        self._tools_row.addWidget(self._btn_section)

        self._section_axis = QtWidgets.QComboBox()
        self._section_axis.addItems(_AXES)
        self._section_axis.setFixedWidth(52)
        self._section_axis.setAccessibleName(tr("Direction of the section plane"))
        self._section_axis.setToolTip(tr("Direction of the section plane"))
        self._section_axis.currentIndexChanged.connect(self._open_section_toward_camera)

        self._section_timer = QtCore.QTimer(self)
        self._section_timer.setSingleShot(True)
        self._section_timer.setInterval(33)
        self._section_timer.timeout.connect(self._update_section_cut)
        self._section_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._section_slider.setRange(0, 100)
        self._section_slider.setValue(50)
        self._section_slider.setFixedWidth(110)
        self._section_slider.setAccessibleName(tr("Position of the section plane"))
        self._section_slider.setToolTip(tr("Move the section plane through the model."))
        self._section_slider.sliderPressed.connect(self._on_interaction_start)
        self._section_slider.sliderReleased.connect(self._on_section_slider_released)
        self._section_slider.valueChanged.connect(self._on_section_slider_changed)

        self._section_place = TrimmedDoubleSpinBox()
        self._section_place.setSuffix(" mm")
        self._section_place.setFixedWidth(108)
        self._section_place.setAccessibleName(tr("Position of the section plane"))
        self._section_place.setToolTip(tr("Position of the section plane"))
        self._section_place.valueChanged.connect(self._on_section_place_entered)

        self._btn_section_flip = self._tool(tr("Flip"), tr("Show the other half of the model"))
        self._btn_section_flip.clicked.connect(self._flip_section)

        self._section_tools = (
            self._section_axis, self._section_slider, self._section_place, self._btn_section_flip)
        for widget in self._section_tools:
            self._tools_row.addWidget(widget)
            widget.hide()

    def _toggle_section_cut(self, visible):
        self._section_enabled = bool(visible)
        for widget in self._section_tools:
            widget.setVisible(self._section_enabled)
        if self._section_enabled:
            self._open_section_toward_camera()
        else:
            self._update_section_cut()

    def _open_section_toward_camera(self, *_args):
        """Take away the half in front, so that the cut face can be seen."""
        view = self.renderer.GetActiveCamera().GetDirectionOfProjection()
        self._section_keeps_upper = view[self._section_axis.currentIndex()] > -1e-6
        self._update_section_cut()

    def _flip_section(self):
        self._section_keeps_upper = not self._section_keeps_upper
        self._update_section_cut()

    def _on_section_slider_released(self):
        self._section_timer.stop()
        self._update_section_cut()
        self._on_interaction_end()

    def _on_section_slider_changed(self, value):
        self._section_fraction = 0.01 * value
        if not self._section_slider.isSliderDown():
            self._section_timer.stop()
            self._update_section_cut()
        elif not self._section_timer.isActive():
            self._section_timer.start()

    def _on_section_place_entered(self, place):
        low, high = self._section_extent()
        if high > low:
            self._section_fraction = min(max((place - low) / (high - low), 0.0), 1.0)
        self._update_section_cut()

    def _show_section_place(self):
        """Let the slider and the field show the position of the plane."""
        low, high = self._section_extent()
        with QtCore.QSignalBlocker(self._section_slider):
            self._section_slider.setValue(round(100.0 * self._section_fraction))
        with QtCore.QSignalBlocker(self._section_place):
            self._section_place.setDecimals(2 if high - low >= 1.0 else 4)
            self._section_place.setRange(low, high)
            self._section_place.setSingleStep(max(0.01 * (high - low), 10.0 ** -self._section_place.decimals()))
            self._section_place.setValue(low + self._section_fraction * (high - low))

    # -- the plane -----------------------------------------------------------------------
    def _section_is_cut(self):
        return self._section_enabled and self._section_actor is not None and (
            self._section_actor is self.current_actor)

    def _section_side(self, points):
        """Distance to the section plane, positive on the side that is kept."""
        origin, normal = (np.asarray(value) for value in (
            self._section_plane.GetOrigin(), self._section_plane.GetNormal()))
        return (np.asarray(points, dtype=float).reshape(-1, 3) - origin) @ normal

    def _section_extent(self):
        """Both ends of the uncut model along the section axis."""
        if self._section_bounds is None:
            return 0.0, 0.0
        axis = self._section_axis.currentIndex()
        return self._section_bounds[2 * axis], self._section_bounds[2 * axis + 1]

    def _place_section_plane(self):
        axis = self._section_axis.currentIndex()
        low, high = self._section_extent()
        origin = np.reshape(self._section_bounds, (3, 2)).mean(axis=1)
        origin[axis] = low + self._section_fraction * (high - low)
        normal = np.zeros(3)
        normal[axis] = 1.0 if self._section_keeps_upper else -1.0
        # The clip filters observe the plane and run again at the next frame.
        self._section_plane.SetOrigin(*origin)
        self._section_plane.SetNormal(*normal)
        self._show_section_place()

    def _update_section_cut(self):
        """Cut what is shown now, or show it whole again."""
        actor = self.current_actor
        if actor is None or actor.GetMapper() is None:
            return
        if not self._section_enabled:
            self._clear_section_clip()
        else:
            if self._section_actor is not actor or self._section_mapper is not actor.GetMapper():
                self._clear_section_clip()
                if not self._arm_section_clip(actor):
                    return
            self._place_section_plane()
        self._cut_section_followers()
        self._request_render()

    def _cut_with_section(self, mapper):
        """Hide what a mapper draws on the side that the section takes away."""
        mapper.RemoveAllClippingPlanes()
        if self._section_is_cut():
            mapper.AddClippingPlane(self._section_plane)

    def _cut_section_followers(self):
        """Edges, highlights and marks end where the model is cut."""
        followers = [
            self._edge_actor, self._vertex_actor, self._undeformed_actor, *self._highlight_actors,
            *self._edge_highlight_actors, *self._vertex_highlight_actors, *self._region_actors,
            *self._companion_actors,
            *self._result_extrema_actors, self._crash_scene and self._crash_scene.weld_actor,
            *(mark["props"][0] for mark in self._pin_marks),
            *(actor for actor in self._bc_overlay_actors if getattr(actor, "_bc_on_model", False))]
        for actor in followers:
            if isinstance(actor, vtk.vtkActor):
                self._cut_with_section(actor.GetMapper())

    # -- the data ------------------------------------------------------------------------
    def register_section_volume(self, actor, dataset):
        """Record the volume mesh a surface actor was extracted from.

        A result is drawn as a surface to save time. Cutting a surface only opens a hollow shell;
        cutting the volume gives a solid cut face with the result on it.
        """
        self._section_volume = actor, dataset

    def register_section_surface(self, actor, dataset):
        """Record the closed boundary a surface actor was made from.

        The drawn copy has its points doubled along sharp edges for the lighting, and so it is no
        longer closed. The boundary of a lattice also has inner shells around its pores.
        """
        self._section_surface = actor, dataset

    def forget_section_state(self):
        """Forget the data of the section when its actor is removed."""
        self._section_actor = None
        self._section_mapper = None
        self._section_source = None  # what the actor draws without a section
        self._section_bounds = None  # of the uncut model, which the slider refers to
        self._section_volume = None, None
        self._section_surface = None, None

    def _clear_section_clip(self):
        """Show the whole model again after a section."""
        mapper, source = self._section_mapper, self._section_source
        if self._section_actor is not None:
            self._section_actor.GetShaderProperty().ClearFragmentShaderReplacement(_LIGHT, False)
            mapper.RemoveAllClippingPlanes()
        self._section_actor = None
        self._section_mapper = None
        self._section_source = None
        self._section_bounds = None
        if mapper is not None and source is not None:
            mapper.RemoveAllInputConnections(0)
            mapper.SetInputData(source)

    def _arm_section_clip(self, actor):
        """Let the mapper of an actor draw its data cut by the plane.

        A clipping plane of the mapper would only hide a part of the surface, and a solid would
        look hollow. A lattice with many pores gets one all the same, because closing them can take
        minutes.
        """
        mapper = actor.GetMapper()
        mapper.Update()
        displayed = mapper.GetInput()
        if displayed is None:
            return False
        dataset = displayed
        for owner, registered in (self._section_volume, self._section_surface):
            if owner is actor and registered is not None and registered.GetNumberOfCells() > 0:
                dataset = registered
        bounds = dataset.GetBounds()
        if bounds[0] > bounds[1]:
            return False
        shows_field = bool(mapper.GetScalarVisibility()) and dataset.GetPointData().GetScalars() is not None
        if dataset is self._section_surface[1] and self._section_show_interior and (
                dataset.GetNumberOfPolys() > _MAX_CAPPED_LATTICE_FACES):
            mapper.AddClippingPlane(self._section_plane)
            self._paint_inside(actor)
        else:
            clipper = self._section_filter(dataset, shows_field)
            if clipper is None:
                return False
            mapper.SetInputConnection(clipper.GetOutputPort())
            self._section_source = displayed
        self._section_actor = actor
        self._section_mapper = mapper
        self._section_bounds = tuple(bounds)
        return True

    @staticmethod
    def _paint_inside(actor):
        """Give the inside of the surface one color without light and shadow.

        Whoever looks into the material through the cut sees only the inside, so the walls look closed.
        """
        color = ", ".join(f"{min(1.0, 1.7 * part):.3f}" for part in actor.GetProperty().GetColor())
        actor.GetShaderProperty().AddFragmentShaderReplacement(
            _LIGHT, False, f"{_LIGHT}\nif (!gl_FrontFacing) gl_FragData[0] = vec4({color}, 1.0);\n", False)

    def _section_filter(self, dataset, shows_field):
        """A filter that cuts a dataset, or None if it has no faces."""
        if not isinstance(dataset, vtk.vtkPolyData):
            return self._clip(vtk.vtkTableBasedClipDataSet(), dataset)
        if dataset.GetNumberOfPolys() == 0:
            return None
        if shows_field:
            # Closing the opening would drop the values at the points.
            return self._clip(vtk.vtkClipPolyData(), dataset)
        planes = vtk.vtkPlaneCollection()
        planes.AddItem(self._section_plane)
        clipper = vtk.vtkClipClosedSurface()
        clipper.SetInputData(dataset)
        clipper.SetClippingPlanes(planes)
        clipper.GenerateFacesOn()
        clipper.GenerateOutlineOff()
        clipper.SetScalarModeToNone()
        if dataset is not self._section_surface[1]:
            return clipper
        # Automatic orientation would turn the shells around pores outward and fill the pores.
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(clipper.GetOutputPort())
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOff()
        normals.SplittingOn()
        normals.SetFeatureAngle(50.0)
        return normals

    def _clip(self, clipper, dataset):
        clipper.SetInputData(dataset)
        clipper.SetClipFunction(self._section_plane)
        return clipper
