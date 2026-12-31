# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""A flow in the 3D view: its layers, the times of a transient run and the particles on the streamlines."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import vtk
from PySide6 import QtCore

__all__ = ["FlowViewMixin"]


class FlowViewMixin:
    """``_flow_scene`` draws the flow (see ``flow.scene``); it is None while something else is shown."""

    def _init_flow_view(self) -> None:
        self._flow_scene: Any = None
        self._flow_times: list[float] = []
        self._show_flow_time: Callable[[float], None] | None = None
        self._region_box: Any = None
        self._particle_timer = QtCore.QTimer(self)
        self._particle_timer.setInterval(33)
        self._particle_timer.timeout.connect(self._move_particles)

    def show_flow(self, scene: Any) -> None:
        """Draw *scene* in place of what is shown. The symbols of the boundary conditions stay."""
        first = self._flow_scene is None
        self._awaited_display = None
        self._offer_result_settings(None)
        self._clear_highlight_actors()
        self._clear_edge_highlight_actors()
        self._clear_vertex_highlight_actors()
        self._remove_model()
        self._flow_scene = scene
        self.frame_part(scene.flow.surroundings)
        self._offer_section(False)
        scene.draw(self)
        self.flow_layers_changed()
        if first:
            omitted = (scene.flow.payload.get("reference") or {}).get("mirror")
            if omitted is not None:  # from there only the inside of the half body can be seen
                self.look_away_from(omitted)
            self._show_drawn_model()
        else:
            self._request_render()

    def flow_scene(self) -> Any:
        """The flow that is drawn, or None."""
        return self._flow_scene

    def flow_layers_changed(self) -> None:
        """Offer the tools that fit the drawn layers."""
        particles = self._flow_scene is not None and self._flow_scene.particles is not None
        self._btn_animate.setVisible(particles)
        if not particles:
            self.animate_particles(False)
        self._update_scene_scale()
        self._request_render()

    def _forget_flow(self) -> None:
        """The flow is about to be replaced by another model."""
        self.animate_particles(False)
        self._flow_scene = None
        self.frame_part(None)
        self._offer_section(True)

    def _offer_section(self, offered: bool) -> None:
        """A flow has a cut plane of its own, so the section of the model is put away."""
        if not offered:
            self._btn_section.setChecked(False)
        self._btn_section.setVisible(offered)

    # -- the region around a part ----------------------------------------------------------
    def show_region_box(self, corners: tuple[Any, Any] | None, near: tuple[Any, Any] | None = None) -> None:
        """Draw the limits of the flow region between two corners in mm, or remove them.

        *near* are the corners of what the view is fitted to, if the region is much larger than the part.
        """
        old = self._region_box
        if old is None and corners is None:
            return
        self.frame_part(None if near is None else np.column_stack(near))
        if old is not None:
            self.renderer.RemoveActor(old)
            self._region_box = None
        if corners is not None:
            low, high = corners
            box = vtk.vtkOutlineSource()
            box.SetBounds(low[0], high[0], low[1], high[1], low[2], high[2])
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(box.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.PickableOff()
            actor.GetProperty().SetColor(0.30, 0.55, 0.85)
            actor.GetProperty().SetLineWidth(1.8)
            actor.GetProperty().LightingOff()
            self.renderer.AddActor(actor)
            self._region_box = actor
        if old is None or corners is None:
            self._show_drawn_model()  # the box is much larger than the part
        else:
            self._request_render()

    # -- particles -------------------------------------------------------------------------
    def animate_particles(self, playing: bool) -> None:
        scene = self._flow_scene
        playing = bool(playing) and scene is not None and scene.particles is not None
        if playing == self._particle_timer.isActive():
            return
        if playing:
            self._particle_timer.start()
        else:
            self._particle_timer.stop()
        if scene is not None and scene.particles is not None:
            scene.particles.show(playing)
        with QtCore.QSignalBlocker(self._btn_animate):
            self._btn_animate.setChecked(playing)
        self._request_render()

    def _move_particles(self) -> None:
        scene = self._flow_scene
        if scene is None or scene.particles is None:
            self.animate_particles(False)
            return
        scene.particles.step()
        self._request_render()

    # -- times of a transient run ----------------------------------------------------------
    def play_flow(self, times: Sequence[float], shown: float, show: Callable[[float], None]) -> None:
        """Offer the saved times of a run in the player; *show* draws one of them."""
        times = [float(time) for time in times]
        if len(times) < 2:
            self.stop_flow()
            return
        if times != self._flow_times:
            self.player.set_times(times, "s", shortest_run_s=3.0)
        self._flow_times, self._show_flow_time = times, show
        self.player.mark_frame(min(range(len(times)), key=lambda index: abs(times[index] - shown)))
        self.player.show()

    def stop_flow(self) -> None:
        """Put the player away."""
        if self._flow_times:
            self.player.pause()
            self.player.hide()
        self._flow_times, self._show_flow_time = [], None

    def _show_flow_frame(self, frame: int) -> None:
        if self._show_flow_time is not None:
            self._show_flow_time(self._flow_times[frame])
