# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The camera of the 3D view.

The model turns about its center. A view that shows only a detail turns about the model in
its middle, so that the detail stays in sight, as in SolidWorks. The user can choose another
point, as in Ansys and HyperMesh. A view that the user has zoomed or panned is not fitted
again when the model is redrawn.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6 import QtCore

from .camera_motion import CameraPose, camera_look, orbit_camera, roll_camera
from .navigation_cube import NavCubeWidget

__all__ = ["CameraMixin"]

_ANIMATION_MS = 260
# Half the height of a view that shows no more than a detail, in diagonals of the model.
_DETAIL = 0.25
# Room for a symbol and its name around the model, in logical pixels.
_SYMBOL_MARGIN = 44.0
# Camera window center that places the model left of the legend.
_LEGEND_WINDOW_CENTER = 0.13
_MARK_COLOR, _MARK_SIZE = (0.45, 0.66, 1.0), 11.0
_MARK_MS = 900
# Places of the view, the nearest to its middle first.
_RAYS = sorted(((x, y) for x in np.linspace(0.05, 0.95, 13) for y in np.linspace(0.05, 0.95, 13)),
               key=lambda place: np.hypot(place[0] - 0.5, place[1] - 0.5))


class CameraMixin:
    """Fits, turns and rolls the view."""

    def _build_nav_cube(self):
        cube = NavCubeWidget(self, self.vtkWidget, self.renderer)
        cube.view_requested.connect(self._set_camera_view)
        cube.roll_requested.connect(self._roll_camera)
        cube.orbit_started.connect(self.begin_orbit)
        cube.orbit_requested.connect(self.orbit_by)
        cube.orbit_finished.connect(self.end_orbit)
        return cube

    def _init_camera(self):
        self._view_is_fitted = True
        self._fitted_with_symbols = False
        self._chosen_pivot = None  # the turning point that the user has set
        self._pivot = None  # the turning point of the drag that is going on
        self._animate_views = True
        self._camera_move: Callable[[float], None] | None = None
        self._camera_clock = QtCore.QElapsedTimer()
        self._camera_timer = QtCore.QTimer(self)
        self._camera_timer.setInterval(16)
        self._faced_axis = None  # of a flat model that is looked at straight on
        self._framed_part = None  # the part of the scene that the view is fitted to; None for all of it
        self._camera_timer.timeout.connect(self._step_camera_animation)
        self._mark_timer = QtCore.QTimer(self)
        self._mark_timer.setInterval(_MARK_MS)
        self._mark_timer.setSingleShot(True)
        self._mark_timer.timeout.connect(self._hide_pivot_mark)
        self._pivot_mark = self._dots([(0.0, 0.0, 0.0)], _MARK_COLOR, _MARK_SIZE)
        self._pivot_mark.VisibilityOff()
        self.bc_renderer.AddActor(self._pivot_mark)

    # -- extent of the scene -------------------------------------------------------------
    def _scene_bounds(self, *more):
        """The extent of all that is shown and of *more*, or None.

        The hidden half of a section belongs to it, so that the turning center does not
        move with the section plane.
        """
        if self._framed_part is not None:
            return self._framed_part
        extents = [self.renderer.ComputeVisiblePropBounds(), *more]
        if self._section_is_cut():
            extents.append(self._section_bounds)
        extents = np.array([extent for extent in extents if extent is not None and extent[0] <= extent[1]])
        if not len(extents):
            return None
        return np.column_stack([extents[:, ::2].min(axis=0), extents[:, 1::2].max(axis=0)])

    def _scene_center(self):
        bounds = self._scene_bounds()
        if bounds is None:
            return np.asarray(self.renderer.GetActiveCamera().GetFocalPoint(), dtype=float)
        return bounds.mean(axis=1)

    def _whole_scene_in_view(self):
        bounds = self._scene_bounds()
        if bounds is None:
            return True
        corners = np.array(np.meshgrid(*bounds)).reshape(3, -1).T
        screen = self._to_screen(corners) / self.renderer.GetSize()
        return bool(np.all(np.isfinite(screen)) and screen.min() >= 0.0 and screen.max() <= 1.0)

    def _shows_only_a_detail(self):
        if self._whole_scene_in_view():
            return False
        return self._model_place()[2] < _DETAIL * self._model_size() or not self._center_in_view()

    # -- fitting ---------------------------------------------------------------------------
    def _frame_scene(self):
        """Move the camera until the model fits, with its symbols and the legend."""
        camera = self.renderer.GetActiveCamera()
        beside_legend = self.legend.shown
        camera.SetWindowCenter(_LEGEND_WINDOW_CENTER if beside_legend else 0.0, 0.0)
        bounds = self._scene_bounds(self._motion_bounds)
        if bounds is None:
            return
        self.renderer.ResetCamera(bounds.ravel().tolist())
        room = 1.18 if beside_legend else 1.0
        self._fitted_with_symbols = self._shows_symbols()
        if self._fitted_with_symbols:
            # Symbols and names keep their size on the screen.
            side = min(self.vtkWidget.width(), self.vtkWidget.height())
            room *= side / max(side - 2.0 * _SYMBOL_MARGIN, 0.5 * side)
        if camera.GetParallelProjection():
            camera.SetParallelScale(camera.GetParallelScale() * room)
        else:
            camera.Dolly(1.0 / room)
        self._remember_model_place()
        self._view_is_fitted = True
        self._chosen_pivot = None

    def _shows_symbols(self):
        return bool(self._show_bc_overlay and self._bc_symbols is not None and self._bc_symbols.has_symbols())

    def _fit_visible_geometry(self):
        """Fit the view to everything that is shown."""
        self._stop_camera_animation()
        self._frame_scene()
        self._update_scene_scale()
        self._camera_moved()

    def _show_drawn_model(self):
        """Fit the view to a model that was just drawn, unless the user has zoomed or panned."""
        if self._view_is_fitted:
            self._fit_visible_geometry()
        else:
            self._update_scene_scale()
            self._camera_moved()

    def frame_part(self, bounds):
        """Fit the view to a part of the scene, ``(low, high)`` along each axis; None for all of it."""
        self._framed_part = None if bounds is None else np.asarray(bounds, dtype=float)

    def look_away_from(self, side):
        """Stand on the other side if the camera is on this *side* of the model, a direction along an axis."""
        camera = self.renderer.GetActiveCamera()
        side, focal = np.asarray(side, dtype=float), np.asarray(camera.GetFocalPoint())
        arm, up = np.asarray(camera.GetPosition()) - focal, np.asarray(camera.GetViewUp())
        if arm @ side <= 1e-6 * camera.GetDistance():
            return
        self._stop_camera_animation()
        camera.SetPosition(*(focal + arm - 2.0 * (arm @ side) * side))
        camera.SetViewUp(*(up - 2.0 * (up @ side) * side))

    def forget_view(self):
        """Fit the view to the next model that is drawn."""
        self._framed_part = None
        self._view_is_fitted = True
        self._chosen_pivot = None

    def _on_view_resized(self):
        if self._view_is_fitted and self._camera_move is None:
            self._frame_scene()
            self._camera_moved()

    def _set_camera_view(self, direction, view_up):
        """Look at the whole model from a direction."""
        self._stop_camera_animation()
        camera = self.renderer.GetActiveCamera()
        start = CameraPose.of(camera)
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        camera.SetPosition(*(focal + start.distance * np.asarray(direction, dtype=float)))
        camera.SetViewUp(*view_up)
        self._frame_scene()
        end = CameraPose.of(camera)
        self._animate_camera(lambda share: start.toward(end, share).apply(camera))

    def face_plane(self, axis):
        """Look along *axis* at a 2D model, and from a corner again at the body that follows one (None)."""
        if axis == self._faced_axis:
            return
        self._faced_axis = axis
        self._stop_camera_animation()
        camera = self.renderer.GetActiveCamera()
        direction, view_up = {
            0: ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), 1: ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            2: ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))}.get(axis, ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)))
        camera.SetPosition(*(np.asarray(camera.GetFocalPoint()) + camera.GetDistance() * np.asarray(direction)))
        camera.SetViewUp(*view_up)
        self._show_drawn_model()

    # -- turning -----------------------------------------------------------------------------
    def turning_point(self):
        """The point that the view turns about."""
        if self._chosen_pivot is not None:
            return self._chosen_pivot
        if self._shows_only_a_detail():
            size = np.asarray(self.renderer.GetSize())
            for place in _RAYS:
                hit = self._surface_hit(*(size * place))
                if hit is not None:
                    return hit[0]
        return self._scene_center()

    def choose_turning_point(self, point):
        """Turn about a point of the model from now on; None goes back to the center."""
        self._chosen_pivot = None if point is None else np.asarray(point, dtype=float)
        self._show_pivot_mark(self.turning_point())
        self._mark_timer.start()

    def begin_orbit(self):
        self._stop_camera_animation()
        self._pivot = self.turning_point()
        self._show_pivot_mark(self._pivot)
        self._on_interaction_start()

    def orbit_by(self, azimuth, elevation):
        """Turn the view by degrees during a drag."""
        orbit_camera(self.renderer.GetActiveCamera(), azimuth, elevation, self._pivot)
        self._camera_moved()

    def roll_by(self, degrees):
        """Turn the picture clockwise by degrees during a drag."""
        roll_camera(self.renderer.GetActiveCamera(), degrees, self._pivot)
        self._camera_moved()

    def end_orbit(self):
        self._pivot = None
        self._hide_pivot_mark()
        self._on_interaction_end()

    def _roll_camera(self, degrees):
        """Turn the picture clockwise with an animation."""
        self._turn_smoothly(roll_camera, degrees)

    def turn_view(self, azimuth, elevation):
        """Turn the view by degrees with an animation."""
        self._turn_smoothly(orbit_camera, azimuth, elevation)

    def _turn_smoothly(self, turn, *degrees):
        self._finish_camera_animation()
        camera, pivot, degrees = self.renderer.GetActiveCamera(), self.turning_point(), np.array(degrees)
        done = 0.0

        def move(share):
            nonlocal done
            turn(camera, *((share - done) * degrees), pivot)
            done = share

        self._animate_camera(move)

    # -- the mark at the turning point ----------------------------------------------------------
    def _show_pivot_mark(self, point):
        self._mark_timer.stop()
        self._pivot_mark.SetPosition(*point)
        self._pivot_mark.VisibilityOn()
        self._request_render()

    def _hide_pivot_mark(self):
        self._pivot_mark.VisibilityOff()
        self._request_render()

    # -- projection ------------------------------------------------------------------------------------
    def set_parallel_view(self, enabled):
        """Switch between parallel and perspective projection at the same size."""
        self._stop_camera_animation()
        camera = self.renderer.GetActiveCamera()
        if bool(camera.GetParallelProjection()) == bool(enabled):
            return
        position, _focal, forward, _up = camera_look(camera)
        slope = self._view_slope()
        depth = max(float((self._scene_center() - position) @ forward), 1e-6 * self._model_size())
        focal = position + depth * forward
        if enabled:
            camera.SetParallelScale(depth * slope)
        else:
            camera.SetPosition(*(focal - forward * camera.GetParallelScale() / slope))
        camera.SetFocalPoint(*focal)
        camera.SetParallelProjection(bool(enabled))
        self._camera_moved()

    # -- drawing and animation -----------------------------------------------------------------------------
    def _camera_moved(self):
        self.renderer.ResetCameraClippingRange()
        self.renderer.UpdateLightsGeometryToFollowCamera()
        self._request_render()

    def _animate_camera(self, move):
        """Call *move* with a share that grows from 0 to 1."""
        if not self._animate_views:
            move(1.0)
            self._camera_moved()
            return
        self._camera_move = move
        move(0.0)
        self._on_interaction_start()
        self._camera_clock.start()
        self._camera_timer.start()

    def _step_camera_animation(self):
        share = min(1.0, self._camera_clock.elapsed() / _ANIMATION_MS)
        # Slow at the start and the end
        self._camera_move(0.5 - 0.5 * float(np.cos(np.pi * share)))
        self._camera_moved()
        if share >= 1.0:
            self._stop_camera_animation()

    def _finish_camera_animation(self):
        """Go to the end of a running animation at once."""
        if self._camera_move is not None:
            self._camera_move(1.0)
            self._stop_camera_animation()

    def _stop_camera_animation(self):
        """Leave the camera where it is; a drag takes over from a running animation."""
        if self._camera_move is not None:
            self._camera_timer.stop()
            self._camera_move = None
            self._on_interaction_end()
