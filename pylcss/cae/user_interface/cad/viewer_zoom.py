# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Zooming and panning in the 3D view.

Zooming in enlarges what lies under the pointer, as in Fusion and HyperMesh. Zooming out goes
straight back to the place where the model lay before, wherever the pointer is, so that the model
does not wander off while the user looks at one detail after the other. A view that is smaller than
that is zoomed about the center of the model.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore

from .camera_motion import camera_look, pan_camera, zoom_camera

__all__ = ["ZoomMixin"]

_ZOOM_SETTLE_MS = 160
# Nearest and farthest camera distance, in diagonals of the model.
_CLOSEST, _FARTHEST = 1e-4, 60.0
# Nearest place, in diagonals of the model, that a way back beside the model is measured from.
_BESIDE_MODEL = 0.01


class ZoomMixin:
    """Zooms at the pointer and back, and pans."""

    def _init_zoom(self):
        # Where the center of the model lies when it is not enlarged, as in _model_place.
        self._home_place = None
        self._zoom_anchor = None  # (pointer, point of the model under it)
        self._zoom_timer = QtCore.QTimer(self)
        self._zoom_timer.setInterval(_ZOOM_SETTLE_MS)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.timeout.connect(self._on_zoom_settled)

    # -- where the model lies ------------------------------------------------------------------
    def _view_slope(self):
        """Half the height of a perspective view for each length of its depth."""
        return np.tan(np.radians(0.5 * self.renderer.GetActiveCamera().GetViewAngle()))

    def _model_place(self):
        """How far the center of the model lies right of and above the view axis, and half the height
        of the view there."""
        camera = self.renderer.GetActiveCamera()
        position, _focal, forward, up = camera_look(camera)
        way = self._scene_center() - position
        half = (camera.GetParallelScale() if camera.GetParallelProjection()
                else float(way @ forward) * self._view_slope())
        return np.array([way @ np.cross(forward, up), way @ up, half])

    def _remember_model_place(self):
        """Zooming out leads back to where the model lies now."""
        self._home_place = self._model_place()

    def _enlargement(self):
        """How much larger the model is drawn than at the place that zooming out leads to."""
        half = self._model_place()[2]
        if self._home_place is None:
            return 1.0
        return self._home_place[2] / half if half > 0.0 else np.inf

    def _center_in_view(self):
        x, y = self._to_screen(self._scene_center())[0] / self.renderer.GetSize()
        return bool(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

    def _point_under(self, x, y):
        """The point of the model at a pixel, else the one at the depth of its center."""
        hit = self._surface_hit(x, y)
        if hit is not None:
            return hit[0]
        start, end = self._ray(x, y)
        _position, _focal, forward, _up = camera_look(self.renderer.GetActiveCamera())
        along = float((end - start) @ forward)
        share = float((self._scene_center() - start) @ forward) / along if along else 0.0
        return start + max(share, 0.0) * (end - start)

    # -- zoom ----------------------------------------------------------------------------------
    def zoom_at(self, factor, x, y):
        """Zoom in so that what lies under a pixel stays there, or back out."""
        self._stop_camera_animation()
        if self._home_place is None:
            self._remember_model_place()
        enlarged = self._enlargement()
        if factor < 1.0:
            if enlarged > 1.0 + 1e-6:
                factor = self._zoom_back(factor)
            self._zoom_about_center(factor)
        else:
            if enlarged < 1.0 - 1e-6 and self._center_in_view():
                first = min(factor, 1.0 / enlarged)
                self._zoom_about_center(first)
                factor /= first
            if factor > 1.0:
                self._zoom_about_pointer(factor, x, y)
        self._view_is_fitted = False
        self._on_interaction_start()
        self._zoom_timer.start()
        self._camera_moved()

    def _zoom_about(self, factor, anchor):
        size = self._model_size()
        zoom_camera(self.renderer.GetActiveCamera(), factor, anchor, _CLOSEST * size, _FARTHEST * size)

    def _zoom_about_pointer(self, factor, x, y):
        # One turn of the wheel keeps its anchor: a new one at each step would
        # jump when the pointer comes to lie on another face.
        if self._zoom_anchor is None or self._zoom_anchor[0] != (x, y):
            self._zoom_anchor = ((x, y), self._point_under(x, y))
        self._zoom_about(factor, self._zoom_anchor[1])

    def _zoom_about_center(self, factor):
        """Zoom about the center of the model, or of the view if that is not in it."""
        self._zoom_anchor = None
        if self._center_in_view():
            self._zoom_about(factor, self._scene_center())
        else:
            self._zoom_about(factor, self._point_under(*(0.5 * np.asarray(self.renderer.GetSize()))))

    def _zoom_back(self, factor):
        """Zoom out on the straight way to the remembered place; returns the rest of *factor* beyond it."""
        self._zoom_anchor = None
        camera = self.renderer.GetActiveCamera()
        position, _focal, forward, up = camera_look(camera)
        place = self._model_place()
        right_way, up_way, half_way = place - self._home_place
        way = right_way * np.cross(forward, up) + up_way * up
        if camera.GetParallelProjection():
            whole, ahead = -half_way, place[2]
        else:
            way += half_way / self._view_slope() * forward
            whole = float(np.linalg.norm(way))
            ahead = self._distance_ahead(position, -way / whole, forward)
        # Zooming in at the point ahead has led here from the remembered place, so zooming out
        # about it takes the same steps back.
        step = max(factor, ahead / (ahead + whole))
        self._zoom_about(step, position - ahead / whole * way)
        return factor / step

    def _distance_ahead(self, position, direction, forward):
        """How far the model is from *position* in a direction; beside it, the depth of its center."""
        size = self._model_size()
        probe = self._surface_probe(self._drawn_surface())
        hit = probe.first_hit(position, position + 2.0 * _FARTHEST * size * direction) if probe is not None else None
        if hit is not None:
            return max(float(np.linalg.norm(hit[0] - position)), _CLOSEST * size)
        depth = float((self._scene_center() - position) @ forward)
        return max(depth / float(direction @ forward), _BESIDE_MODEL * size)

    def _on_zoom_settled(self):
        self._zoom_anchor = None
        self._on_interaction_end()

    # -- pan -----------------------------------------------------------------------------------
    def pan_by(self, right, up, depth_of):
        """Move the picture by pixels, exactly at the depth of a point of the model."""
        camera = self.renderer.GetActiveCamera()
        position, _focal, forward, _up = camera_look(camera)
        half = camera.GetParallelScale()
        if not camera.GetParallelProjection():
            half = max(float((depth_of - position) @ forward), 0.0) * self._view_slope()
        pixel = 2.0 * half / max(self.renderer.GetSize()[1], 1)
        pan_camera(camera, right * pixel, up * pixel)
        if self._enlargement() < 1.0 + 1e-6 and self._center_in_view():
            self._remember_model_place()
        self._view_is_fitted = False
        self._camera_moved()
