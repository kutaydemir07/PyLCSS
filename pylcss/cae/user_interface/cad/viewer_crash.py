# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Playback of a crash animation in the viewer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PySide6 import QtCore, QtWidgets

from .boundary_visuals import BC_PALETTE
from .crash_scene import CrashScene
from .result_fields import CRASH_FIELDS, available_result_fields

__all__ = ["CrashPlaybackMixin"]

# A few badly distorted elements reach many times the strain of the folds around them. The colors end
# at this percentile of the nodes if the maximum lies far above it; the legend names what is higher.
_TOP_PERCENTILE = 99.0
_FAR_ABOVE = 1.3


def _drawn_shift(frame: dict, scale: float) -> np.ndarray:
    """Displacement (nodes, 3) as it is drawn."""
    return scale * np.asarray(frame["displacement"], dtype=float).reshape(-1, 3)


class CrashPlaybackMixin:
    """Steps through the frames of a crash result. ``_crash_frames`` is empty while none is shown."""

    def _init_crash_playback(self) -> None:
        self._crash_frames: list[dict] = []
        self._crash_base_data: dict | None = None  # the result they belong to
        self._crash_scalar_range = (0.0, 1.0)
        self._crash_goes_above = False
        self._crash_scene: CrashScene | None = None  # its rigid wall and spot welds
        self._motion_bounds: np.ndarray | None = None  # extent of all frames

    # -- one result ----------------------------------------------------------------
    def start_crash_playback(self, crash_data: dict) -> None:
        """Show the final state of a crash result; the player animates it."""
        self._clear_crash_scene()
        self._crash_frames = crash_data["frames"]
        self._crash_base_data = crash_data
        # The symbols of the setup would stay where the part was before it moved,
        # with a second wall beside the one that the result moves.
        self.set_bc_overlay_data()
        self._clear_bc_overlays()
        self._add_crash_scene(crash_data)

        if crash_data.get("visualization_mode") not in available_result_fields(crash_data):
            crash_data["visualization_mode"] = "Von Mises Stress"
        self._set_crash_colors(crash_data["visualization_mode"])
        self.player.set_times([float(frame["time"]) for frame in self._crash_frames])
        self._motion_bounds = self._bounds_of_motion()
        self.player.show()
        self.player.show_frame(len(self._crash_frames) - 1)
        self._show_drawn_model()
        # A project that is being opened shows its page after this.
        QtCore.QTimer.singleShot(0, self, self._take_keys)

    def _take_keys(self) -> None:
        """Space and the arrow keys belong to the player now, unless the user is typing."""
        if not isinstance(QtWidgets.QApplication.focusWidget(), (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
            self.vtkWidget.setFocus()

    def stop_crash_playback(self) -> None:
        """Stop playing and put the player away."""
        self.player.pause()
        self.player.hide()
        self._crash_frames = []
        self._crash_base_data = None
        self._clear_crash_scene()
        self._motion_bounds = None

    def _bounds_of_motion(self) -> np.ndarray:
        """The extent of the part before the crash and in all frames, as it is drawn."""
        points = np.asarray(self._crash_base_data["mesh"].p, dtype=float).T
        scale = float(self._crash_base_data.get("disp_scale", 1.0))
        low, high = points.min(axis=0), points.max(axis=0)
        for frame in self._crash_frames:
            moved = points + _drawn_shift(frame, scale)
            low, high = np.minimum(low, moved.min(axis=0)), np.maximum(high, moved.max(axis=0))
        return np.column_stack([low, high]).ravel()

    # -- wall and spot welds -----------------------------------------------------------
    def show_spot_welds(self, places: np.ndarray) -> None:
        """Mark the spot welds of the setup at *places* (N, 3) on the shown mesh."""
        self._clear_crash_scene()
        self._add_crash_scene({"mesh": SimpleNamespace(p=places.T),
                               "spot_welds": [{"node": index} for index in range(len(places))]})
        self._crash_scene.show(0.0, np.zeros_like(places), 1.0)
        self._request_render()

    def clear_spot_welds(self) -> bool:
        """Take the marks of :meth:`show_spot_welds` away; whether there were any."""
        if self._crash_scene is None or self._crash_frames:
            return False
        self._clear_crash_scene()
        self._request_render()
        return True

    def _add_crash_scene(self, crash_data: dict) -> None:
        self._crash_scene = CrashScene(crash_data)
        for actor in self._crash_scene.actors:
            # The surface of the wall lies in the scene, its outline, name and the welds in front.
            surface = self._crash_scene.wall_actors[:1]
            (self.renderer if actor in surface else self.bc_renderer).AddActor(actor)
        self._style_crash_scene()
        self._apply_bc_visibility(render=False)

    def _style_crash_scene(self) -> None:
        """Colors of the name of the wall for a light or a dark view."""
        if self._crash_scene is not None:
            self._crash_scene.set_text_colors(
                self._annotation_color(BC_PALETTE["impact"]),
                (0.95, 0.97, 0.99) if self._light_mode else (0.04, 0.05, 0.07))

    def _clear_crash_scene(self) -> None:
        if self._crash_scene is not None:
            for actor in self._crash_scene.actors:
                self.renderer.RemoveActor(actor)
                self.bc_renderer.RemoveActor(actor)
            self._crash_scene = None

    # -- frames ----------------------------------------------------------------------
    @staticmethod
    def _crash_field_for_frame(frame: dict, field: str) -> np.ndarray | None:
        """Values of a field at the nodes; None for the shape alone."""
        if field == "Deformed Shape":
            return None
        values = frame.get(CRASH_FIELDS[field][0])
        return np.linalg.norm(np.reshape(values, (-1, 3)), axis=1) if field == "Displacement" else values

    def _set_crash_colors(self, field: str) -> None:
        """One range of colors for all frames, so that a color means the same at every time."""
        self._crash_goes_above = False
        values = [self._crash_field_for_frame(frame, field) for frame in self._crash_frames]
        values = [array for array in values if array is not None and np.size(array)]
        if not values:
            self._crash_scalar_range = (0.0, 1.0)
            return
        low, high = min(float(np.min(array)) for array in values), max(float(np.max(array)) for array in values)
        if field not in ("Displacement", "Failed Elements"):
            most = max(float(np.percentile(array, _TOP_PERCENTILE)) for array in values)
            if high - low > _FAR_ABOVE * (most - low) > 0.0:
                high, self._crash_goes_above = most, True
        self._crash_scalar_range = (low, high if high - low > 1e-10 else low + 1.0)

    def _render_crash_frame(self, index: int) -> None:
        if not self._crash_frames:
            return
        frame, result = self._crash_frames[index], self._crash_base_data
        field, scale = result["visualization_mode"], float(result.get("disp_scale", 1.0))
        time_ms = float(frame["time"])
        self._crash_scene.show(time_ms, _drawn_shift(frame, scale), scale)
        self.render_simulation({
            "type": "crash_frame",
            "mesh": result["mesh"],
            # The scale applies to the shape only, so the legend keeps the true displacement.
            "displacement": frame["displacement"],
            "deformation_scale": scale,
            "stress": self._crash_field_for_frame(frame, field),
            "failed_cell": frame.get("failed_cell"),
            "visualization_mode": field,
            "_scalar_range": self._crash_scalar_range,
            "_goes_above_range": self._crash_goes_above,  # in some frame, so the legend stays the same
            # The view was fitted to the whole motion and stays during the animation.
            "_reset_camera": False,
        })
        self.crash_time_changed.emit(time_ms)

    def _set_crash_scale(self, factor: float) -> None:
        self._crash_base_data["disp_scale"] = factor
        self._motion_bounds = self._bounds_of_motion()
        self._render_crash_frame(self.player.index())

    def crash_playback_time(self) -> float | None:
        return float(self._crash_frames[self.player.index()]["time"]) if self._crash_frames else None

    def has_crash_playback(self, payload: dict) -> bool:
        return bool(self._crash_frames) and self._crash_base_data is payload

    def seek_crash_time(self, time_ms: float) -> None:
        self.player.show_time(time_ms)
