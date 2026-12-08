# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""CrashPlaybackMixin implementation for the CAD viewer."""

from __future__ import annotations

import logging

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets

from .boundary_visuals import (
    BC_PALETTE,
    pole_surface,
)

__all__ = ["CrashPlaybackMixin"]


# The deck writers tag the wall they emitted as "stationary" (moving body into
# a fixed barrier), "moving" (rigid impactor driven into a fixed specimen) or
# "prescribed" (massless platen on a prescribed path). These have to match the
# wording the setup overlay uses before the run, so the label does not change
# meaning once results arrive.
_WALL_LABELS = {
    "stationary": "FIXED WALL",
    "moving": "IMPACTOR",
    "prescribed": "MOVING WALL",
}


def _wall_label(info: dict) -> str:
    """Return the viewer caption for the rigid wall described by *info*."""
    wall_type = str(info.get("type") or "").strip().lower()
    if str(info.get("shape") or "") == "pole":
        return "FIXED POLE" if wall_type == "stationary" else "MOVING POLE"
    label = _WALL_LABELS.get(wall_type)
    if label is not None:
        return label
    # Older results and user-supplied decks may omit the tag; a wall with no
    # velocity of its own is a fixed barrier.
    try:
        wall_speed = float(info.get("v0_mm_per_ms", 0.0) or 0.0)
    except (TypeError, ValueError):
        wall_speed = 0.0
    return "FIXED WALL" if wall_speed <= 0.0 else "MOVING WALL"


class CrashPlaybackMixin:
    def _apply_crash_panel_theme(self, panel=None) -> None:
        target = panel if panel is not None else getattr(self, "_crash_panel", None)
        if target is None:
            return
        light = bool(getattr(self, "_light_mode", False))
        if light:
            target.setStyleSheet(
                "#crash_panel {"
                "  background: rgba(244, 246, 250, 242);"
                "  border-top: 2px solid #c0392b;"
                "}"
                "QLabel { color: #1e293b; font-size: 11px; }"
                "QPushButton {"
                "  background: #e2e8f0; color: #0f172a; border: 1px solid #cbd5e1;"
                "  border-radius: 4px; padding: 3px 8px; font-size: 12px;"
                "}"
                "QPushButton:hover { background: #dc2626; color: white; }"
                "QPushButton:checked { background: #dc2626; color: white; border-color: #b91c1c; }"
                "QSlider::groove:horizontal { height: 4px; background: #cbd5e1; border-radius: 2px; }"
                "QSlider::handle:horizontal {"
                "  background: #dc2626; width: 14px; height: 14px;"
                "  border-radius: 7px; margin: -5px 0;"
                "}"
                "QSlider::sub-page:horizontal { background: #dc2626; border-radius: 2px; }"
                "QComboBox {"
                "  background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;"
                "  border-radius: 3px; padding: 2px 6px; font-size: 11px;"
                "}"
            )
        else:
            target.setStyleSheet(
                "#crash_panel {"
                "  background: rgba(15, 20, 35, 230);"
                "  border-top: 2px solid #e74c3c;"
                "}"
                "QLabel { color: #ecf0f1; font-size: 11px; }"
                "QPushButton {"
                "  background: #2c3e50; color: white; border: 1px solid #4a4a6a;"
                "  border-radius: 4px; padding: 3px 8px; font-size: 12px;"
                "}"
                "QPushButton:hover { background: #e74c3c; }"
                "QPushButton:checked { background: #c0392b; border-color: #e74c3c; }"
                "QSlider::groove:horizontal { height: 4px; background: #4a4a6a; border-radius: 2px; }"
                "QSlider::handle:horizontal {"
                "  background: #e74c3c; width: 14px; height: 14px;"
                "  border-radius: 7px; margin: -5px 0;"
                "}"
                "QSlider::sub-page:horizontal { background: #e74c3c; border-radius: 2px; }"
                "QComboBox {"
                "  background: #2c3e50; color: white; border: 1px solid #4a4a6a;"
                "  border-radius: 3px; padding: 2px 6px; font-size: 11px;"
                "}"
            )

    def _build_crash_panel(self):
        """Construct the crash animation playback toolbar (initially hidden)."""
        panel = QtWidgets.QWidget(self)
        panel.setObjectName("crash_panel")
        panel.setFixedHeight(52)
        self._apply_crash_panel_theme(panel)

        lay = QtWidgets.QHBoxLayout(panel)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(6)

        # Crash icon label
        icon_lbl = QtWidgets.QLabel("Impact playback")
        icon_lbl.setStyleSheet("font-weight: bold; font-size: 12px;")
        # A fixed width keeps the toolbar from squeezing the title.
        icon_lbl.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed,
                               QtWidgets.QSizePolicy.Policy.Preferred)
        icon_lbl.setMinimumWidth(icon_lbl.sizeHint().width())
        lay.addWidget(icon_lbl)

        # Rewind button
        btn_rew = QtWidgets.QPushButton("\u23ee")  # ⏮
        btn_rew.setFixedWidth(30)
        btn_rew.setToolTip("Rewind to start")
        btn_rew.clicked.connect(self._crash_rewind)
        lay.addWidget(btn_rew)

        # Step back button
        btn_prev = QtWidgets.QPushButton("\u25c0")  # ◀
        btn_prev.setFixedWidth(28)
        btn_prev.setToolTip("Previous frame")
        btn_prev.clicked.connect(lambda: self._crash_step(-1))
        lay.addWidget(btn_prev)

        # Play/Pause button
        self._play_btn = QtWidgets.QPushButton("\u25b6")  # ▶
        self._play_btn.setFixedWidth(32)
        self._play_btn.setToolTip("Play / Pause (Space)")
        self._play_btn.clicked.connect(self._toggle_crash_play)
        lay.addWidget(self._play_btn)

        # Step forward button
        btn_next = QtWidgets.QPushButton("\u23ed")  # ⏭
        btn_next.setFixedWidth(28)
        btn_next.setToolTip("Next frame")
        btn_next.clicked.connect(lambda: self._crash_step(+1))
        lay.addWidget(btn_next)

        # Loop toggle button
        self._loop_btn = QtWidgets.QPushButton("\u21bb")  # ↻
        self._loop_btn.setCheckable(True)
        self._loop_btn.setChecked(True)
        self._loop_btn.setFixedWidth(28)
        self._loop_btn.setToolTip("Toggle continuous loop playback")
        lay.addWidget(self._loop_btn)

        # Slider (throttled while dragging so heavy meshes remain interactive)
        self._crash_scrub_timer = QtCore.QTimer(self)
        self._crash_scrub_timer.setSingleShot(True)
        self._crash_scrub_timer.setInterval(16)
        self._crash_scrub_timer.timeout.connect(self._flush_crash_scrub)
        self._crash_scrub_pending = None

        self._crash_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._crash_slider.setMinimum(0)
        self._crash_slider.setMaximum(0)
        self._crash_slider.setValue(0)
        self._crash_slider.setToolTip("Drag to scrub through time")
        self._crash_slider.sliderReleased.connect(self._flush_crash_scrub)
        self._crash_slider.valueChanged.connect(self._on_crash_slider_changed)
        lay.addWidget(self._crash_slider, stretch=1)

        # Time label
        self._crash_time_lbl = QtWidgets.QLabel("t = 0.000 ms")
        self._crash_time_lbl.setFixedWidth(95)
        lay.addWidget(self._crash_time_lbl)

        # Speed combo
        lay.addWidget(QtWidgets.QLabel("Speed:"))
        self._speed_combo = QtWidgets.QComboBox()
        for label in [
            "0.25\u00d7",
            "0.5\u00d7",
            "1\u00d7",
            "2\u00d7",
            "4\u00d7",
            "8\u00d7",
        ]:
            self._speed_combo.addItem(label)
        self._speed_combo.setCurrentIndex(2)  # 1×
        self._speed_combo.setFixedWidth(62)
        self._speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        lay.addWidget(self._speed_combo)

        self._crash_scale = QtWidgets.QDoubleSpinBox()
        self._crash_scale.setRange(0.01, 1000.0)
        self._crash_scale.setValue(1.0)
        self._crash_scale.setPrefix("Scale ")
        self._crash_scale.setSuffix("×")
        self._crash_scale.setKeyboardTracking(False)
        self._crash_scale.setAccessibleName("Deformation scale")
        self._crash_scale.setToolTip("Deformation scale for the displayed mesh")
        self._crash_scale.valueChanged.connect(self._set_crash_scale)
        lay.addWidget(self._crash_scale)

        # Frame counter
        self._crash_frame_lbl = QtWidgets.QLabel("0 / 0")
        self._crash_frame_lbl.setFixedWidth(55)
        lay.addWidget(self._crash_frame_lbl)

        # Close button
        btn_close = QtWidgets.QPushButton("\u2715")  # ✕
        btn_close.setFixedWidth(28)
        btn_close.setToolTip("Hide playback panel (reopen via Show Playback on Results)")
        btn_close.clicked.connect(self.stop_crash_playback)
        lay.addWidget(btn_close)

        # Bind Space shortcut while playback panel is visible inside the viewer.
        self._crash_space_shortcut = QtGui.QShortcut(
            QtGui.QKeySequence(QtCore.Qt.Key_Space),
            self,
        )
        self._crash_space_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._crash_space_shortcut.activated.connect(self._on_crash_space_shortcut)

        return panel

    def _on_crash_space_shortcut(self) -> None:
        if getattr(self, "_crash_frames", None) and self._crash_panel.isVisible():
            self._toggle_crash_play()

    def _crash_step(self, delta: int) -> None:
        """Pause playback and advance/rewind by one frame."""
        if not getattr(self, "_crash_frames", None):
            return
        self._crash_timer.stop()
        self._crash_playing = False
        self._play_btn.setText("\u25b6")
        n = len(self._crash_frames)
        if self._loop_btn.isChecked():
            target = (self._crash_frame_idx + delta) % n
        else:
            target = max(0, min(self._crash_frame_idx + delta, n - 1))
        self._crash_frame_idx = target
        self._render_crash_frame(target)

    def start_crash_playback(self, crash_data):
        """
        Load crash result data into the playback panel and begin animating.
        Call this instead of render_simulation() when crash results arrive.
        """
        frames = crash_data.get("frames", [])
        if not frames:
            # No frames recorded — fall back to static render
            self.render_simulation(crash_data)
            return

        self._crash_frames = frames
        self._crash_base_data = crash_data
        self._crash_frame_idx = 0
        self._crash_playing = False
        blocker = QtCore.QSignalBlocker(self._crash_scale)
        self._crash_scale.setValue(float(crash_data.get("disp_scale", 1.0)))
        del blocker
        # Rigid impact wall geometry (None for user-supplied decks).
        self._clear_crash_wall_visuals()
        self._crash_wall_info = (
            crash_data.get("wall") if isinstance(crash_data, dict) else None
        )
        # Preserve cached setup overlays during animation. They are shown as
        # reference-configuration conditions in the foreground layer.

        # Compute global scalar range for stable colourmap across all frames
        viz_mode = crash_data.get("visualization_mode", "Von Mises Stress")
        all_vals = []
        for fr in frames:
            field = self._crash_field_for_frame(fr, viz_mode)
            if field is not None and len(field) > 0:
                # Visual deformation exaggeration must never alter the
                # physical values shown by the colour legend.
                all_vals.append(float(np.min(field)))
                all_vals.append(float(np.max(field)))
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            if hi - lo < 1e-10:
                hi = lo + 1.0
            self._crash_scalar_range = (lo, hi)
        else:
            self._crash_scalar_range = (0.0, 1.0)

        # Configure slider
        self._crash_slider.blockSignals(True)
        self._crash_slider.setMaximum(len(frames) - 1)
        self._crash_slider.setValue(0)
        self._crash_slider.blockSignals(False)

        # ── Set camera to encompass the full animation motion envelope ──────
        mesh = crash_data.get("mesh")
        disp_scale = float(crash_data.get("disp_scale", 1.0))
        if mesh is not None and frames:
            self._set_camera_for_crash(mesh, frames, disp_scale)

        # Refresh theme & show panel
        self._apply_crash_panel_theme()
        self._crash_panel.show()
        self._position_nav_cube()

        # Render first frame (camera is already positioned — never reset it again)
        self._render_crash_frame(0)
        self._toggle_crash_play()  # start playing

    def stop_crash_playback(self):
        """Stop playback and hide the crash panel."""
        self._crash_timer.stop()
        self._crash_playing = False
        self._play_btn.setText("\u25b6")
        self._crash_panel.hide()
        self._position_nav_cube()
        self._crash_frames = []
        self._crash_base_data = None
        self._clear_crash_wall_visuals()
        self._crash_wall_info = None

    def _set_camera_for_crash(self, mesh, displacements_or_frames, disp_scale=1.0):
        """
        Position the camera so that the undeformed mesh AND every deformed
        frame (including mid-run peak crush before rebound) fit in view.
        """
        p0 = mesh.p  # (3, N) original coords
        n = p0.shape[1]

        x0_min, x0_max = float(p0[0].min()), float(p0[0].max())
        y0_min, y0_max = float(p0[1].min()), float(p0[1].max())
        z0_min, z0_max = float(p0[2].min()), float(p0[2].max())

        candidates = (
            [fr.get("displacement") for fr in displacements_or_frames if isinstance(fr, dict)]
            if isinstance(displacements_or_frames, list)
            else [displacements_or_frames]
        )
        for disp in candidates:
            if disp is not None and len(disp) == 3 * n:
                d3 = np.asarray(disp, dtype=float).reshape((3, n), order="F") * disp_scale
                pf = p0 + d3
                x0_min = min(x0_min, float(pf[0].min()))
                x0_max = max(x0_max, float(pf[0].max()))
                y0_min = min(y0_min, float(pf[1].min()))
                y0_max = max(y0_max, float(pf[1].max()))
                z0_min = min(z0_min, float(pf[2].min()))
                z0_max = max(z0_max, float(pf[2].max()))

        # Add 10 % margin on every side
        mx = (x0_max - x0_min) * 0.10
        my = (y0_max - y0_min) * 0.10
        mz = (z0_max - z0_min) * 0.10
        bounds = [
            x0_min - mx,
            x0_max + mx,
            y0_min - my,
            y0_max + my,
            z0_min - mz,
            z0_max + mz,
        ]
        self.renderer.ResetCamera(bounds)

    @staticmethod
    def _crash_field_for_frame(frame, viz_mode):
        """Return the correct scalar field from a frame dict for a given viz mode."""
        if viz_mode == "Von Mises Stress":
            return frame.get("stress_vm")
        elif viz_mode == "Displacement":
            u = frame.get("displacement")
            if u is not None:
                n = len(u) // 3
                return np.linalg.norm(u.reshape(n, 3), axis=1)
            return None
        elif viz_mode == "Plastic Strain":
            return frame.get("eps_p")
        elif viz_mode == "Shell Thickness":
            return frame.get("shell_thickness")
        elif viz_mode == "Shell Thinning":
            return frame.get("thinning")
        elif viz_mode == "Failed Elements":
            return frame.get("failed")
        elif viz_mode in ("Deformed Shape", "Deformed Animation"):
            return None
        return frame.get("stress_vm")

    def _compute_crash_field_range(self, mode):
        values = []
        for frame in self._crash_frames:
            field = self._crash_field_for_frame(frame, mode)
            if field is not None and np.asarray(field).size:
                values.extend([float(np.min(field)), float(np.max(field))])
        if not values:
            return (0.0, 1.0)
        lo, hi = min(values), max(values)
        return lo, hi if hi - lo > 1e-10 else lo + 1.0

    def _render_crash_frame(self, idx):
        """Render a single crash animation frame at the given index."""
        if not self._crash_frames or not self._crash_base_data:
            return
        idx = max(0, min(idx, len(self._crash_frames) - 1))
        frame = self._crash_frames[idx]

        # Build a view-data dict that re-uses the cached mesh
        viz_mode = self._crash_base_data.get("visualization_mode", "Von Mises Stress")
        disp_scale = float(self._crash_base_data.get("disp_scale", 1.0))
        field = self._crash_field_for_frame(frame, viz_mode)

        # Keep the physical displacement field unchanged.  The common
        # simulation renderer applies ``deformation_scale`` to coordinates
        # only, so the legend retains engineering units.
        raw_disp = frame["displacement"]
        vis_disp = raw_disp * disp_scale if disp_scale != 1.0 else raw_disp

        view_data = {
            "type": "crash_frame",  # avoids re-triggering start_crash_playback
            "mesh": self._crash_base_data["mesh"],
            "displacement": raw_disp,
            "deformation_scale": disp_scale,
            "stress": field,
            "failed_cell": frame.get("failed_cell"),
            "visualization_mode": viz_mode,
            "_scalar_range": self._crash_scalar_range,  # pass locked range
            # Camera is set once in start_crash_playback based on the fully-
            # deformed bounding box — never reset it again during playback so
            # the viewer provides a stable, fixed-viewpoint reference throughout
            # the animation (including subsequent loops).
            "_reset_camera": False,
        }
        self.render_simulation(view_data)

        # Update UI labels & rigid wall using physical frame time when available.
        t_ms = float(frame.get("time", 0.0))
        time_norm = bool(frame.get("time_is_normalized", False))
        self._update_crash_wall(
            vis_disp,
            frame_time_ms=None if time_norm else t_ms,
            disp_scale=disp_scale,
        )
        self._update_crash_welds(vis_disp, None if time_norm else t_ms)
        if time_norm:
            self._crash_time_lbl.setText(f"t = {t_ms:.3f} norm")
        else:
            self._crash_time_lbl.setText(f"t = {t_ms:.3f} ms")
            self.crash_time_changed.emit(t_ms)
        self._crash_frame_lbl.setText(f"{idx + 1} / {len(self._crash_frames)}")

        # Keep slider in sync without triggering valueChanged recursion
        self._crash_slider.blockSignals(True)
        self._crash_slider.setValue(idx)
        self._crash_slider.blockSignals(False)

    def _set_crash_scale(self, factor: float) -> None:
        if self._crash_base_data is not None:
            self._crash_base_data["disp_scale"] = factor
            self._render_crash_frame(self._crash_frame_idx)

    def crash_playback_time(self) -> float | None:
        frames = getattr(self, "_crash_frames", ())
        if not frames:
            return None
        frame = frames[self._crash_frame_idx]
        return None if frame.get("time_is_normalized") else float(frame.get("time", 0.0))

    def has_crash_playback(self, payload: dict) -> bool:
        return bool(self._crash_frames) and self._crash_base_data is payload

    def seek_crash_time(self, time_ms: float) -> None:
        frames = getattr(self, "_crash_frames", ())
        candidates = [i for i, frame in enumerate(frames) if not frame.get("time_is_normalized")]
        if candidates:
            index = min(candidates, key=lambda i: abs(float(frames[i]["time"]) - time_ms))
            self._on_crash_slider_changed(index)

    def _update_crash_welds(self, vis_disp, frame_time_ms: float | None) -> None:
        """Draw the spot welds on the deformed sheets: intact, or broken by this frame."""
        base = self._crash_base_data if isinstance(self._crash_base_data, dict) else {}
        welds = [weld for weld in base.get("spot_welds") or []
                 if isinstance(weld, dict) and weld.get("node") is not None]
        mesh = base.get("mesh")
        if not welds or mesh is None or not hasattr(mesh, "p"):
            return
        coordinates = np.asarray(mesh.p, dtype=float).T
        nodes = np.asarray([int(weld["node"]) for weld in welds], dtype=int)
        if nodes.max() >= len(coordinates):
            return
        positions = coordinates[nodes]
        shift = np.asarray(vis_disp, dtype=float).reshape(-1, 3)
        if shift.shape[0] == len(coordinates):
            positions = positions + shift[nodes]
        points = vtk.vtkPoints()
        colors = vtk.vtkUnsignedCharArray()
        colors.SetNumberOfComponents(3)
        colors.SetName("weld_state")
        vertices = vtk.vtkCellArray()
        intact = (60, 200, 120)
        broken = (230, 60, 50)
        for index, (weld, position) in enumerate(zip(welds, positions)):
            points.InsertNextPoint(*position)
            failure = weld.get("failure_time_ms")
            gone = bool(weld.get("failed")) and (
                frame_time_ms is None or failure is None or float(failure) <= frame_time_ms)
            colors.InsertNextTuple3(*(broken if gone else intact))
            vertices.InsertNextCell(1)
            vertices.InsertCellPoint(index)
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetVerts(vertices)
        polydata.GetPointData().SetScalars(colors)
        if self._crash_weld_actor is None:
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetColorModeToDirectScalars()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetPointSize(9)
            actor.GetProperty().SetRenderPointsAsSpheres(True)
            actor.SetPickable(0)
            self.bc_renderer.AddActor(actor)
            self._crash_weld_actor = actor
        self._crash_weld_actor.GetMapper().SetInputData(polydata)
        self._crash_weld_actor.GetMapper().Modified()

    def _clear_crash_wall_visuals(self) -> None:
        if getattr(self, "_crash_weld_actor", None) is not None:
            self.bc_renderer.RemoveActor(self._crash_weld_actor)
            self._crash_weld_actor = None
        if self._crash_wall_actor is not None:
            self.renderer.RemoveActor(self._crash_wall_actor)
            self._crash_wall_actor = None
        if self._crash_wall_outline_actor is not None:
            self.bc_renderer.RemoveActor(self._crash_wall_outline_actor)
            self._crash_wall_outline_actor = None
        if self._crash_wall_label_actor is not None:
            self.bc_renderer.RemoveActor(self._crash_wall_label_actor)
            self._crash_wall_label_actor = None

    def _wall_travel_from_history(self, frame_time_ms: float | None, info: dict) -> float | None:
        """Interpolate physical moving-wall travel (mm) along velocity_dir at frame_time_ms."""
        if frame_time_ms is None or not np.isfinite(frame_time_ms):
            return None
        base_data = self._crash_base_data
        if isinstance(base_data, dict):
            raw = (base_data.get("histories") or {}).get("raw") or {}
            t_vals = raw.get("time_ms")
            w_vals = raw.get("rigid_wall_displacement_mm")
            if t_vals is not None and w_vals is not None:
                t_arr = np.asarray(t_vals, dtype=float).reshape(-1)
                w_arr = np.asarray(w_vals, dtype=float).reshape(-1)
                cnt = min(t_arr.size, w_arr.size)
                if cnt >= 2 and np.all(np.isfinite(t_arr[:cnt])) and np.all(np.isfinite(w_arr[:cnt])):
                    return float(np.interp(frame_time_ms, t_arr[:cnt], w_arr[:cnt]))
        if str(info.get("type") or "").strip().lower() == "prescribed":
            try:
                v0 = float(info.get("v0_mm_per_ms", 0.0) or 0.0)
                if np.isfinite(v0) and v0 > 0.0:
                    return float(v0 * max(frame_time_ms, 0.0))
            except (TypeError, ValueError):
                pass
        return None

    def _update_crash_wall(
        self,
        vis_disp,
        *,
        frame_time_ms: float | None = None,
        disp_scale: float = 1.0,
    ) -> None:
        """Draw / refresh the rigid impact wall (barrier) for the current frame.

        When the solver time history contains the rigid-wall main-node
        trajectory (``rigid_wall_displacement_mm``) or the wall is a prescribed
        constant-speed platen, place the wall at its true physical position
        (preserving pre-contact gap and post-impact rebound separation).  For
        legacy cached results without trajectory data, fall back to snapping
        the wall just outside the leading deformed node.
        """
        info = self._crash_wall_info
        if not isinstance(info, dict):
            self._clear_crash_wall_visuals()
            return
        try:
            pt = np.asarray(info.get("pt", [0.0, 0.0, 0.0]), dtype=float)[:3]
            normal = np.asarray(info.get("normal", [0.0, 0.0, 1.0]), dtype=float)[:3]
            half = float(info.get("half_extent", 0.0) or 0.0)
            v0 = float(info.get("v0_mm_per_ms", 0.0) or 0.0)
        except Exception:
            return
        if half <= 0.0:
            return

        n = np.asarray(normal, dtype=float)
        nn = float(np.linalg.norm(n))
        n = n / nn if nn > 1e-9 else np.array([0.0, 0.0, 1.0])

        center = None
        mesh = (
            self._crash_base_data.get("mesh")
            if isinstance(self._crash_base_data, dict)
            else None
        )
        wall_half_extents = (half, half)
        if mesh is not None and hasattr(mesh, "p"):
            wall_half_extents = self._wall_half_extents_for_mesh(
                mesh,
                n,
                fallback=half,
            )
        if v0 > 0.0:
            travel_mm = self._wall_travel_from_history(frame_time_ms, info)
            if travel_mm is not None:
                vdir_raw = info.get("velocity_dir")
                vdir = np.asarray(vdir_raw if vdir_raw is not None else n, dtype=float)[:3]
                vnorm = float(np.linalg.norm(vdir))
                vdir = vdir / vnorm if vnorm > 1e-9 else n
                # At true scale (1x) use exact initial gap + physical travel;
                # when deformation is exaggerated, scale travel consistently so
                # the wall tracks the displayed crush.
                center = pt + vdir * (travel_mm * float(disp_scale))
            elif mesh is not None and hasattr(mesh, "p"):
                # Legacy fallback: snap to the leading face of the deformed mesh.
                try:
                    base = np.asarray(mesh.p, dtype=float)
                    base = base.T if base.shape[0] in (2, 3) else base
                    base = base[:, :3]
                    d = np.asarray(vis_disp, dtype=float).reshape(-1, 3)
                    pts = base + d if d.shape[0] == base.shape[0] else base
                    proj = pts @ n
                    span = float(proj.max() - proj.min())
                    gap = max(span * 0.01, 1e-6)
                    wall_proj = float(proj.min()) - gap
                    centroid = pts.mean(axis=0)
                    center = centroid + n * (wall_proj - float(centroid @ n))
                except Exception:
                    center = None
        if center is None:
            center = pt  # fixed barrier (or fallback): keep original placement

        if str(info.get("shape") or "") == "pole":
            pd = self._make_pole_polydata(center, info)
            label_position = self._pole_label_position(center, info)
        else:
            pd = self._make_wall_polydata(center, n, wall_half_extents)
            label_position = self._wall_annotation_position(center, n, wall_half_extents)
        if pd is None:
            return
        if self._crash_wall_actor is None:
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(pd)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(0.85, 0.55, 0.20)  # amber barrier
            prop.SetOpacity(0.14)
            prop.SetEdgeVisibility(1)
            prop.SetEdgeColor(0.95, 0.70, 0.30)
            prop.SetLineWidth(1.5)
            try:
                prop.LightingOff()
            except Exception:
                logging.getLogger(__name__).debug(
                    "Optional UI operation failed.", exc_info=True
                )
            actor.SetPickable(0)
            self.renderer.AddActor(actor)
            self._crash_wall_actor = actor

            edges = vtk.vtkFeatureEdges()
            edges.SetInputData(pd)
            edges.BoundaryEdgesOn()
            edges.FeatureEdgesOff()
            edges.ManifoldEdgesOff()
            edges.NonManifoldEdgesOff()
            outline_mapper = vtk.vtkPolyDataMapper()
            outline_mapper.SetInputConnection(edges.GetOutputPort())
            outline_actor = vtk.vtkActor()
            outline_actor.SetMapper(outline_mapper)
            outline_actor.GetProperty().SetColor(*BC_PALETTE["impact"])
            outline_actor.GetProperty().SetLineWidth(2.5)
            outline_actor.GetProperty().LightingOff()
            outline_actor.SetPickable(0)
            self.bc_renderer.AddActor(outline_actor)
            self._crash_wall_outline_actor = outline_actor

            label_actor = vtk.vtkBillboardTextActor3D()
            label_actor.SetInput(_wall_label(info))
            label_actor.SetPosition(*label_position)
            label_actor.SetPickable(0)
            label_actor._bc_text_label = True
            label_actor.SetVisibility(1 if self._bc_text_visible() else 0)
            label_property = label_actor.GetTextProperty()
            label_property.SetFontSize(14)
            label_property.BoldOn()
            wall_text_color = np.asarray(BC_PALETTE["impact"], dtype=float)
            if self._light_mode:
                wall_text_color *= 0.56
            label_property.SetColor(*wall_text_color)
            label_property.SetBackgroundColor(
                *(0.95, 0.97, 0.99) if self._light_mode else (0.04, 0.05, 0.07)
            )
            label_property.SetBackgroundOpacity(0.88)
            self.bc_renderer.AddActor(label_actor)
            self._crash_wall_label_actor = label_actor
            self._apply_bc_visibility(render=False)
        else:
            self._crash_wall_actor.GetMapper().SetInputData(pd)
            self._crash_wall_actor.GetMapper().Modified()
            if self._crash_wall_outline_actor is not None:
                edge_source = (
                    self._crash_wall_outline_actor.GetMapper().GetInputConnection(0, 0)
                )
                producer = (
                    edge_source.GetProducer() if edge_source is not None else None
                )
                if producer is not None and hasattr(producer, "SetInputData"):
                    producer.SetInputData(pd)
                    producer.Modified()
            if self._crash_wall_label_actor is not None:
                self._crash_wall_label_actor.SetPosition(*label_position)

    @staticmethod
    def _wall_axes(normal):
        """Return stable in-plane axes for a wall normal."""
        n = np.asarray(normal, dtype=float)
        norm = float(np.linalg.norm(n))
        n = n / norm if norm > 1.0e-9 else np.array([0.0, 0.0, 1.0])
        seed = (
            np.array([1.0, 0.0, 0.0])
            if abs(n[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        first = np.cross(n, seed)
        first_norm = float(np.linalg.norm(first))
        if first_norm <= 1.0e-9:
            return None
        first /= first_norm
        second = np.cross(n, first)
        return first, second

    @classmethod
    def _wall_half_extents_for_mesh(cls, mesh, normal, fallback):
        """Fit a padded rectangular wall to the model cross-section.

        Older results stored a square half-size based on the full 3-D model
        diagonal. For a long crash rail that makes the wall several times
        larger than the impacted section. Recompute the two transverse
        half-extents from the displayed mesh so cached results also render
        correctly without being rerun.
        """
        axes = cls._wall_axes(normal)
        if axes is None:
            return float(fallback), float(fallback)
        n_key = tuple(round(float(v), 6) for v in np.asarray(normal, dtype=float).reshape(-1)[:3])
        cache = getattr(mesh, "_pylcss_wall_extents_cache", None)
        if isinstance(cache, dict) and n_key in cache:
            return cache[n_key]
        try:
            points = np.asarray(mesh.p, dtype=float)
            points = points.T if points.shape[0] in (2, 3) else points
            points = points[:, :3]
            first, second = axes
            first_span = float(np.ptp(points @ first))
            second_span = float(np.ptp(points @ second))
            model_diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
            minimum_half = max(0.035 * model_diagonal, 1.0e-6)
            extents = (
                max(minimum_half, 0.54 * first_span),
                max(minimum_half, 0.54 * second_span),
            )
            try:
                if not isinstance(cache, dict):
                    cache = {}
                    mesh._pylcss_wall_extents_cache = cache
                cache[n_key] = extents
            except Exception:
                pass
            return extents
        except Exception:
            return float(fallback), float(fallback)

    @classmethod
    def _wall_annotation_position(cls, center, normal, half_extents):
        """Place the wall label near a corner instead of over the result field."""
        axes = cls._wall_axes(normal)
        if axes is None:
            return np.asarray(center, dtype=float)
        first, second = axes
        half_values = np.asarray(half_extents, dtype=float).reshape(-1)
        if half_values.size == 1:
            half_first = half_second = float(half_values[0])
        else:
            half_first = float(half_values[0])
            half_second = float(half_values[1])
        return (
            np.asarray(center, dtype=float)
            + 0.78 * half_first * first
            + 0.90 * half_second * second
        )

    @staticmethod
    def _pole_dimensions(info):
        try:
            radius = float(info.get("radius", 0.0) or 0.0)
            half_length = float(info.get("half_length", 0.0) or 0.0)
            axis = np.asarray(info.get("axis") or (0.0, 0.0, 1.0), dtype=float).reshape(3)
        except (TypeError, ValueError):
            return None
        if radius <= 0.0 or half_length <= 0.0 or float(np.linalg.norm(axis)) <= 1.0e-9:
            return None
        return radius, half_length, axis / float(np.linalg.norm(axis))

    @classmethod
    def _make_pole_polydata(cls, center, info):
        """Open cylinder for a rigid pole wall."""
        dimensions = cls._pole_dimensions(info)
        if dimensions is None:
            return None
        radius, half_length, axis = dimensions
        points, quads = pole_surface(center, axis, radius, half_length)
        vtk_points = vtk.vtkPoints()
        for point in points:
            vtk_points.InsertNextPoint(*(float(value) for value in point))
        cells = vtk.vtkCellArray()
        for quad in quads:
            cell = vtk.vtkQuad()
            for corner, point_id in enumerate(quad):
                cell.GetPointIds().SetId(corner, int(point_id))
            cells.InsertNextCell(cell)
        pd = vtk.vtkPolyData()
        pd.SetPoints(vtk_points)
        pd.SetPolys(cells)
        return pd

    @classmethod
    def _pole_label_position(cls, center, info):
        dimensions = cls._pole_dimensions(info)
        if dimensions is None:
            return np.asarray(center, dtype=float)
        radius, half_length, axis = dimensions
        return np.asarray(center, dtype=float) + axis * 0.92 * half_length

    @classmethod
    def _make_wall_polydata(cls, center, normal, half_extents):
        """Rectangular wall fitted to the impacted model cross-section."""
        axes = cls._wall_axes(normal)
        if axes is None:
            return None
        u, v = axes
        half_values = np.asarray(half_extents, dtype=float).reshape(-1)
        if half_values.size == 1:
            half_u = half_v = float(half_values[0])
        else:
            half_u = float(half_values[0])
            half_v = float(half_values[1])
        if (
            not np.isfinite(half_u)
            or not np.isfinite(half_v)
            or half_u <= 0.0
            or half_v <= 0.0
        ):
            return None
        c = np.asarray(center, dtype=float)
        corners = [
            c - u * half_u - v * half_v,
            c + u * half_u - v * half_v,
            c + u * half_u + v * half_v,
            c - u * half_u + v * half_v,
        ]
        pts = vtk.vtkPoints()
        for corner in corners:
            pts.InsertNextPoint(float(corner[0]), float(corner[1]), float(corner[2]))
        quad = vtk.vtkQuad()
        for i in range(4):
            quad.GetPointIds().SetId(i, i)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(quad)
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetPolys(cells)
        return pd

    def _on_crash_timer(self):
        """Timer callback: advance according to speed without starving the event loop."""
        if self._viewer_closed or not self._crash_frames or not self._crash_playing:
            self._crash_timer.stop()
            return
        step = max(1, int(getattr(self, "_crash_frame_step", 1)))
        next_idx = self._crash_frame_idx + step
        if next_idx >= len(self._crash_frames):
            loop_btn = getattr(self, "_loop_btn", None)
            if loop_btn is not None and not loop_btn.isChecked():
                self._crash_frame_idx = len(self._crash_frames) - 1
                self._render_crash_frame(self._crash_frame_idx)
                self._crash_timer.stop()
                self._crash_playing = False
                self._play_btn.setText("\u25b6")
                return
            next_idx %= len(self._crash_frames)
        self._crash_frame_idx = next_idx
        self._render_crash_frame(next_idx)
        # Reschedule only after the frame finished so slow meshes cannot pile up
        # overlapping ticks and freeze user input.
        if self._crash_playing and not self._viewer_closed:
            self._crash_timer.start()

    def _toggle_crash_play(self):
        """Toggle play / pause."""
        if self._crash_playing:
            self._crash_timer.stop()
            self._crash_playing = False
            self._play_btn.setText("\u25b6")
        else:
            self._crash_playing = True
            self._play_btn.setText("\u23f8")  # ⏸
            self._update_timer_interval()
            self._crash_timer.start()

    def _crash_rewind(self):
        """Jump to frame 0."""
        self._crash_timer.stop()
        self._crash_playing = False
        self._play_btn.setText("\u25b6")
        self._crash_frame_idx = 0
        self._render_crash_frame(0)

    def _flush_crash_scrub(self):
        timer = getattr(self, "_crash_scrub_timer", None)
        if timer is not None:
            timer.stop()
        pending = getattr(self, "_crash_scrub_pending", None)
        if pending is None:
            return
        self._crash_scrub_pending = None
        self._crash_frame_idx = pending
        self._render_crash_frame(pending)

    def _on_crash_slider_changed(self, value):
        """User dragged the slider — pause and jump to that frame."""
        self._crash_timer.stop()
        self._crash_playing = False
        self._play_btn.setText("\u25b6")
        if self._crash_slider.isSliderDown():
            self._crash_scrub_pending = int(value)
            if not self._crash_scrub_timer.isActive():
                self._crash_scrub_timer.start()
            return
        self._crash_scrub_pending = None
        if hasattr(self, "_crash_scrub_timer"):
            self._crash_scrub_timer.stop()
        self._crash_frame_idx = value
        self._render_crash_frame(value)

    def _on_speed_changed(self, _):
        """Playback speed changed — update timer interval."""
        if self._crash_playing:
            self._update_timer_interval()
            self._crash_timer.start()

    def _update_timer_interval(self):
        """Set single-shot QTimer interval and frame stride from speed selection.

        Keeps the refresh interval at >= 16 ms (~60 Hz max) and steps multiple
        frames for 4× / 8× so 8× genuinely plays twice as fast as 4× without
        starving the Qt event loop.
        """
        speed_map = {0: 0.25, 1: 0.5, 2: 1.0, 3: 2.0, 4: 4.0, 5: 8.0}
        speed = speed_map.get(self._speed_combo.currentIndex(), 1.0)
        ideal_ms = 33.0 / speed
        if ideal_ms >= 16.0:
            interval_ms = int(round(ideal_ms))
            self._crash_frame_step = 1
        else:
            interval_ms = 16
            self._crash_frame_step = max(1, int(round(speed * 16.0 / 33.0)))
        self._crash_timer.setSingleShot(True)
        self._crash_timer.setInterval(interval_ms)
