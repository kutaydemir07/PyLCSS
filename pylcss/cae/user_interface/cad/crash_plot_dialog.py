# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Interactive time-history and crashworthiness curves dialog."""

from __future__ import annotations

import csv
import logging
import pickle
from typing import Any, Callable

import numpy as np
from PySide6 import QtCore, QtWidgets

import matplotlib
if matplotlib.get_backend().lower() not in {"qtagg", "qt5agg", "agg"}:
    matplotlib.use("QtAgg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from pylcss.user_interface.background_shutdown import stop_widget_workers

logger = logging.getLogger(__name__)

__all__ = ["CrashPlotDialog"]


class _CrashExportWorker(QtCore.QThread):
    """Run CSV or Matplotlib image export off the GUI thread."""

    succeeded = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, task: Callable[[], str], parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            message = self._task()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(message)


def _first_array(*candidates: Any) -> np.ndarray:
    """Return the first non-empty numeric 1-D array without array truthiness errors."""
    for value in candidates:
        if value is None:
            continue
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size > 0:
            return arr
    return np.asarray([], dtype=float)


def _first_float(*candidates: Any, default: float = 0.0) -> float:
    for value in candidates:
        if value is None:
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(num):
            return num
    return float(default)


def _is_dark_theme(parent: QtWidgets.QWidget | None) -> bool:
    app = QtWidgets.QApplication.instance()
    widget = parent if parent is not None else app
    if widget is not None and hasattr(widget, "palette"):
        bg = widget.palette().window().color()
        return bg.lightness() < 128
    return True


class CrashPlotDialog(QtWidgets.QDialog):
    """Explicit dynamics crashworthiness curve viewer.

    Provides:
    1. Force vs. Displacement (F-d) with Mean Force, Peak Force, and work area.
    2. Force vs. Time (F-t) unfiltered and CFC-filtered traces.
    3. Energy Balance (Total, Kinetic, Internal, Hourglass, Contact) vs. Time.
    4. Wall / Body Velocity (v-t) vs. Time.
    5. Deceleration Pulse (a-t) vs. Time.
    6. CSV and PNG/PDF export capabilities.
    """

    time_requested = QtCore.Signal(float)

    def __init__(self, crash_result: dict[str, Any], parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Crash Curves")
        self.resize(940, 650)
        self.setMinimumSize(760, 500)

        self._dark = _is_dark_theme(parent)
        if self._dark:
            self._bg = "#161922"
            self._ax_bg = "#1e222e"
            self._fg = "#eceff4"
            self._muted = "#9aa0a6"
            self._grid = "#2e3440"
            self._border = "#3b4252"
            tab_bg = "#232834"
            tab_hover = "#2c3240"
            btn_bg = "#2c3e50"
            btn_fg = "#ffffff"
            accent = "#1e5aab"
        else:
            self._bg = "#f8fafc"
            self._ax_bg = "#ffffff"
            self._fg = "#0f172a"
            self._muted = "#475569"
            self._grid = "#cbd5e1"
            self._border = "#cbd5e1"
            tab_bg = "#e2e8f0"
            tab_hover = "#cbd5e1"
            btn_bg = "#e2e8f0"
            btn_fg = "#0f172a"
            accent = "#0969da"

        self.setStyleSheet(
            f"""
            QDialog {{ background-color: {self._bg}; color: {self._fg}; }}
            QTabWidget::pane {{ border: 1px solid {self._border}; background-color: {self._bg}; }}
            QTabBar::tab {{
                background: {tab_bg}; color: {self._muted}; padding: 8px 14px;
                border-top-left-radius: 4px; border-top-right-radius: 4px;
                font-weight: bold; font-size: 11px; margin-right: 2px;
            }}
            QTabBar::tab:selected {{ background: {accent}; color: #ffffff; }}
            QTabBar::tab:hover:!selected {{ background: {tab_hover}; color: {self._fg}; }}
            QPushButton {{
                background: {btn_bg}; color: {btn_fg}; border: 1px solid {self._border};
                border-radius: 4px; padding: 6px 14px; font-weight: bold; font-size: 11px;
            }}
            QPushButton:hover {{ background: {accent}; color: #ffffff; }}
            QLabel {{ color: {self._fg}; font-size: 11px; }}
            """
        )

        self._result = crash_result or {}
        self._extract_data()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addWidget(self._build_header_widget())

        self._tabs = QtWidgets.QTabWidget()
        self._tab_fd = QtWidgets.QWidget()
        self._tab_ft = QtWidgets.QWidget()
        self._tab_energy = QtWidgets.QWidget()
        self._tab_vel = QtWidgets.QWidget()
        self._tab_accel = QtWidgets.QWidget()

        self._init_fd_tab()
        self._init_ft_tab()
        self._init_energy_tab()
        self._init_vel_tab()
        self._init_accel_tab()

        self._tabs.addTab(self._tab_fd, "Force vs. Crush (F-d)")
        self._tabs.addTab(self._tab_ft, "Force vs. Time (F-t)")
        self._tabs.addTab(self._tab_energy, "Energy Balance")
        self._tabs.addTab(self._tab_vel, "Velocity (v-t)")
        self._tabs.addTab(self._tab_accel, f"{self._pulse_label} (a-t)")
        self._canvases = (self._canvas_fd, self._canvas_ft, self._canvas_energy,
                          self._canvas_vel, self._canvas_accel)
        self._time_markers = []
        for canvas in self._canvases:
            axis = canvas.figure.axes[0]
            self._time_markers.append(axis.axvline(np.nan, color=accent, linewidth=1.5, visible=False))
            canvas.mpl_connect("button_press_event", self._request_playback_time)
        self._tabs.currentChanged.connect(lambda index: self._canvases[index].draw_idle())
        layout.addWidget(self._tabs, stretch=1)

        btn_bar = QtWidgets.QHBoxLayout()
        btn_bar.setSpacing(8)

        lbl_hint = QtWidgets.QLabel(
            f"Force {self._force_filter_label} · {self._pulse_label} {self._accel_filter_label}"
        )
        lbl_hint.setToolTip("Click a curve to move to the nearest saved animation frame.\n" + self._signal_sources)
        lbl_hint.setStyleSheet(f"color: {self._muted}; font-size: 10px;")
        btn_bar.addWidget(lbl_hint)
        btn_bar.addStretch(1)

        btn_export_csv = QtWidgets.QPushButton("Export CSV Data…")
        btn_export_csv.setToolTip("Export time history arrays to a spreadsheet CSV file")
        btn_export_csv.clicked.connect(self._export_csv)
        btn_bar.addWidget(btn_export_csv)
        self._btn_export_csv = btn_export_csv

        btn_export_png = QtWidgets.QPushButton("Save Plot Image…")
        btn_export_png.setToolTip("Save the current curve view to high-resolution PNG or PDF")
        btn_export_png.clicked.connect(self._save_image)
        btn_bar.addWidget(btn_export_png)
        self._btn_export_png = btn_export_png
        self._export_worker: _CrashExportWorker | None = None

        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_bar.addWidget(btn_close)

        layout.addLayout(btn_bar)

    def set_playback_time(self, time_ms: float) -> None:
        """Move the plot cursors to the physical time of the displayed frame."""
        for index, marker in enumerate(self._time_markers):
            position = time_ms
            if index == 0:
                count = min(self._t.size, self._d.size)
                if not count:
                    continue
                position = float(np.interp(time_ms, self._t[:count], self._d[:count]))
            marker.set_xdata([position, position])
            marker.set_visible(True)
        self._canvases[self._tabs.currentIndex()].draw_idle()

    def _request_playback_time(self, event) -> None:
        if event.button != 1 or event.inaxes is None or event.xdata is None or not self._t.size:
            return
        if event.canvas is self._canvas_fd:
            count = min(self._t.size, self._d.size)
            if not count:
                return
            index = int(np.argmin(np.abs(self._d[:count] - event.xdata)))
            self.time_requested.emit(float(self._t[index]))
        else:
            self.time_requested.emit(float(event.xdata))

    def _extract_data(self):
        """Extract and align arrays from result dictionary without ndarray bool pitfalls."""
        histories = self._result.get("histories") or {}
        raw = histories.get("raw") or {}
        proc = histories.get("processed") or {}
        processing = histories.get("processing") or {}
        measurement = histories.get("measurement") or {}
        th = self._result.get("time_history") or {}
        metrics = self._result.get("crash_metrics") or histories.get("metrics") or {}

        force_flt = processing.get("force_filter") or {}
        accel_flt = processing.get("acceleration_filter") or {}
        f_cfc = force_flt.get("cfc")
        a_cfc = accel_flt.get("cfc")
        self._force_filtered = bool(f_cfc and force_flt.get("applied"))
        self._accel_filtered = bool(a_cfc and accel_flt.get("applied"))
        self._force_filter_label = f"CFC {int(f_cfc)}" if self._force_filtered else "Unfiltered"
        self._accel_filter_label = f"CFC {int(a_cfc)}" if self._accel_filtered else "Unfiltered"
        prescribed = bool(measurement.get("effective_prescribed_wall"))
        self._pulse_label = "Impact-face acceleration" if prescribed else "Deceleration"
        self._signal_sources = "\n".join(
            str(measurement[key]) for key in ("force_source", "pulse_source") if measurement.get(key)
        )

        # Time
        self._t = _first_array(raw.get("time_ms"), proc.get("time_ms"), th.get("t_ms"), th.get("time_ms"))

        # Stroke / Displacement
        self._d = _first_array(proc.get("crush_displacement_mm"), raw.get("crush_displacement_mm"))

        # Force
        self._f_filt = _first_array(proc.get("rigid_wall_force_kN"), raw.get("rigid_wall_force_kN"))
        self._f_raw = _first_array(raw.get("rigid_wall_force_kN"))

        # Energies
        self._ke = _first_array(raw.get("kinetic_energy_kj"), th.get("ke_kj"), th.get("kinetic_energy_kj"))
        self._ie = _first_array(raw.get("internal_energy_kj"), th.get("ie_kj"), th.get("internal_energy_kj"))
        self._rke = _first_array(raw.get("rotational_kinetic_energy_kj"), th.get("rke_kj"))
        self._tot = _first_array(raw.get("total_energy_kj"), th.get("tot_kj"), th.get("total_energy_kj"))
        if self._tot.size == 0 and self._ke.size >= 2 and self._ie.size >= 2:
            n_tot = min(self._ke.size, self._ie.size)
            tot = self._ke[:n_tot] + self._ie[:n_tot]
            if self._rke.size >= n_tot:
                tot = tot + self._rke[:n_tot]
            self._tot = tot
        self._hg = _first_array(raw.get("hourglass_energy_kj"), th.get("he_kj"), th.get("hourglass_energy_kj"))
        self._ce = _first_array(raw.get("contact_energy_kj"), th.get("ce_kj"), th.get("contact_energy_kj"))
        self._plastic_work = _first_array(raw.get("plastic_work_kj"), th.get("plastic_work_kj"))
        self._added_mass_kg = _first_array(raw.get("added_mass_kg"))
        self._added_mass_pct = _first_array(raw.get("added_mass_pct"))

        # Velocity (prefer rigid wall for moving impactor / prescribed wall, or CoM velocity for moving body)
        scenario = str(measurement.get("scenario") or "")
        if scenario == "moving_body_fixed_wall":
            self._v = _first_array(raw.get("moving_body_velocity_m_s"))
            self._v_label = "Moving Body CoM Velocity [m/s]"
        else:
            self._v = _first_array(raw.get("rigid_wall_velocity_m_s"))
            self._v_label = "Rigid Wall Velocity [m/s]"
        if not self._v.size:
            self._v = _first_array(raw.get("reference_velocity_m_s"))
            self._v_label = "Reference Velocity [m/s]"

        # Acceleration
        self._a_filt = _first_array(proc.get("acceleration_g"), raw.get("acceleration_g"))
        self._a_raw = _first_array(raw.get("acceleration_g"))

        # Metrics
        self._peak_force = _first_float(
            self._result.get("peak_force"),
            metrics.get("peak_crushing_force_kN"),
            np.max(self._f_filt) if self._f_filt.size else None,
        )
        self._mean_force = _first_float(
            self._result.get("mean_force"),
            metrics.get("mean_crushing_force_kN"),
        )
        self._cfe = _first_float(
            self._result.get("crush_force_efficiency"),
            metrics.get("crush_force_efficiency"),
            (self._mean_force / self._peak_force if self._peak_force > 0 else 0.0),
        )
        self._sea = _first_float(
            self._result.get("specific_energy_absorption"),
            metrics.get("specific_energy_absorption_kJ_kg"),
        )
        self._absorbed_energy = _first_float(
            self._result.get("absorbed_energy_kj"),
            metrics.get("absorbed_energy_kJ"),
        )
        self._stroke = _first_float(
            self._result.get("crush_distance"),
            metrics.get("useful_crush_stroke_mm"),
            self._d[-1] if self._d.size else None,
        )
        self._peak_accel = _first_float(
            self._result.get("peak_acceleration_g"),
            metrics.get("peak_acceleration_g"),
            np.max(self._a_filt) if self._a_filt.size else None,
        )
        self._delta_v = _first_float(
            self._result.get("delta_v"),
            metrics.get("delta_v_m_s"),
        )

    def _build_header_widget(self) -> QtWidgets.QWidget:
        frame = QtWidgets.QFrame()
        frame.setStyleSheet(
            f"background: {self._ax_bg}; border: 1px solid {self._border}; border-radius: 6px; padding: 6px;"
        )
        hbox = QtWidgets.QHBoxLayout(frame)
        hbox.setContentsMargins(10, 4, 10, 4)
        hbox.setSpacing(18)

        cfe_pct = self._cfe * 100.0
        sea_col = "#4fc3f7" if self._dark else "#0369a1"
        lbl_cfe = QtWidgets.QLabel(f"<b>Crush force efficiency</b> {cfe_pct:.1f}%")
        lbl_cfe.setToolTip("Mean crush force divided by peak crush force using the same signal.")
        hbox.addWidget(lbl_cfe)

        lbl_sea = QtWidgets.QLabel(f"<b>SEA:</b> <span style='color: {sea_col}; font-size: 13px;'>{self._sea:.2f} kJ/kg</span>")
        lbl_sea.setToolTip("Specific Energy Absorption per unit structural mass")
        hbox.addWidget(lbl_sea)

        lbl_f = QtWidgets.QLabel(f"<b>F<sub>peak</sub>:</b> {self._peak_force:.2f} kN &nbsp;|&nbsp; <b>F<sub>mean</sub>:</b> {self._mean_force:.2f} kN")
        hbox.addWidget(lbl_f)

        lbl_e = QtWidgets.QLabel(f"<b>E<sub>int</sub>:</b> {self._absorbed_energy:.3g} kJ &nbsp;|&nbsp; <b>Stroke:</b> {self._stroke:.1f} mm")
        hbox.addWidget(lbl_e)

        hbox.addStretch(1)
        return frame

    def _style_axes(self, ax):
        ax.set_facecolor(self._ax_bg)
        ax.tick_params(colors=self._fg, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(self._border)
            spine.set_linewidth(1.0)
        ax.grid(True, linestyle="--", alpha=0.45, color=self._grid)
        ax.title.set_color(self._fg)
        ax.title.set_fontsize(11)
        ax.title.set_weight("bold")
        ax.xaxis.label.set_color(self._fg)
        ax.xaxis.label.set_fontsize(10)
        ax.yaxis.label.set_color(self._fg)
        ax.yaxis.label.set_fontsize(10)

    def _legend(self, ax, loc="best"):
        ax.legend(facecolor=self._ax_bg, edgecolor=self._border, labelcolor=self._fg, fontsize=9, loc=loc)

    def _init_fd_tab(self):
        vbox = QtWidgets.QVBoxLayout(self._tab_fd)
        vbox.setContentsMargins(6, 6, 6, 6)

        fig = Figure(facecolor=self._bg, tight_layout=True)
        canvas = FigureCanvas(fig)
        self._canvas_fd = canvas
        vbox.addWidget(canvas)

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        ax.set_title("Crushing Force vs. Displacement (F-d)")
        ax.set_xlabel("Crush Displacement d [mm]")
        ax.set_ylabel("Crushing Force F [kN]")

        if self._d.size >= 2 and self._f_filt.size >= 2:
            n = min(self._d.size, self._f_filt.size)
            d = self._d[:n]
            f_filt = self._f_filt[:n]
            c_filt = "#00d2ff" if self._dark else "#0969da"
            c_raw = "#64748b" if self._dark else "#94a3b8"
            c_mean = "#ffd600" if self._dark else "#b45309"

            if self._force_filtered and self._f_raw.size >= n:
                ax.plot(d, self._f_raw[:n], label="Raw Force", color=c_raw, linestyle=":", linewidth=1.0, alpha=0.6)

            ax.plot(d, f_filt, label=f"Force ({self._force_filter_label})", color=c_filt, linewidth=2.0)
            work_kj = float(np.trapezoid(f_filt, d)) / 1000.0
            ax.fill_between(d, 0, f_filt, color=c_filt, alpha=0.14, label=f"Loading work ({work_kj:.3g} kJ)")

            if self._mean_force > 0:
                ax.axhline(self._mean_force, color=c_mean, linestyle="--", linewidth=1.5, label=f"Mean Force ({self._mean_force:.2f} kN)")

            if self._peak_force > 0 and d.size > 0:
                idx_peak = int(np.argmax(f_filt))
                ax.scatter([d[idx_peak]], [self._peak_force], color="#dc2626" if not self._dark else "#ff5252",
                           s=50, zorder=5, label=f"Peak Force ({self._peak_force:.2f} kN)")

            y_max = max(float(np.max(f_filt)), self._peak_force, 1e-6)
            if self._force_filtered and self._f_raw.size >= n:
                y_max = max(y_max, float(np.nanmax(self._f_raw[:n])))
            ax.set_xlim(left=0, right=max(float(d[-1]) * 1.05, 0.1))
            ax.set_ylim(bottom=0, top=max(y_max * 1.15, 0.1))
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, "No Force-Displacement channel available\n(Check simulation termination or rigid wall configuration)",
                    horizontalalignment="center", verticalalignment="center", transform=ax.transAxes,
                    color=self._muted, fontsize=11)

    def _init_ft_tab(self):
        vbox = QtWidgets.QVBoxLayout(self._tab_ft)
        vbox.setContentsMargins(6, 6, 6, 6)

        fig = Figure(facecolor=self._bg, tight_layout=True)
        canvas = FigureCanvas(fig)
        self._canvas_ft = canvas
        vbox.addWidget(canvas)

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        ax.set_title("Rigid Wall Reaction Force vs. Time (F-t)")
        ax.set_xlabel("Time t [ms]")
        ax.set_ylabel("Force F [kN]")

        if self._t.size >= 2 and self._f_filt.size >= 2:
            n = min(self._t.size, self._f_filt.size)
            t = self._t[:n]
            f_filt = self._f_filt[:n]
            c_filt = "#00d2ff" if self._dark else "#0969da"
            c_raw = "#64748b" if self._dark else "#94a3b8"
            if self._force_filtered and self._f_raw.size >= n:
                ax.plot(t, self._f_raw[:n], label="Raw Force", color=c_raw, linestyle=":", linewidth=1.0, alpha=0.6)
            ax.plot(t, f_filt, label=f"Force ({self._force_filter_label})", color=c_filt, linewidth=2.0)
            ax.set_xlim(left=0, right=max(float(t[-1]), 0.01))
            ax.set_ylim(bottom=0)
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, "No Rigid Wall Force channel available",
                    horizontalalignment="center", verticalalignment="center", transform=ax.transAxes,
                    color=self._muted, fontsize=11)

    def _init_energy_tab(self):
        vbox = QtWidgets.QVBoxLayout(self._tab_energy)
        vbox.setContentsMargins(6, 6, 6, 6)

        fig = Figure(facecolor=self._bg, tight_layout=True)
        canvas = FigureCanvas(fig)
        self._canvas_energy = canvas
        vbox.addWidget(canvas)

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        ax.set_title("System Energy Conservation & Balance vs. Time")
        ax.set_xlabel("Time t [ms]")
        ax.set_ylabel("Energy E [kJ]")

        if self._t.size >= 2 and (self._ke.size >= 2 or self._ie.size >= 2):
            n = min(self._t.size, *(arr.size for arr in (self._ke, self._ie, self._tot, self._hg, self._ce) if arr.size >= 2))
            t = self._t[:n]

            if self._tot.size >= n:
                ax.plot(t, self._tot[:n], label="Total Energy (E_tot)",
                        color="#00e676" if self._dark else "#15803d", linewidth=2.0)
            if self._ke.size >= n:
                ax.plot(t, self._ke[:n], label="Kinetic Energy (E_kin)",
                        color="#00e5ff" if self._dark else "#0969da", linewidth=1.8)
            if self._ie.size >= n:
                ax.plot(t, self._ie[:n], label="Internal Energy (E_int)",
                        color="#ff9100" if self._dark else "#d97706", linewidth=1.8)
            if self._plastic_work.size >= n:
                ax.plot(t, self._plastic_work[:n], label="Plastic Work", color="#e879f9" if self._dark else "#a21caf",
                        linestyle="--", linewidth=1.4)
            if self._hg.size >= n:
                ax.plot(t, self._hg[:n], label="Hourglass Energy (E_hg)",
                        color="#f50057" if self._dark else "#dc2626", linestyle="--", linewidth=1.4)
            if self._ce.size >= n:
                ax.plot(t, self._ce[:n], label="Contact Energy (E_cont)",
                        color="#b388ff" if self._dark else "#7c3aed", linestyle=":", linewidth=1.4)

            ax.set_xlim(left=0, right=max(float(t[-1]), 0.01))
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, "No Energy channels available in time history",
                    horizontalalignment="center", verticalalignment="center", transform=ax.transAxes,
                    color=self._muted, fontsize=11)

    def _init_vel_tab(self):
        vbox = QtWidgets.QVBoxLayout(self._tab_vel)
        vbox.setContentsMargins(6, 6, 6, 6)

        fig = Figure(facecolor=self._bg, tight_layout=True)
        canvas = FigureCanvas(fig)
        self._canvas_vel = canvas
        vbox.addWidget(canvas)

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        ax.set_title("Impactor / Moving Body Velocity vs. Time")
        ax.set_xlabel("Time t [ms]")
        ax.set_ylabel(self._v_label)

        if self._t.size >= 2 and self._v.size >= 2:
            n = min(self._t.size, self._v.size)
            t = self._t[:n]
            v = self._v[:n]
            ax.plot(t, v, label=f"{self._v_label.split('[')[0].strip()} (Δv = {self._delta_v:.2f} m/s)",
                    color="#38bdf8" if self._dark else "#0284c7", linewidth=2.0)
            ax.axhline(0.0, color=self._border, linestyle="--", linewidth=0.9)
            ax.set_xlim(left=0, right=max(float(t[-1]), 0.01))
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, "No Velocity channel available in time history",
                    horizontalalignment="center", verticalalignment="center", transform=ax.transAxes,
                    color=self._muted, fontsize=11)

    def _init_accel_tab(self):
        vbox = QtWidgets.QVBoxLayout(self._tab_accel)
        vbox.setContentsMargins(6, 6, 6, 6)

        fig = Figure(facecolor=self._bg, tight_layout=True)
        canvas = FigureCanvas(fig)
        self._canvas_accel = canvas
        vbox.addWidget(canvas)

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        ax.set_title(f"{self._pulse_label} vs. Time")
        ax.set_xlabel("Time t [ms]")
        ax.set_ylabel(f"{self._pulse_label} [g]")

        if self._t.size >= 2 and self._a_filt.size >= 2:
            n = min(self._t.size, self._a_filt.size)
            t = self._t[:n]
            a_filt = self._a_filt[:n]

            if self._accel_filtered and self._a_raw.size >= n:
                ax.plot(t, self._a_raw[:n], label=f"Raw {self._pulse_label.lower()}",
                        color="#64748b" if self._dark else "#94a3b8", linestyle=":", linewidth=1.0, alpha=0.6)

            ax.plot(t, a_filt,
                    label=f"{self._pulse_label} ({self._accel_filter_label}, peak {self._peak_accel:.1f} g)",
                    color="#ff5252" if self._dark else "#dc2626", linewidth=2.0)
            ax.axhline(0, color=self._border, linewidth=0.8)
            ax.set_xlim(left=0, right=max(float(t[-1]), 0.01))
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, "No Acceleration Pulse available\n(Prescribed-speed platen or missing accelerometer channel)",
                    horizontalalignment="center", verticalalignment="center", transform=ax.transAxes,
                    color=self._muted, fontsize=11)

    def _start_export_worker(
        self,
        button: QtWidgets.QPushButton,
        busy_label: str,
        title_ok: str,
        title_err: str,
        task: Callable[[], str],
    ) -> None:
        if self._export_worker is not None and self._export_worker.isRunning():
            return
        original_label = button.text()
        self._btn_export_csv.setEnabled(False)
        self._btn_export_png.setEnabled(False)
        button.setText(busy_label)
        worker = _CrashExportWorker(task, self)
        self._export_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _restore() -> None:
            if self._export_worker is worker:
                self._export_worker = None
            try:
                button.setText(original_label)
                self._btn_export_csv.setEnabled(True)
                self._btn_export_png.setEnabled(True)
            except RuntimeError:
                pass

        def _ok(message: str) -> None:
            _restore()
            QtWidgets.QMessageBox.information(self, title_ok, message)

        def _err(message: str) -> None:
            _restore()
            QtWidgets.QMessageBox.critical(self, title_err, message)

        worker.succeeded.connect(_ok, queued)
        worker.failed.connect(_err, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def closeEvent(self, event) -> None:
        stop_widget_workers(self)
        super().closeEvent(event)

    def _export_csv(self):
        """Export all time-history data to CSV off the GUI thread."""
        n_samples = max(self._t.size, self._d.size, self._f_filt.size)
        if n_samples == 0:
            QtWidgets.QMessageBox.warning(self, "Export", "No time history samples to export.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Crash Time History CSV", "crash_time_history.csv", "CSV Files (*.csv)"
        )
        if not path:
            return

        header = [
            "Time [ms]", "Crush Displacement [mm]",
            f"Filtered Force ({self._force_filter_label}) [kN]", "Raw Force [kN]",
            self._v_label,
            f"Filtered Accel ({self._accel_filter_label}) [g]", "Raw Accel [g]",
            "Kinetic Energy [kJ]", "Internal Energy [kJ]", "Total Energy [kJ]",
            "Hourglass Energy [kJ]", "Contact Energy [kJ]", "Plastic Work [kJ]",
            "Added Mass [kg]", "Added Mass [%]",
        ]
        columns = tuple(
            np.asarray(arr, dtype=float).copy()
            for arr in (
                self._t, self._d, self._f_filt, self._f_raw, self._v,
                self._a_filt, self._a_raw, self._ke, self._ie, self._tot,
                self._hg, self._ce, self._plastic_work,
                self._added_mass_kg, self._added_mass_pct,
            )
        )

        def _write() -> str:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for i in range(n_samples):
                    writer.writerow([
                        f"{float(col[i]):.6g}" if i < col.size else ""
                        for col in columns
                    ])
            return f"Successfully exported {n_samples} samples to:\n{path}"

        self._start_export_worker(
            self._btn_export_csv,
            "Exporting…",
            "Export Complete",
            "Export Error",
            _write,
        )

    def _save_image(self):
        """Save current active plot to PNG or PDF off the GUI thread."""
        tab_map = [
            (self._canvas_fd, "crash_force_displacement.png"),
            (self._canvas_ft, "crash_force_time.png"),
            (self._canvas_energy, "crash_energy_balance.png"),
            (self._canvas_vel, "crash_velocity_time.png"),
            (self._canvas_accel, "crash_deceleration_pulse.png"),
        ]
        idx = self._tabs.currentIndex()
        canvas, name_hint = tab_map[idx] if 0 <= idx < len(tab_map) else tab_map[0]

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Plot Image", name_hint, "PNG Images (*.png);;PDF Files (*.pdf)"
        )
        if not path:
            return

        fig = canvas.figure
        facecolor = fig.get_facecolor()
        saved_canvas = fig.canvas
        figure_bytes = None
        try:
            fig.canvas = None
            figure_bytes = pickle.dumps(fig, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            figure_bytes = None
        finally:
            fig.canvas = saved_canvas

        if figure_bytes is None:
            try:
                fig.savefig(path, dpi=300, facecolor=facecolor, edgecolor="none")
                QtWidgets.QMessageBox.information(self, "Saved", f"Plot image saved to:\n{path}")
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Save Error", f"Failed to save image: {exc}")
            return

        def _render_file() -> str:
            clone = pickle.loads(figure_bytes)
            FigureCanvasAgg(clone)
            clone.savefig(path, dpi=300, facecolor=facecolor, edgecolor="none")
            return f"Plot image saved to:\n{path}"

        self._start_export_worker(
            self._btn_export_png,
            "Saving…",
            "Saved",
            "Save Error",
            _render_file,
        )
