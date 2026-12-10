# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Result summary panel and event log of the CAE workbench."""

from __future__ import annotations

import logging

from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["EventLog", "ResultsPanel"]


class EventLog:
    """Session event sink, replacing the former History panel.

    These events are useful in ``pylcss.log`` when reconstructing what a user
    did before a problem, but they are not engineering results and were only
    competing with the results dock for space. Kept as a plain object rather
    than a hidden widget so nothing is rendered or retained by Qt.
    """

    def __init__(self, limit: int = 500):
        self._events = deque(maxlen=limit)

    def add_event(self, event_text):
        """Record one session event and mirror it to the application log."""
        stamped = f"[{datetime.now().strftime('%H:%M:%S')}] {event_text}"
        self._events.append(stamped)
        logging.getLogger(__name__).info("%s", stamped)

    def events(self):
        """Return the retained events, oldest first."""
        return list(self._events)


class _ElidedLabel(QtWidgets.QLabel):
    """Single-line label that ellipsizes rather than wrapping.

    The results dock is narrow, so a long metric name like "Mean-ratio quality
    (5th percentile)" wrapped onto a second line and made that row twice as
    tall as its neighbours. Eliding keeps one row per metric and leaves the
    full text on the tooltip.
    """

    def __init__(self, text="", parent=None, is_key=False):
        super().__init__(parent)
        self._full_text = ""
        self._eliding = False
        self._is_key = is_key
        self.setWordWrap(False)
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elision()

    def full_text(self):
        """The unabbreviated text, whatever is currently displayed."""
        return self._full_text

    def sizeHint(self):
        # Ask for the untruncated width so a row that fits is never shortened.
        return QtCore.QSize(
            self.fontMetrics().horizontalAdvance(self._full_text) + 2,
            super().sizeHint().height(),
        )

    def minimumSizeHint(self):
        if self._is_key:
            # Guarantee key labels (e.g. Type, Backend, Visualization, Work directory)
            # reserve enough space so they are never squeezed into "T...", "Back...".
            adv = self.fontMetrics().horizontalAdvance(self._full_text) + 2
            return QtCore.QSize(min(adv, 130), super().minimumSizeHint().height())
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_elision()

    def _apply_elision(self):
        if self._eliding:
            return
        self._eliding = True
        try:
            metrics = self.fontMetrics()
            rect = self.contentsRect()
            avail_w = rect.width() if rect.width() > 0 else self.width()
            avail_w = max(0, avail_w - 4)
            if avail_w <= 0 or metrics.horizontalAdvance(self._full_text) <= avail_w:
                shown = self._full_text
            else:
                shown = metrics.elidedText(
                    self._full_text, QtCore.Qt.ElideRight, avail_w
                )
            QtWidgets.QLabel.setText(self, shown)
        finally:
            self._eliding = False


class ResultsPanel(QtWidgets.QWidget):
    """Summary of the most recent FEA / Impact / TopOpt solve.

    Pulled from the result dict that the solver nodes already produce — so we
    do not duplicate any computation; this is purely a presentation surface
    for what otherwise only goes to stdout.
    """

    view_mode_requested = QtCore.Signal(str)
    undeformed_requested = QtCore.Signal(bool)
    extrema_requested = QtCore.Signal(bool)
    deform_scale_requested = QtCore.Signal(str)
    hidden_parts_requested = QtCore.Signal(object)

    # Mirrors the inspector's group styling; this panel sits directly beneath
    # it in the same dock and should not look like a different application.
    _RESULTS_QSS = """
        #ResultsPanel { background: #1c1e22; }
        QScrollArea { background: transparent; border: none; }
        #qt_scrollarea_viewport { background: transparent; }
        #Results3DModeButton, #ResultsTablesGraphsButton {
            background-color: transparent;
            color: #e0e4ea;
            border: 1px solid #383e4a;
            border-radius: 5px;
            padding: 5px 8px;
            font-size: 11px;
            font-weight: 600;
        }
        #Results3DModeButton:hover, #ResultsTablesGraphsButton:hover {
            background-color: #383f4d;
            border-color: #4f5869;
            color: #ffffff;
        }
        #Results3DModeButton:pressed, #ResultsTablesGraphsButton:pressed {
            background-color: #1e2229;
        }
        QGroupBox {
            background: #24272d;
            border: 1px solid #2f333a;
            border-radius: 7px;
            margin-top: 13px;
            padding: 9px 7px 7px 7px;
            font-size: 11px;
            font-weight: 600;
            color: #cdd2d9;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 12px;
            padding: 0 4px;
            color: #d29922;
            font-weight: 700;
        }
        QLabel { color: #aab0b8; font-size: 11px; background: transparent; }
    """

    result_received = QtCore.Signal(object, object)
    open_results_page_requested = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        # Matches the inspector so the two halves of the right-hand dock read
        # as one panel.
        self.setObjectName("ResultsPanel")
        self.setStyleSheet(self._RESULTS_QSS)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(0)

        self._empty = QtWidgets.QLabel("No results yet.")
        self._empty.setStyleSheet("color:#8f98a5; font-style:italic;")
        self._empty.setVisible(False)
        # Measure-category values are collected separately from solver runs so
        # they stay on screen while the user inspects a solver result.
        self._measurements = []
        self._last_data = None
        self._results_dialog = None
        self._undeformed_checked = False
        self._extrema_checked = False
        self._hidden_parts: set[str] = set()
        self._part_names: list[str] = []
        self._part_boxes: dict[str, QtWidgets.QCheckBox] = {}

        # Display settings of the shown result, laid out like the setup forms.
        self._header_bar = QtWidgets.QWidget()
        h_layout = QtWidgets.QFormLayout(self._header_bar)
        h_layout.setContentsMargins(4, 4, 4, 4)
        h_layout.setHorizontalSpacing(8)
        h_layout.setVerticalSpacing(5)
        h_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        self._field_combo = QtWidgets.QComboBox()
        self._field_combo.setToolTip("Result quantity drawn on the model.")
        self._field_combo.textActivated.connect(self._on_mode_selected)
        self._undeformed_box = QtWidgets.QCheckBox("Undeformed outline")
        self._undeformed_box.toggled.connect(self._on_undeformed_toggled)
        self._extrema_box = QtWidgets.QCheckBox("Min / max markers")
        self._extrema_box.toggled.connect(self._on_extrema_toggled)

        self._btn_tables_graphs = QtWidgets.QPushButton("Tables & Graphs")
        self._btn_tables_graphs.setObjectName("ResultsTablesGraphsButton")
        self._btn_tables_graphs.setVisible(False)
        self._btn_tables_graphs.clicked.connect(
            lambda: self.open_detailed_results("tables")
        )

        self._parts_label = QtWidgets.QLabel("Parts")
        self._parts_widget = QtWidgets.QWidget()
        self._parts_layout = QtWidgets.QVBoxLayout(self._parts_widget)
        self._parts_layout.setContentsMargins(0, 0, 0, 0)
        self._parts_layout.setSpacing(3)
        self._parts_label.setVisible(False)
        self._parts_widget.setVisible(False)

        h_layout.addRow("Result", self._field_combo)
        h_layout.addRow("", self._undeformed_box)
        h_layout.addRow("", self._extrema_box)
        h_layout.addRow(self._parts_label, self._parts_widget)
        self._header_bar.setVisible(False)
        outer.addWidget(self._header_bar)

        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._content = QtWidgets.QWidget()
        self._content.setMinimumWidth(0)
        self._content_layout = QtWidgets.QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(0)
        self._scroll.setWidget(self._content)
        self._scroll.setVisible(False)

        class _ResultsViewportFilter(QtCore.QObject):
            def __init__(self, content_widget, scroll_widget):
                super().__init__(scroll_widget)
                self._content = content_widget
                self._scroll = scroll_widget

            def eventFilter(self, obj, event):
                if event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
                    vp_w = self._scroll.viewport().width()
                    if vp_w > 0:
                        self._content.setMaximumWidth(vp_w)
                return super().eventFilter(obj, event)

        self._scroll.viewport().installEventFilter(
            _ResultsViewportFilter(self._content, self._scroll)
        )

    def apply_theme(self, theme_name):
        from pylcss.user_interface.common.theme_manager import THEMES
        self._theme_name = "light" if str(theme_name).lower() == "light" else "dark"
        colors = THEMES[self._theme_name]
        self.setStyleSheet(
            f"#ResultsPanel {{ background: {colors['bg_panel']}; }}"
            f"QToolButton {{ background: {colors['bg_input']}; color: {colors['text_main']}; border: 1px solid {colors['border']}; border-radius: 4px; padding: 5px 10px; }}"
            f"QToolButton:hover {{ color: {colors['primary']}; }}"
            f"QLabel {{ color: {colors['text_dim']}; }}"
        )
        self._update_3d_menu()

    def _get_available_3d_modes(self, data: Optional[Dict[str, Any]]) -> List[str]:
        from .result_fields import available_result_fields
        return available_result_fields(data)

    def _update_3d_menu(self):
        data = self._last_data or {}
        modes = self._get_available_3d_modes(data)
        from .result_fields import result_field_name
        current = result_field_name(data, str(data.get("visualization_mode") or modes[0]))
        if data.get("type") == "topopt_voxel":
            from .result_fields import topopt_view_mode
            current = topopt_view_mode(data, current)
        if current not in modes:
            current = modes[0]
        combo = self._field_combo
        blocker = QtCore.QSignalBlocker(combo)
        combo.clear()
        combo.addItems(modes)
        combo.setCurrentText(current)
        del blocker
        for box, checked, enabled in (
            (self._undeformed_box, self._undeformed_checked,
             not data.get("is_envelope") and (data.get("displacement") is not None or bool(data.get("frames")))),
            (self._extrema_box, self._extrema_checked,
             modes != ["Default View"] and current not in {
                 "CAD", "Recovered Surface", "Lattice", "Manufactured Mesh", "Deformed Shape", "Deformed Animation"}),
        ):
            blocker = QtCore.QSignalBlocker(box)
            box.setChecked(checked)
            box.setEnabled(bool(enabled))
            del blocker
        self._update_part_visibility_controls(data)

    def _clear_part_boxes(self):
        self._part_boxes = {}
        while self._parts_layout.count():
            item = self._parts_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _update_part_visibility_controls(self, data: Optional[Dict[str, Any]]):
        from .result_fields import result_part_names

        names = result_part_names(data)
        if len(names) < 2:
            if self._part_names or self._hidden_parts:
                self._part_names = []
                self._hidden_parts.clear()
                self._clear_part_boxes()
            self._parts_label.setVisible(False)
            self._parts_widget.setVisible(False)
            return

        if names != self._part_names:
            self._part_names = list(names)
            self._hidden_parts = {p for p in self._hidden_parts if p in names}
            self._clear_part_boxes()
            for name in names:
                box = QtWidgets.QCheckBox(name)
                box.setToolTip(f"Show or hide {name} in the 3D results view.")
                box.setChecked(name not in self._hidden_parts)
                box.toggled.connect(
                    lambda checked, part_name=name: self._on_part_toggled(part_name, checked)
                )
                self._parts_layout.addWidget(box)
                self._part_boxes[name] = box
        self._parts_label.setVisible(True)
        self._parts_widget.setVisible(True)

    def _on_part_toggled(self, part_name: str, visible: bool):
        if visible:
            self._hidden_parts.discard(part_name)
        else:
            self._hidden_parts.add(part_name)
        self.hidden_parts_requested.emit(frozenset(self._hidden_parts))

    def _on_mode_selected(self, mode: str):
        if self._field_combo.currentText() != mode:
            blocker = QtCore.QSignalBlocker(self._field_combo)
            self._field_combo.setCurrentText(mode)
            del blocker
        if self._last_data is not None:
            self._last_data["visualization_mode"] = mode
        self.view_mode_requested.emit(mode)

    def _on_undeformed_toggled(self, checked: bool):
        self._undeformed_checked = bool(checked)
        self.undeformed_requested.emit(bool(checked))

    def _on_extrema_toggled(self, checked: bool):
        self._extrema_checked = bool(checked)
        self.extrema_requested.emit(bool(checked))

    def open_detailed_results(self, initial_tab: str = "tables"):
        """Open the full-width Tables & Graphs page of the CAE window."""
        self.open_results_page_requested.emit(str(initial_tab))

    @staticmethod
    def _fmt(value, unit=""):
        if value is None:
            return "—"
        try:
            v = float(value)
        except (TypeError, ValueError):
            return str(value)
        if v == 0.0:
            return f"0 {unit}".strip()
        if abs(v) >= 1e3 or abs(v) < 1e-2:
            return f"{v:.3e} {unit}".strip()
        return f"{v:.4g} {unit}".strip()

    def _clear(self):
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.deleteLater()

    def clear_results(self):
        """Forget solver and measurement data when the project changes."""
        self._last_data = None
        self._measurements = []
        self._hidden_parts.clear()
        self._part_names = []
        self._clear_part_boxes()
        self._parts_label.setVisible(False)
        self._parts_widget.setVisible(False)
        self._clear()
        self.setVisible(False)
        self._empty.setVisible(False)
        self._header_bar.setVisible(False)

    def _add_section(self, title, rows):
        """rows: list of (label, value-string)."""
        group = QtWidgets.QGroupBox(title)
        grid = QtWidgets.QGridLayout(group)
        grid.setContentsMargins(10, 6, 10, 10)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        # Proportional 56/44 grid split so key names like "Type", "Backend", "Nodes",
        # "Volume", "Mass", "Solver status" are never crushed by long value strings.
        grid.setColumnStretch(0, 56)
        grid.setColumnStretch(1, 44)

        for row_idx, (label, val) in enumerate(rows):
            lk = _ElidedLabel(label, is_key=True)
            lk.setStyleSheet("color: #B0BEC5;")
            lk.setSizePolicy(
                QtWidgets.QSizePolicy.Ignored,
                QtWidgets.QSizePolicy.Preferred,
            )
            lv = _ElidedLabel(val, is_key=False)
            lv.setStyleSheet("color: #FAFAFA; font-weight: bold;")
            lv.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lv.setSizePolicy(
                QtWidgets.QSizePolicy.Ignored,
                QtWidgets.QSizePolicy.Preferred,
            )
            lv.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(lk, row_idx, 0)
            grid.addWidget(lv, row_idx, 1)
        self._content_layout.addWidget(group)

    def _add_topology_history_plot(self, data):
        """Plot normalized convergence responses already cached by TopOpt."""
        try:
            import pyqtgraph as pg
        except Exception:
            logging.getLogger(__name__).debug(
                "pyqtgraph is unavailable; convergence chart omitted.",
                exc_info=True,
            )
            return

        curves = []

        def _normalized(values):
            array = np.asarray(
                [] if values is None else values,
                dtype=float,
            ).reshape(-1)
            array = array[np.isfinite(array)]
            if array.size < 2:
                return None
            reference = max(abs(float(array[0])), 1.0e-30)
            return array / reference

        objective = _normalized(data.get("objective_history"))
        if objective is not None:
            curves.append(("Objective / initial", objective, "#58a6ff"))

        raw_change = data.get("change_history")
        change = np.asarray(
            [] if raw_change is None else raw_change,
            dtype=float,
        ).reshape(-1)
        change = change[np.isfinite(change)]
        if change.size >= 2:
            curves.append(("Design change", change, "#d29922"))

        raw_stress = data.get("stress_history")
        stress = np.asarray(
            [] if raw_stress is None else raw_stress,
            dtype=float,
        ).reshape(-1)
        stress = stress[np.isfinite(stress)]
        stress_meta = data.get("stress_aggregation")
        allowable = (
            float(stress_meta.get("allowable_stress") or 0.0)
            if isinstance(stress_meta, dict)
            else 0.0
        )
        if stress.size >= 2 and allowable > 0.0:
            curves.append(("Stress utilization", stress / allowable, "#f85149"))

        if not curves:
            return

        group = QtWidgets.QGroupBox("Convergence History")
        layout = QtWidgets.QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        plot = pg.PlotWidget(background=None)
        plot.setMinimumHeight(190)
        plot.showGrid(x=True, y=True, alpha=0.20)
        plot.setLabel("bottom", "Iteration")
        plot.setLabel("left", "Normalized response")
        plot.addLegend(offset=(8, 8))
        for label, values, color in curves:
            iterations = np.arange(1, len(values) + 1, dtype=float)
            plot.plot(
                iterations,
                values,
                name=label,
                pen=pg.mkPen(color=color, width=2),
            )
        if any(label == "Stress utilization" for label, *_rest in curves):
            plot.addLine(
                y=1.0,
                pen=pg.mkPen(
                    "#f85149",
                    width=1,
                    style=QtCore.Qt.DashLine,
                ),
            )
        layout.addWidget(plot)
        self._content_layout.addWidget(group)

    # Energy channels drawn on the balance chart, in legend order.  Kinetic and
    # internal energy are the physics; hourglass and contact energy are the
    # numerical-health traces a reviewer checks before trusting the run.
    _CRASH_ENERGY_CHANNELS = (
        ("kinetic_energy_kj", "Kinetic", "#58a6ff"),
        ("internal_energy_kj", "Internal (absorbed)", "#3fb950"),
        ("total_energy_kj", "Total", "#c9d1d9"),
        ("external_work_kj", "External work", "#9e8ac9"),
        ("contact_energy_kj", "Contact", "#d29922"),
        ("hourglass_energy_kj", "Hourglass", "#f85149"),
    )

    @staticmethod
    def _crash_channel(source, name):
        """Return a 1-D channel from a measurement group, or None.

        Sample order is preserved rather than compacted: these channels are
        plotted against each other, so dropping a non-finite sample from one
        would silently shift it against its partner.  pyqtgraph already renders
        a NaN as a break in the line, which is the honest representation.
        """
        if not isinstance(source, dict):
            return None
        raw = source.get(name)
        if raw is None:
            return None
        try:
            values = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if values.size < 2 or not np.any(np.isfinite(values)):
            return None
        return values

    def _add_crash_history_plots(self, data):
        """Plot the available crash time histories.

        The backend stores both unfiltered and CFC-filtered traces, so the
        crush curve and pulse show the filtered signal used for peak reporting
        with the raw trace behind it — standard crash engineering convention.
        """
        histories = data.get("histories")
        if not isinstance(histories, dict):
            return
        raw = histories.get("raw")
        processed = histories.get("processed")
        if not isinstance(processed, dict):
            return
        try:
            import pyqtgraph as pg
        except Exception:
            logging.getLogger(__name__).debug(
                "pyqtgraph is unavailable; crash history charts omitted.",
                exc_info=True,
            )
            return

        def _new_plot(title, x_label, y_label):
            plot = pg.PlotWidget(background=None, title=title)
            plot.setMinimumHeight(190)
            plot.showGrid(x=True, y=True, alpha=0.20)
            plot.setLabel("bottom", x_label)
            plot.setLabel("left", y_label)
            plot.addLegend(offset=(8, 8))
            return plot

        plots = []

        # 1. Force vs crush — the curve that defines mean force, CFE, and SEA.
        crush = self._crash_channel(processed, "crush_displacement_mm")
        force = self._crash_channel(processed, "rigid_wall_force_kN")
        if crush is not None and force is not None:
            count = min(crush.size, force.size)
            plot = _new_plot(
                "Crush curve", "Crush displacement (mm)", "Wall force (kN)"
            )
            raw_force = self._crash_channel(raw, "rigid_wall_force_kN")
            if raw_force is not None and raw_force.size >= count:
                plot.plot(
                    crush[:count],
                    raw_force[:count],
                    name="Unfiltered",
                    pen=pg.mkPen(color="#475569", width=1),
                )
            filter_label = self._crash_filter_label(histories, "force_filter")
            plot.plot(
                crush[:count],
                force[:count],
                name=filter_label,
                pen=pg.mkPen(color="#58a6ff", width=2),
            )
            mean_force = self._crash_metric(histories, "mean_crushing_force_kN")
            if mean_force:
                plot.addLine(
                    y=mean_force,
                    pen=pg.mkPen("#d29922", width=1, style=QtCore.Qt.DashLine),
                )
            plots.append(plot)

        time_ms = self._crash_channel(processed, "time_ms")

        # 2. Energy balance — the primary numerical-validity check.
        if time_ms is not None:
            energy_plot = _new_plot("Energy balance", "Time (ms)", "Energy (kJ)")
            drawn = 0
            for name, label, color in self._CRASH_ENERGY_CHANNELS:
                channel = self._crash_channel(processed, name)
                if channel is None:
                    continue
                count = min(time_ms.size, channel.size)
                energy_plot.plot(
                    time_ms[:count],
                    channel[:count],
                    name=label,
                    pen=pg.mkPen(color=color, width=2),
                )
                drawn += 1
            if drawn:
                plots.append(energy_plot)

        # 3. Deceleration pulse — what an occupant-safety reviewer reads first.
        pulse = self._crash_channel(processed, "acceleration_g")
        if time_ms is not None and pulse is not None:
            count = min(time_ms.size, pulse.size)
            plot = _new_plot(
                "Deceleration pulse", "Time (ms)", "Acceleration (g)"
            )
            raw_pulse = self._crash_channel(raw, "acceleration_g")
            if raw_pulse is not None and raw_pulse.size >= count:
                plot.plot(
                    time_ms[:count],
                    raw_pulse[:count],
                    name="Unfiltered",
                    pen=pg.mkPen(color="#475569", width=1),
                )
            plot.plot(
                time_ms[:count],
                pulse[:count],
                name=self._crash_filter_label(histories, "acceleration_filter"),
                pen=pg.mkPen(color="#f85149", width=2),
            )
            plots.append(plot)

        if not plots:
            return
        group = QtWidgets.QGroupBox("Impact time histories")
        layout = QtWidgets.QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)
        for plot in plots:
            layout.addWidget(plot)
        self._content_layout.addWidget(group)

    @staticmethod
    def _crash_filter_label(histories, key):
        """Name the CFC class the backend actually applied, e.g. 'CFC 600'."""
        processing = histories.get("processing")
        label = ""
        if isinstance(processing, dict):
            label = str(processing.get(key) or "").strip()
        return label or "Filtered"

    @staticmethod
    def _crash_metric(histories, name):
        """Return a finite scalar metric, or 0.0 when unavailable."""
        metrics = histories.get("metrics")
        if not isinstance(metrics, dict):
            return 0.0
        try:
            value = float(metrics.get(name) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return value if np.isfinite(value) else 0.0

    _SOLVER_RESULT_TYPES = (
        "fea",
        "modal",
        "crash",
        "external_solver",
        "topopt_voxel",
        "mesh",
        "remesh",
    )

    @classmethod
    def measurement_rows(cls, node_name, class_name, result):
        """Format one Measure node's output as ``(label, value)`` rows.

        Measure Distance and Surface Area return a bare number so they can feed
        numeric inputs downstream; Mass Properties and Bounding Box return a
        dictionary.  Both shapes are normalized here.
        """
        label = str(node_name or class_name)
        if isinstance(result, dict):
            prop = result.get("property")
            if prop == "mass_properties":
                center = result.get("center_of_mass") or ()
                rows = [
                    (f"{label} — mass", cls._fmt(result.get("mass"), "kg")),
                    (f"{label} — volume", cls._fmt(result.get("volume"), "mm³")),
                ]
                if len(center) >= 3:
                    rows.append(
                        (
                            f"{label} — centre of mass",
                            ", ".join(cls._fmt(v, "mm") for v in center[:3]),
                        )
                    )
                return rows
            if prop == "bounding_box":
                return [
                    (
                        f"{label} — size (L × W × H)",
                        " × ".join(
                            cls._fmt(result.get(key))
                            for key in ("length", "width", "height")
                        )
                        + " mm",
                    ),
                    (
                        f"{label} — enclosed volume",
                        cls._fmt(result.get("volume"), "mm³"),
                    ),
                ]
            return []
        if isinstance(result, (int, float)) and not isinstance(result, bool):
            unit = "mm²" if class_name == "SurfaceAreaNode" else "mm"
            return [(label, cls._fmt(result, unit))]
        return []

    def set_measurements(self, measurements):
        """Show the Measure-node values collected after a graph run."""
        self._measurements = [
            (str(key), str(value)) for key, value in (measurements or [])
        ]
        self.show_result(self._last_data)

    def show_result(self, data, *, notify: bool = True):
        """Populate from a solver result dict.  Safe to call with None.

        Pass ``notify=False`` when syncing the header combo in response to a
        viewer-initiated field change or threshold preview so downstream
        detail pages are not rebuilt and re-rendered redundantly.
        """
        solver_data = (
            data
            if isinstance(data, dict)
            and data.get("type") in self._SOLVER_RESULT_TYPES
            else None
        )
        if solver_data is not None:
            self._last_data = solver_data
        if solver_data is None and not self._measurements:
            self.setVisible(False)
            self._empty.setVisible(False)
            self._header_bar.setVisible(False)
            return

        self._clear()
        self._empty.setVisible(False)
        if solver_data is not None:
            self.setVisible(True)
            self._header_bar.setVisible(True)
            self._update_3d_menu()
            if notify:
                self.result_received.emit(self._last_data, self._measurements)
        else:
            self.setVisible(False)
            self._header_bar.setVisible(False)
        return
