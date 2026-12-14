# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Embedded CAD/FEA viewer assembled from focused rendering mixins."""

from __future__ import annotations

import logging

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets

from .boundary_visuals import BC_PALETTE
from .navigation_cube import NavCubeWidget
from .viewer_boundaries import BoundaryOverlayMixin
from .viewer_crash import CrashPlaybackMixin
from .viewer_interaction import ViewerInteractionMixin
from .viewer_picking import PickingMixin
from .viewer_quality import RenderQualityMixin
from .viewer_scene import SceneRenderingMixin
from .viewer_simulation import SimulationRenderingMixin, parse_stress_scale
from .vtk_widget import VTKRenderWidget

__all__ = ["CQ3DViewer", "NavCubeWidget"]

_MAX_CAPPED_LATTICE_SECTION_FACES = 250_000


class CQ3DViewer(
    CrashPlaybackMixin,
    PickingMixin,
    RenderQualityMixin,
    ViewerInteractionMixin,
    SceneRenderingMixin,
    BoundaryOverlayMixin,
    SimulationRenderingMixin,
    QtWidgets.QWidget,
):
    """Professional embedded CadQuery/VTK viewer."""

    face_picked = QtCore.Signal(list)
    placement_face_clicked = QtCore.Signal(int)
    edge_picked = QtCore.Signal(list)
    vertex_picked = QtCore.Signal(list)
    picking_cancelled = QtCore.Signal()
    # Indices picked so far, after every click of a picking session.
    pick_selection_changed = QtCore.Signal(list)
    face_picking_requested = QtCore.Signal()
    result_field_changed = QtCore.Signal(str)
    deformation_scale_changed = QtCore.Signal(float, str)
    crash_time_changed = QtCore.Signal(float)

    SCALAR_BAR_WIDTH = 0.15
    SCALAR_BAR_RIGHT_MARGIN = 0.012
    SCALAR_BAR_X = 1.0 - SCALAR_BAR_WIDTH - SCALAR_BAR_RIGHT_MARGIN

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer_closed = False
        self._show_bc_overlay = True
        self._show_bc_labels = True
        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # Active theme detection
        try:
            from pylcss.user_interface.common.theme_manager import current_theme
            active_theme = current_theme()
        except Exception:
            active_theme = "dark"
        self._light_mode = str(active_theme).strip().lower() == "light"

        # --- View Orientation Toolbar ---
        self._build_view_toolbar()

        # --- Picking toolbar (hidden by default) ---
        self._picking_toolbar = QtWidgets.QWidget(self)
        self._picking_toolbar.setObjectName("picking_toolbar")
        self._picking_toolbar.setStyleSheet(
            "#picking_toolbar {"
            "  background: rgba(40, 42, 46, 220);"
            "  border-bottom: 2px solid #d29922;"
            "}"
        )
        tb_layout = QtWidgets.QHBoxLayout(self._picking_toolbar)
        tb_layout.setContentsMargins(12, 6, 12, 6)

        self._pick_icon_lbl = QtWidgets.QLabel(
            "Select faces"
        )
        self._pick_icon_lbl.setStyleSheet(
            "color: white; font-weight: bold; font-size: 13px;"
        )
        tb_layout.addWidget(self._pick_icon_lbl)

        tb_layout.addStretch()

        self._pick_count_lbl = QtWidgets.QLabel("0 selected")
        self._pick_count_lbl.setStyleSheet(
            "color: #aad4ff; font-size: 12px; margin-right: 16px;"
        )
        tb_layout.addWidget(self._pick_count_lbl)

        self._pick_hint_lbl = QtWidgets.QLabel()
        self._pick_hint_lbl.setStyleSheet(
            "color: #aad4ff; font-size: 11px; margin-right: 16px;"
        )
        tb_layout.addWidget(self._pick_hint_lbl)

        self._btn_pick_done = QtWidgets.QPushButton("Done")
        self._btn_pick_done.setStyleSheet(
            "QPushButton { background: #27ae60; color: white; border-radius: 4px;"
            "  padding: 4px 14px; font-weight: bold; font-size: 13px; }"
            "QPushButton:hover { background: #2ecc71; }"
        )
        self._btn_pick_done.clicked.connect(self._on_pick_done)
        tb_layout.addWidget(self._btn_pick_done)

        self._btn_pick_cancel = QtWidgets.QPushButton("Cancel")
        self._btn_pick_cancel.setStyleSheet(
            "QPushButton { background: #c0392b; color: white; border-radius: 4px;"
            "  padding: 4px 14px; font-weight: bold; font-size: 13px; }"
            "QPushButton:hover { background: #e74c3c; }"
        )
        self._btn_pick_cancel.clicked.connect(self._on_pick_cancel)
        tb_layout.addWidget(self._btn_pick_cancel)
        self._stop_placement = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self._stop_placement.setEnabled(False)
        self._stop_placement.activated.connect(self._on_pick_cancel)

        self._picking_toolbar.hide()
        self.main_layout.addWidget(self._picking_toolbar)

        # VTK Widget
        self.vtkWidget = VTKRenderWidget(self)
        self.vtkWidget.left_clicked.connect(self._on_viewport_click)
        self.main_layout.addWidget(self.vtkWidget)

        # Renderer
        self.renderer = vtk.vtkRenderer()
        if self._light_mode:
            self.renderer.SetBackground(0.855, 0.88, 0.925)
        else:
            self.renderer.SetBackground(0.2, 0.2, 0.2)  # Dark Gray Background
        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOff()
        camera.SetPosition(1.0, -1.0, 1.0)
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()

        # Scalar Bar (Legend)
        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetOrientationToVertical()
        self.scalar_bar.SetWidth(self.SCALAR_BAR_WIDTH)
        self.scalar_bar.SetHeight(0.6)
        # Anchor the entire legend box to the right viewport border. Labels are
        # laid out inside this box, so the model keeps almost all of the canvas.
        self.scalar_bar.SetPosition(self.SCALAR_BAR_X, 0.2)
        self.scalar_bar.VisibilityOff()
        self._style_scalar_bar()
        self.renderer.AddActor(self.scalar_bar)

        render_window = self.vtkWidget.GetRenderWindow()
        render_window.SetNumberOfLayers(2)
        self.renderer.SetLayer(0)
        render_window.AddRenderer(self.renderer)

        # A transparent foreground renderer shares the model camera. Surface
        # fills stay in the main renderer and remain depth-correct; semantic
        # glyphs, outlines and labels use this foreground layer so a support,
        # load arrow, or wall annotation cannot disappear behind the result.
        self.bc_renderer = vtk.vtkRenderer()
        self.bc_renderer.SetLayer(1)
        self.bc_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.bc_renderer.InteractiveOff()
        self.bc_renderer.PreserveColorBufferOn()
        self.bc_renderer.PreserveDepthBufferOff()
        render_window.AddRenderer(self.bc_renderer)
        self.interactor = render_window.GetInteractor()

        # Initialize sophisticated View Axes
        axes = vtk.vtkAxesActor()
        self.orientation_axes = axes
        axes.SetTotalLength(1.0, 1.0, 1.0)
        axes.SetShaftTypeToCylinder()
        axes.SetCylinderRadius(0.02)
        axes.SetConeRadius(0.08)

        # Style the labels
        caption_color = (0.12, 0.14, 0.17) if self._light_mode else (1, 1, 1)
        for txt in [
            axes.GetXAxisCaptionActor2D(),
            axes.GetYAxisCaptionActor2D(),
            axes.GetZAxisCaptionActor2D(),
        ]:
            txt.GetCaptionTextProperty().SetColor(*caption_color)
            txt.GetCaptionTextProperty().SetFontFamilyToArial()
            txt.GetCaptionTextProperty().BoldOn()
            txt.GetCaptionTextProperty().ItalicOff()
            txt.GetCaptionTextProperty().ShadowOff()
            txt.GetCaptionTextProperty().SetFontSize(24)
            txt.SetWidth(0.1)

        self.marker_widget = vtk.vtkOrientationMarkerWidget()
        self.marker_widget.SetOrientationMarker(axes)
        self.marker_widget.SetInteractor(self.interactor)
        self.marker_widget.SetViewport(0.0, 0.0, 0.2, 0.2)

        # Initialize Grid state
        self._grid_actor = None
        self._axes_actor = None
        self._axis_label_actors = []

        # State
        self.current_actor = None
        self.actors = []  # List of all active actors

        # --- Picking State ---
        self.face_placement_active = False
        self._picking_mode = False
        self._multi_select = True
        self._picked_face_indices = []  # list of int (OCC face indices)
        self._picked_occ_faces = []  # list of OCC face objects
        self._highlight_actors = []  # VTK actors for selected face highlights
        self._face_map = {}  # vtk_cell_id -> occ_face_index
        self._all_occ_faces = []  # list of OCC face objects (from last render_shape)
        self._face_polydata_list = []  # per-face vtkPolyData for highlighting
        self._pickable_surface_dataset = None

        # --- Edge Display State ---
        # Shaded-with-edges is the default display style in every commercial
        # CAD/CAE package, so the viewer opens that way too.
        self._show_edges = True
        self._fea_result_display = False
        self._setup_display = (True, True)
        self._fea_display = (False, False)
        self._edge_actor = None  # wireframe line actor (OCC edges)
        self._show_undeformed = False
        self._undeformed_actor = None
        self._hidden_result_parts = set()
        self._last_simulation_visible_cells = None
        self._section_enabled = False
        self._section_plane = vtk.vtkPlane()
        # Live section-clip pipeline. The unclipped dataset and its bounds are
        # cached so the actor can be restored, and so the slider keeps mapping
        # to the whole model rather than to whatever is left after the cut.
        self._section_actor = None
        self._section_mapper = None
        self._section_source = None
        self._section_clipper = None
        self._section_bounds = None
        # A surface actor extracted from a volume mesh registers that volume
        # here. Clipping the skin can only ever expose the far side of a shell,
        # so the section prefers the volume whenever one is available.
        self._section_volume_actor = None
        self._section_volume_source = None
        self._section_surface_actor = None
        self._section_surface_source = None
        self._last_simulation_mesh = None
        self._last_result_data = None
        self._active_result_mode = None
        self._updating_field_selector = False
        # Results use a continuous colour ramp by default.  Discrete bands are
        # still supported internally for exported/specialist views, but they
        # are not exposed as a raw numeric control in the primary toolbar.
        self._contour_bands = None
        # Upper end of the von Mises colour scale: "Auto", a preset, or MPa.
        self._stress_scale_choice = "Auto"
        self._show_extrema = False
        self._result_extrema_cache = []
        self._result_extrema_actors = []

        # --- Edge Picking State ---
        self._edge_picking_mode = False
        self._picked_edge_indices = []  # list of int (OCC edge indices)
        self._picked_occ_edges = []  # list of OCC edge objects
        self._edge_highlight_actors = []  # VTK actors for selected edge highlights
        self._all_occ_edges = []  # list of OCC edge objects (from last render_shape)
        self._edge_pd_list = []  # per-edge vtkPolyData for highlighting
        self._edge_cell_map = {}  # vtk_cell_id -> occ_edge_index (picking actor)

        # --- Vertex Picking State ---
        self._vertex_picking_mode = False
        self._picked_vertex_indices = []
        self._picked_occ_vertices = []
        self._vertex_highlight_actors = []
        self._all_occ_vertices = []
        self._vertex_actor = None

        # --- BC Overlay State ---
        self._bc_overlay_actors = []  # dedicated list for load/support overlay actors
        self._cached_bc_data = None  # (constraint_faces, load_faces, load_vectors) – replayed after sim render

        # --- Crash Playback State ---
        self._crash_frames = []  # list of frame dicts
        self._crash_base_data = None  # original crash result (mesh, viz_mode, etc.)
        self._crash_frame_idx = 0  # current frame index
        self._crash_playing = False
        self._crash_scalar_range = (0.0, 1.0)  # global min/max for stable colourmap
        self._crash_timer = QtCore.QTimer(self)
        self._crash_timer.timeout.connect(self._on_crash_timer)
        # Rigid impact wall/barrier overlay (from the crash result's 'wall' meta).
        self._crash_wall_actor = None
        self._crash_wall_outline_actor = None
        self._crash_wall_label_actor = None
        self._crash_weld_actor = None
        self._crash_wall_info = None

        # Crash panel (hidden until crash results arrive)
        self._crash_panel = self._build_crash_panel()
        self._crash_panel.hide()
        self.main_layout.addWidget(self._crash_panel)

        # Observers can be installed before initialization. OpenGL starts at
        # the first paint, once Qt has finished placing the native window.
        self._init_interaction()
        self._install_cad_interactor_style()
        self._init_render_quality()

        # The navigation cube replaces the VTK axes orientation marker. VTK
        # draws it in a layer above the condition symbols.
        self.marker_widget.SetEnabled(0)
        self._nav_cube = NavCubeWidget(self, self.vtkWidget, self.renderer)
        self._nav_cube.view_requested.connect(self._set_camera_view)
        self._nav_cube.roll_requested.connect(self._roll_camera)
        self._nav_cube.update_rotation(self.renderer.GetActiveCamera())

        self.ensure_navigation_cube_visible()
        self._render_observer_id = self.vtkWidget.GetRenderWindow().AddObserver(
            "EndEvent", lambda o, e: self._on_vtk_render()
        )
        self.apply_theme(active_theme)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def _request_render(self):
        if not self._viewer_closed:
            self.vtkWidget.request_render()

    @QtCore.Slot()
    def shutdown(self):
        """Stop viewer callbacks before Qt destroys the native render window."""
        if self._viewer_closed:
            return
        self._viewer_closed = True
        from pylcss.user_interface.background_shutdown import stop_widget_workers

        stop_widget_workers(self)
        self._crash_playing = False
        self._camera_anim_state = None
        self._hover_enabled = False
        self._hover_pending = None
        for timer in self.findChildren(QtCore.QTimer):
            timer.stop()
        self.vtkWidget.GetRenderWindow().RemoveObserver(self._render_observer_id)
        self.vtkWidget.Finalize()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)

    def event(self, event):
        if event.type() == QtCore.QEvent.Type.ParentAboutToChange:
            widget = self.__dict__.get("vtkWidget")
            if widget is not None:
                widget.release_context()
        elif event.type() == QtCore.QEvent.Type.DeferredDelete:
            if "vtkWidget" in self.__dict__:
                self.shutdown()
        return super().event(event)

    # ------------------------------------------------------------------
    # view toolbar
    # ------------------------------------------------------------------
    @staticmethod
    def _toolbar_icon(name, color="#d6dae1"):
        """qtawesome icon, or a blank one when the package is unavailable.

        qtawesome is an optional dependency here, exactly as in the Design
        Studio toolbar; the actions keep their text and tooltips either way.
        """
        try:
            import qtawesome as qta

            return qta.icon(name, color=color)
        except Exception:
            logging.getLogger(__name__).debug(
                "Icon theme unavailable.", exc_info=True
            )
            return QtGui.QIcon()

    @staticmethod
    def _view_toolbar_stylesheet(light):
        """Toolbar chrome for the active theme."""
        if light:
            return """
            #view_toolbar {
                background: rgba(244, 246, 249, 230);
                border: 0; border-bottom: 1px solid rgba(0,0,0,34);
                spacing: 2px; padding: 3px 6px;
            }
            #view_toolbar QToolButton {
                padding: 4px 6px; border-radius: 4px; color: #2b313a;
            }
            #view_toolbar QToolButton:hover { background: rgba(0,0,0,20); }
            #view_toolbar QToolButton:checked {
                background: rgba(32, 126, 168, 200); color: #ffffff;
            }
            #view_toolbar QToolBar::separator {
                background: rgba(0,0,0,38); width: 1px; margin: 5px 5px;
            }
            #view_toolbar QLabel { color: #4a5361; padding-left: 6px; }
            """
        return """
            #view_toolbar {
                background: rgba(30, 32, 36, 200);
                border: 0; border-bottom: 1px solid rgba(255,255,255,26);
                spacing: 2px; padding: 3px 6px;
            }
            #view_toolbar QToolButton {
                padding: 4px 6px; border-radius: 4px; color: #d6dae1;
            }
            #view_toolbar QToolButton:hover { background: rgba(255,255,255,22); }
            #view_toolbar QToolButton:checked {
                background: rgba(32, 126, 168, 210); color: #ffffff;
            }
            #view_toolbar QToolBar::separator {
                background: rgba(255,255,255,30); width: 1px; margin: 5px 5px;
            }
            #view_toolbar QLabel { color: #aeb7c2; padding-left: 6px; }
            """

    def _restyle_toolbar_icons(self, light):
        """Recolour the toolbar glyphs for the active theme."""
        color = "#2b313a" if light else "#d6dae1"
        for button, icon_name in getattr(self, "_toolbar_icon_names", ()):
            try:
                button.setIcon(self._toolbar_icon(icon_name, color))
            except Exception:
                logging.getLogger(__name__).debug(
                    "Optional UI operation failed.", exc_info=True
                )

    def _add_toolbar_widget(self, widget):
        """Add a widget to the view toolbar and remember its owning action.

        A widget inside a QToolBar is wrapped in a QAction; hiding the widget
        alone leaves the wrapper behind and the toolbar keeps its gap, so the
        action is what visibility has to be driven through.
        """
        action = self._view_toolbar.addWidget(widget)
        self._toolbar_actions[widget] = action
        return action

    def _set_toolbar_widget_visible(self, widget, visible):
        action = self._toolbar_actions.get(widget)
        if action is not None:
            action.setVisible(bool(visible))
        widget.setVisible(bool(visible))

    def _build_view_toolbar(self):
        """Icon toolbar grouped the way CAD/CAE packages group these commands.

        Replaces the previous row of text push-buttons: labelled buttons for
        display toggles are the clearest visual difference from commercial
        software, and the grouping (view / display / result) is what makes a
        dense toolbar readable.
        """
        self._toolbar_actions = {}

        self._view_toolbar = QtWidgets.QToolBar(self)
        self._view_toolbar.setObjectName("view_toolbar")
        self._view_toolbar.setMovable(False)
        self._view_toolbar.setIconSize(QtCore.QSize(16, 16))
        self._view_toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
        self._view_toolbar.setStyleSheet(
            self._view_toolbar_stylesheet(getattr(self, "_light_mode", False))
        )

        # ── View ────────────────────────────────────────────────────────
        self._btn_fit = QtWidgets.QToolButton()
        self._btn_fit.setIcon(self._toolbar_icon("fa5s.expand"))
        self._btn_fit.setText("Fit")
        self._btn_fit.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._btn_fit.setToolTip("Fit all visible geometry in the 3-D view (F)")
        self._btn_fit.clicked.connect(self._fit_visible_geometry)
        self._add_toolbar_widget(self._btn_fit)
        self._fit_shortcut = QtGui.QShortcut(QtGui.QKeySequence("F"), self)
        self._fit_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._fit_shortcut.activated.connect(self._on_fit_shortcut)

        self._view_toolbar.addSeparator()

        # ── Display ─────────────────────────────────────────────────────
        self._btn_edges = QtWidgets.QToolButton()
        self._btn_edges.setIcon(self._toolbar_icon("fa5s.border-all"))
        self._btn_edges.setText("Edges")
        self._btn_edges.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._btn_edges.setCheckable(True)
        self._btn_edges.setChecked(True)
        self._btn_edges.setToolTip(
            "Show or hide CAD feature edges and analysis element edges."
        )
        self._btn_edges.toggled.connect(self._toggle_edges)
        self._add_toolbar_widget(self._btn_edges)

        self._btn_bc_overlay = QtWidgets.QToolButton()
        self._btn_bc_overlay.setIcon(self._toolbar_icon("fa5s.anchor"))
        self._btn_bc_overlay.setText("BCs")
        self._btn_bc_overlay.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._btn_bc_overlay.setCheckable(True)
        self._btn_bc_overlay.setChecked(True)
        self._btn_bc_overlay.setToolTip(
            "Show or hide the whole boundary-condition overlay: supports, "
            "loads, highlighted regions, rigid walls, text, and the legend. "
            "Display only — the conditions sent to the solver are unchanged."
        )
        self._btn_bc_overlay.toggled.connect(self._toggle_bc_overlay)
        self._add_toolbar_widget(self._btn_bc_overlay)

        self._btn_bc_labels = QtWidgets.QToolButton()
        self._btn_bc_labels.setIcon(self._toolbar_icon("fa5s.tags"))
        self._btn_bc_labels.setCheckable(True)
        self._btn_bc_labels.setChecked(True)
        self._btn_bc_labels.setToolTip(
            "Show or hide condition text only. Supports, arrows, highlighted "
            "regions, walls, and the condition legend remain visible."
        )
        self._btn_bc_labels.toggled.connect(self._toggle_bc_labels)
        self._add_toolbar_widget(self._btn_bc_labels)

        self._btn_section = QtWidgets.QToolButton()
        self._btn_section.setIcon(self._toolbar_icon("fa5s.cut"))
        self._btn_section.setCheckable(True)
        self._btn_section.setToolTip(
            "Clip the active CAD or result actor with an interactive X, Y, or "
            "Z section plane. This is display-only and does not change results."
        )
        self._btn_section.toggled.connect(self._toggle_section_cut)
        self._add_toolbar_widget(self._btn_section)

        self._section_axis = QtWidgets.QComboBox()
        self._section_axis.addItems(["X", "Y", "Z"])
        self._section_axis.setMaximumWidth(48)
        self._section_axis.setToolTip("Section-plane normal")
        self._section_axis.currentTextChanged.connect(self._update_section_cut)
        self._add_toolbar_widget(self._section_axis)
        self._set_toolbar_widget_visible(self._section_axis, False)

        self._section_timer = QtCore.QTimer(self)
        self._section_timer.setSingleShot(True)
        self._section_timer.setInterval(33)
        self._section_timer.timeout.connect(self._update_section_cut)

        self._section_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._section_slider.setRange(0, 100)
        self._section_slider.setValue(50)
        self._section_slider.setMaximumWidth(110)
        self._section_slider.setToolTip(
            "Move the section plane through the active actor."
        )
        self._section_slider.sliderPressed.connect(self._on_section_slider_pressed)
        self._section_slider.sliderReleased.connect(self._on_section_slider_released)
        self._section_slider.valueChanged.connect(self._on_section_slider_changed)
        self._add_toolbar_widget(self._section_slider)
        self._set_toolbar_widget_visible(self._section_slider, False)

        self._view_toolbar.addSeparator()

        # ── Result post-processing ──────────────────────────────────────
        self._btn_extrema = QtWidgets.QToolButton()
        self._btn_extrema.setIcon(self._toolbar_icon("fa5s.crosshairs"))
        self._btn_extrema.setCheckable(True)
        self._btn_extrema.setToolTip(
            "Mark where the shown result field is smallest and largest. "
            "The markers follow the animation frame when one plays."
        )
        self._btn_extrema.toggled.connect(self._toggle_result_extrema)
        self._add_toolbar_widget(self._btn_extrema)

        self._btn_undeformed = QtWidgets.QToolButton()
        self._btn_undeformed.setIcon(self._toolbar_icon("fa5s.clone"))
        self._btn_undeformed.setCheckable(True)
        self._btn_undeformed.setToolTip(
            "Superimpose the undeformed analysis mesh as a neutral wireframe."
        )
        self._btn_undeformed.toggled.connect(self._toggle_undeformed_overlay)
        self._add_toolbar_widget(self._btn_undeformed)

        self._btn_animate = QtWidgets.QToolButton()
        self._btn_animate.setIcon(self._toolbar_icon("fa5s.play"))
        self._btn_animate.setCheckable(True)
        self._btn_animate.setToolTip(
            "Animate the deformed shape: a mode shape swings between its two "
            "extremes, a static result grows from no load to the full load."
        )
        self._btn_animate.toggled.connect(self.set_result_animation)
        self._add_toolbar_widget(self._btn_animate)
        self._set_toolbar_widget_visible(self._btn_animate, False)
        self._result_anim = None
        self._animation_timer = QtCore.QTimer(self)
        self._animation_timer.setInterval(33)
        self._animation_timer.timeout.connect(self._step_result_animation)

        # Result field switching is managed via the node property inspector.
        self._field_label = QtWidgets.QLabel("Field")
        self._field_combo = QtWidgets.QComboBox()
        self._field_combo.currentTextChanged.connect(self._switch_result_field)

        # Deformation scale is a post-processing setting, not an analysis
        # input.  It re-renders the cached result and never touches the graph.
        self._scale_label = QtWidgets.QLabel("Deform")
        self._add_toolbar_widget(self._scale_label)
        self._set_toolbar_widget_visible(self._scale_label, False)
        self._scale_combo = QtWidgets.QComboBox()
        self._scale_combo.setToolTip(
            "Multiplier used to display the deformed shape. Auto shows the "
            "chosen multiplier. True (1x) shows actual displacement in a static study."
        )
        self._scale_combo.addItems(
            ["Auto", "True (1x)", "2x", "5x", "10x", "25x", "50x", "100x", "200x"]
        )
        self._scale_combo.setMinimumContentsLength(12)
        self._scale_combo.setMaximumWidth(180)
        self._scale_combo.currentTextChanged.connect(self._switch_deformation_scale)
        self._add_toolbar_widget(self._scale_combo)
        self._set_toolbar_widget_visible(self._scale_combo, False)

        # The stress colour scale is also display-only. It is editable so an
        # upper limit in MPa can be typed next to the percentile presets.
        self._stress_scale_label = QtWidgets.QLabel("Stress")
        self._add_toolbar_widget(self._stress_scale_label)
        self._set_toolbar_widget_visible(self._stress_scale_label, False)
        self._stress_scale_combo = QtWidgets.QComboBox()
        self._stress_scale_combo.setToolTip(
            "Upper end of the stress colour scale. Auto clips isolated peaks; "
            "Peak shows the full range; P99.5, P99 and P95 clip to that "
            "percentile of the nodal values. Type a number to set the limit in "
            "MPa. Result tables and the Min / Max markers keep the true peak."
        )
        self._stress_scale_combo.setEditable(True)
        self._stress_scale_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self._stress_scale_combo.addItems(["Auto", "Peak", "P99.5", "P99", "P95"])
        self._stress_scale_combo.setMinimumContentsLength(8)
        self._stress_scale_combo.setMaximumWidth(120)
        self._stress_scale_combo.activated.connect(
            lambda _index: self._switch_stress_scale(self._stress_scale_combo.currentText())
        )
        self._stress_scale_combo.lineEdit().editingFinished.connect(
            lambda: self._switch_stress_scale(self._stress_scale_combo.currentText())
        )
        self._add_toolbar_widget(self._stress_scale_combo)
        self._set_toolbar_widget_visible(self._stress_scale_combo, False)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred
        )
        self._view_toolbar.addWidget(spacer)

        # Recoloured on theme change — qtawesome bakes the colour into the
        # pixmap, so the icons have to be rebuilt rather than restyled.
        self._toolbar_icon_names = (
            (self._btn_fit, "fa5s.expand"),
            (self._btn_edges, "fa5s.border-all"),
            (self._btn_bc_overlay, "fa5s.anchor"),
            (self._btn_bc_labels, "fa5s.tags"),
            (self._btn_section, "fa5s.cut"),
            (self._btn_extrema, "fa5s.crosshairs"),
            (self._btn_undeformed, "fa5s.clone"),
            (self._btn_animate, "fa5s.play"),
        )

        self._btn_pick_faces = None

        # NOTE: the "Grid" reference-grid toggle was removed from the toolbar —
        # it confused more than it helped.  _toggle_grid / _build_grid_actors
        # remain available for programmatic use but are no longer surfaced.

        self.main_layout.addWidget(self._view_toolbar)

    def _iter_bc_overlay_actors(self):
        """Yield every prop the condition overlay owns, each one once.

        Constraint glyphs and the rigid wall are added to the generic actor
        lists rather than to ``_bc_overlay_actors``, so tag-based collection is
        what keeps the display switches from missing part of the overlay.
        """
        seen = set()
        candidates = list(getattr(self, "_bc_overlay_actors", []))
        candidates.extend(
            actor
            for actor in getattr(self, "actors", [])
            if getattr(actor, "_bc_overlay", False)
            or getattr(actor, "_bc_kind", None)
            or getattr(actor, "_bc_result_fallback", False)
            or getattr(actor, "_bc_text_label", False)
        )
        candidates.extend(
            getattr(self, name, None)
            for name in (
                "_crash_wall_actor",
                "_crash_wall_outline_actor",
                "_crash_wall_label_actor",
                "_crash_weld_actor",
            )
        )
        for actor in candidates:
            if actor is None or id(actor) in seen:
                continue
            seen.add(id(actor))
            yield actor

    def _bc_text_visible(self):
        """True when condition text passes both display switches."""
        return bool(getattr(self, "_show_bc_overlay", True)) and bool(
            getattr(self, "_show_bc_labels", True)
        )

    def _apply_bc_visibility(self, render=True):
        """Apply the overlay switch and its text sub-switch to every prop.

        Overlays are rebuilt on every graph selection and every result render,
        so the switches are re-applied there instead of being stored per actor.
        """
        show_overlay = bool(getattr(self, "_show_bc_overlay", True))
        show_text = self._bc_text_visible()
        for actor in self._iter_bc_overlay_actors():
            is_text = getattr(actor, "_bc_text_label", False)
            actor.SetVisibility(1 if (show_text if is_text else show_overlay) else 0)
        if not render:
            return
        try:
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )

    def _toggle_bc_overlay(self, visible):
        """Toggle the whole condition overlay without changing the model."""
        self._show_bc_overlay = bool(visible)
        # The text switch only has meaning while the overlay is drawn.
        button = getattr(self, "_btn_bc_labels", None)
        if button is not None:
            button.setEnabled(self._show_bc_overlay)
        self._apply_bc_visibility()

    def _toggle_bc_labels(self, visible):
        """Toggle condition billboards without changing engineering geometry."""
        self._show_bc_labels = bool(visible)
        self._apply_bc_visibility()

    def _toggle_edges(self, visible):
        """Toggle CAD feature and result-mesh edges without re-solving.

        The two cases need different sources.  On an analysis mesh the cell
        edges *are* the element edges, so the property flag is right.  On a
        CAD solid the cells are tessellation triangles — drawing them covers
        every planar face in a fan of meaningless lines — so the B-rep edge
        actor built by ``_build_edge_actor`` is the only correct source.
        """
        self._show_edges = bool(visible)
        actor = self.current_actor
        if actor is not None:
            is_tessellated_cad = getattr(actor, "_pylcss_material", None) == "cad"
            try:
                actor.GetProperty().SetEdgeVisibility(
                    1 if (self._show_edges and not is_tessellated_cad) else 0
                )
            except Exception:
                logging.getLogger(__name__).debug(
                    "Could not toggle result edges.", exc_info=True
                )
        if self._edge_actor is not None:
            self._edge_actor.SetVisibility(1 if self._show_edges else 0)
        try:
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )

    def _fit_visible_geometry(self):
        """Reset the active camera to all visible engineering actors."""
        try:
            camera = self.renderer.GetActiveCamera()
            reserve_legend = self._fea_result_display and self.scalar_bar.GetVisibility()
            camera.SetWindowCenter(0.13 if reserve_legend else 0.0, 0.0)
            self.renderer.ResetCamera()
            if reserve_legend:
                if camera.GetParallelProjection():
                    camera.SetParallelScale(camera.GetParallelScale() * 1.18)
                else:
                    camera.Dolly(1.0 / 1.18)
                self.renderer.ResetCameraClippingRange()
            self._update_scene_scale()
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )

    def set_fea_result_display(self, enabled):
        """Restore the edge and boundary overlay preferences for this view."""
        enabled = bool(enabled)
        if enabled == self._fea_result_display:
            return
        current = (self._btn_edges.isChecked(), self._btn_bc_overlay.isChecked())
        if enabled:
            self._setup_display = current
            edges, boundaries = self._fea_display
        else:
            self._fea_display = current
            edges, boundaries = self._setup_display
            self.renderer.GetActiveCamera().SetWindowCenter(0.0, 0.0)
            self._configure_result_fields(None)
        self._fea_result_display = enabled
        self._btn_edges.setChecked(edges)
        self._btn_bc_overlay.setChecked(boundaries)

    def _configure_result_fields(self, data):
        """Expose post-processing fields that are already cached in a result."""
        if not isinstance(data, dict) or data.get("type") in {
            "crash_frame",
        }:
            self._set_toolbar_widget_visible(self._field_label, False)
            self._set_toolbar_widget_visible(self._field_combo, False)
            if not isinstance(data, dict):
                self._last_result_data = None
                self._set_toolbar_widget_visible(self._scale_label, False)
                self._set_toolbar_widget_visible(self._scale_combo, False)
                self._show_stress_scale(False)
                self.set_result_animation(False)
                self._set_toolbar_widget_visible(self._btn_animate, False)
            return

        from .result_fields import (
            available_result_fields, result_deformation_scale, result_field_name, topopt_view_mode,
        )
        self._last_result_data = dict(data)
        fields = available_result_fields(data)
        if fields == ["Default View"]:
            fields = []
        if not fields:
            self._set_toolbar_widget_visible(self._field_label, False)
            self._set_toolbar_widget_visible(self._field_combo, False)
            self._set_toolbar_widget_visible(self._scale_label, False)
            self._set_toolbar_widget_visible(self._scale_combo, False)
            self._show_stress_scale(False)
            self.set_result_animation(False)
            self._set_toolbar_widget_visible(self._btn_animate, False)
            return

        self._last_result_data = dict(data)
        current = result_field_name(data, str(data.get("visualization_mode") or fields[0]))
        if data.get("type") == "topopt_voxel":
            current = topopt_view_mode(data, current)
            if "density" in current.lower() or "voxel" in current.lower():
                current = "Density"
        if current not in fields:
            current = fields[0]
        self._updating_field_selector = True
        try:
            self._field_combo.clear()
            self._field_combo.addItems(fields)
            self._field_combo.setCurrentText(current)
        finally:
            self._updating_field_selector = False
        # Field visualization mode is managed directly in the property inspector.
        self._set_toolbar_widget_visible(self._field_label, False)
        self._set_toolbar_widget_visible(self._field_combo, False)

        # Deformation scale is meaningful only when the result carries a
        # displacement field.
        has_displacement = data.get("displacement") is not None and not data.get("is_envelope")
        self._set_toolbar_widget_visible(self._scale_label, has_displacement)
        self._set_toolbar_widget_visible(self._scale_combo, has_displacement)
        self._show_stress_scale(
            data.get("type") in {"fea", "external_solver"}
            and data.get("stress") is not None
            and not data.get("is_envelope")
        )
        animated = has_displacement and data.get("type") in {"fea", "external_solver", "modal"}
        self._set_toolbar_widget_visible(self._btn_animate, animated)
        if not animated:
            self.set_result_animation(False)
        if has_displacement and data.get("type") in {"fea", "external_solver", "modal"}:
            scale = result_deformation_scale(data)
            auto = data.get("auto_deformation_scale", 1.0)
            blocker = QtCore.QSignalBlocker(self._scale_combo)
            self._scale_combo.setItemText(0, f"Auto ({float(auto):.3g}×)")
            labels = [self._scale_combo.itemText(i) for i in range(self._scale_combo.count())]
            label = labels[0] if np.isclose(scale, auto) and data.get("_scale_choice", "Auto") == "Auto" else (
                "True (1x)" if scale == 1.0 else f"{scale:g}x"
            )
            if label not in labels:
                self._scale_combo.addItem(label)
            self._scale_combo.setCurrentText(label)
            del blocker
        else:
            blocker = QtCore.QSignalBlocker(self._scale_combo)
            self._scale_combo.setItemText(0, "Auto")
            del blocker

    def _switch_result_field(self, field_name):
        """Re-render one cached result field without solving again."""
        if self._updating_field_selector:
            return
        if getattr(self, "_crash_base_data", None) and getattr(self, "_crash_frames", None):
            self.result_field_changed.emit(str(field_name))
            self._crash_base_data["visualization_mode"] = str(field_name)
            self._crash_scalar_range = self._compute_crash_field_range(str(field_name))
            self._render_crash_frame(self._crash_slider.value())
            return
        if not self._last_result_data:
            return
        # Keep the live node and result summary on the same computed view.
        self.result_field_changed.emit(str(field_name))
        payload = dict(self._last_result_data)
        payload["visualization_mode"] = str(field_name)
        from .result_fields import activate_modal_mode
        activate_modal_mode(payload, field_name)
        self.render_simulation(payload)

    def _switch_deformation_scale(self, choice):
        """Re-render the cached result at a different display exaggeration."""
        if self._updating_field_selector or not self._last_result_data or self._last_result_data.get("is_envelope"):
            return
        text = str(choice).strip()
        if text.startswith("True"):
            scale = 1.0
        elif text.lower().startswith("auto"):
            scale = self._last_result_data.get("auto_deformation_scale") or 1.0
        else:
            try:
                scale = float(text.rstrip("xX"))
            except ValueError:
                return
        payload = dict(self._last_result_data)
        payload["_scale_choice"] = "Auto" if text.lower().startswith("auto") else text
        payload["deformation_scale"] = float(scale)
        payload["disp_scale"] = float(scale)
        if self._crash_base_data and self._crash_frames:
            self._crash_scale.setValue(float(scale))
            return
        # Keep whichever field the user is currently looking at.
        payload["visualization_mode"] = (
            self._active_result_mode
            or payload.get("visualization_mode")
        )
        self.render_simulation(payload)
        if payload.get("type") in {"fea", "external_solver", "modal"}:
            self.deformation_scale_changed.emit(float(scale), payload["_scale_choice"])

    def _show_stress_scale(self, visible):
        self._set_toolbar_widget_visible(self._stress_scale_label, visible)
        self._set_toolbar_widget_visible(self._stress_scale_combo, visible)

    def _switch_stress_scale(self, choice):
        """Re-render the cached result with another upper end of the stress scale."""
        scale = parse_stress_scale(choice)
        combo = self._stress_scale_combo

        def text_of(value):
            return value if isinstance(value, str) else f"{value:g} MPa"

        if scale is None:
            # Restore the last valid choice instead of keeping the typo.
            combo.setCurrentText(text_of(self._stress_scale_choice))
            return
        combo.setCurrentText(text_of(scale))
        if scale == self._stress_scale_choice:
            return
        self._stress_scale_choice = scale
        if self._updating_field_selector or not self._last_result_data:
            return
        payload = dict(self._last_result_data)
        payload["visualization_mode"] = (
            self._active_result_mode or payload.get("visualization_mode")
        )
        self.render_simulation(payload)

    def set_stress_scale(self, choice: str):
        """Set the stress colour scale: Auto, Peak, P99.5, P99, P95, or a limit in MPa."""
        self._switch_stress_scale(choice)

    def _switch_contour_bands(self, choice):
        """Set discrete contour banding and re-render the cached result."""
        text = str(choice).strip()
        self._contour_bands = None if text == "Smooth" else int(text)
        if self._updating_field_selector or not self._last_result_data:
            return
        payload = dict(self._last_result_data)
        payload["visualization_mode"] = (
            self._active_result_mode
            or payload.get("visualization_mode")
        )
        self.render_simulation(payload)

    def _toggle_undeformed_overlay(self, visible):
        """Show or hide the cached undeformed analysis-mesh wireframe."""
        self._show_undeformed = bool(visible)
        if (
            self._show_undeformed
            and self._undeformed_actor is None
            and self._last_simulation_mesh is not None
        ):
            self._render_undeformed_overlay(
                self._last_simulation_mesh,
                visible_cells=getattr(self, "_last_simulation_visible_cells", None),
            )
        if self._undeformed_actor is not None:
            self._undeformed_actor.SetVisibility(
                1 if self._show_undeformed else 0
            )
        try:
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )

    def set_result_field(self, field_name: str):
        """Switch the active 3-D simulation result field in the viewer."""
        self._switch_result_field(field_name)

    def set_deformation_scale(self, choice: str):
        """Set display deformation scale exaggeration (e.g. 'Auto', '1x', '5x')."""
        self._switch_deformation_scale(choice)

    def set_undeformed_overlay(self, visible: bool):
        """Toggle the undeformed wireframe overlay on the deformed result."""
        btn = getattr(self, "_btn_undeformed", None)
        if btn is not None and btn.isChecked() != bool(visible):
            btn.setChecked(bool(visible))
        else:
            self._toggle_undeformed_overlay(visible)

    def set_result_extrema(self, visible: bool):
        """Toggle min/max crosshair tracking markers."""
        btn = getattr(self, "_btn_extrema", None)
        if btn is not None and btn.isChecked() != bool(visible):
            btn.setChecked(bool(visible))
        else:
            self._toggle_result_extrema(visible)

    def set_hidden_result_parts(self, hidden_parts, *, rerender: bool = True):
        """Hide the named parts when rendering multi-part simulation results."""
        new_hidden = {str(name) for name in (hidden_parts or ())}
        if new_hidden == getattr(self, "_hidden_result_parts", set()):
            return
        self._hidden_result_parts = new_hidden
        if not rerender:
            return
        if getattr(self, "_crash_base_data", None) and getattr(self, "_crash_frames", None):
            self._render_crash_frame(self._crash_slider.value())
            return
        if not self._last_result_data:
            return
        payload = dict(self._last_result_data)
        payload["visualization_mode"] = (
            self._active_result_mode
            or payload.get("visualization_mode")
        )
        payload["_reset_camera"] = False
        self.render_simulation(payload)

    def _toggle_section_cut(self, visible):
        """Enable a display-only clipping plane on the active engineering actor."""
        self._section_enabled = bool(visible)
        self._set_toolbar_widget_visible(self._section_axis, self._section_enabled)
        self._set_toolbar_widget_visible(self._section_slider, self._section_enabled)
        self._update_section_cut()

    def _clear_section_clip(self):
        """Put a previously sectioned actor back on its unclipped dataset."""
        mapper = self._section_mapper
        source = self._section_source
        self._section_actor = None
        self._section_mapper = None
        self._section_source = None
        self._section_clipper = None
        self._section_bounds = None
        if mapper is None or source is None:
            return
        try:
            mapper.RemoveAllInputConnections(0)
            mapper.SetInputData(source)
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not restore the unsectioned dataset.", exc_info=True
            )

    def register_section_volume(self, actor, dataset):
        """Record the volume mesh a surface actor was extracted from.

        The result renderers hand the mapper an extracted skin because drawing
        the full volume every frame is wasteful.  The section, however, needs
        the interior back — see ``_arm_section_clip``.
        """
        self._section_volume_actor = actor
        self._section_volume_source = dataset

    def register_section_surface(self, actor, dataset):
        """Keep the oriented, welded boundary before display-normal splitting.

        A recovered lattice can include inward shells bounding pores. Section
        capping needs their original winding and connectivity; display normals
        may duplicate vertices along sharp edges for lighting.
        """
        self._section_surface_actor = actor
        self._section_surface_source = dataset

    def forget_section_state(self):
        """Drop cached section datasets when the actor they belong to goes.

        Teardown removes the actor and its mapper connections itself, so this
        only releases the references — unlike ``_clear_section_clip`` it does
        not try to restore a mapper that is on its way out.
        """
        self._section_actor = None
        self._section_mapper = None
        self._section_source = None
        self._section_clipper = None
        self._section_bounds = None
        self._section_volume_actor = None
        self._section_volume_source = None
        self._section_surface_actor = None
        self._section_surface_source = None

    def _section_input_for(self, actor):
        """Return the original boundary or volume registered for this actor.

        Cutting a skin can only expose the far side of a shell, whereas
        cutting the volume regenerates the elements the plane passes through
        and carries the result field onto the cut face.
        """
        if (
            self._section_surface_actor is actor
            and self._section_surface_source is not None
        ):
            return self._section_surface_source
        if (
            self._section_volume_actor is not actor
            or self._section_volume_source is None
        ):
            return None
        try:
            if self._section_volume_source.GetNumberOfCells() > 0:
                return self._section_volume_source
        except Exception:
            logging.getLogger(__name__).debug(
                "Ignoring an unusable section volume.", exc_info=True
            )
        return None

    def _build_section_pipeline(self, dataset, keep_scalars=False):
        """Return a clip filter for ``dataset``, or None if it cannot be cut.

        Every branch keeps the half-space the plane normal points into, so the
        slider direction is the same whichever one runs.
        """
        if not isinstance(dataset, vtk.vtkPolyData):
            # Volume mesh: the clip regenerates the cut cells and interpolates
            # point data onto them, so the cut face shows the result field.
            clipper = vtk.vtkTableBasedClipDataSet()
            clipper.SetInputData(dataset)
            clipper.SetClipFunction(self._section_plane)
            return clipper
        if dataset.GetNumberOfPolys() == 0:
            # Sketches and wireframes have no faces to cut.
            return None
        if keep_scalars:
            # vtkClipClosedSurface discards point data, which would drop the
            # colour map. Keeping the field beats capping the opening, so cut
            # without a cap here; a surface carrying a rendered field is a
            # fallback path anyway — results normally section as a volume.
            #
            # Decided from the mapper, not from the dataset: an isosurface
            # carries the contour scalars it was built from even when the
            # mapper ignores them, and testing the array alone sent every
            # topology result down this uncapped branch.
            clipper = vtk.vtkClipPolyData()
            clipper.SetInputData(dataset)
            clipper.SetClipFunction(self._section_plane)
            return clipper
        large_lattice = (
            dataset is self._section_surface_source
            and getattr(self, "_section_show_interior", False)
            and dataset.GetNumberOfPolys() > _MAX_CAPPED_LATTICE_SECTION_FACES
        )
        if large_lattice:
            # A lattice already contains the complete pore boundary. Opening
            # the camera-facing skin exposes it without constructing a cap
            # through thousands of pore loops, which can stall the viewer for
            # minutes. Only this display section is open: the original closed
            # manufacturing mesh and the exported STL remain unchanged.
            clipper = vtk.vtkClipPolyData()
            clipper.SetInputData(dataset)
            clipper.SetClipFunction(self._section_plane)
        else:
            # Cap smaller closed surfaces, including multi-loop sections.
            # vtkPolyDataPlaneClipper only caps convex single-loop sections;
            # vtkClipClosedSurface also retains holes through a CAD bracket.
            planes = vtk.vtkPlaneCollection()
            planes.AddItem(self._section_plane)
            clipper = vtk.vtkClipClosedSurface()
            clipper.SetInputData(dataset)
            clipper.SetClippingPlanes(planes)
            clipper.GenerateFacesOn()
            clipper.GenerateOutlineOff()
            clipper.SetScalarModeToNone()
        if dataset is self._section_surface_source:
            # Compute lighting only after cutting the welded boundary. Auto
            # orientation treats every cavity shell as an outward solid and
            # fills its opening instead of preserving a pore in the cut face.
            normals = vtk.vtkPolyDataNormals()
            normals.SetInputConnection(clipper.GetOutputPort())
            normals.ConsistencyOn()
            normals.AutoOrientNormalsOff()
            normals.SplittingOn()
            normals.SetFeatureAngle(50.0)
            return normals
        return clipper

    def _arm_section_clip(self, actor):
        """Point the actor's mapper at a real clip of its own dataset.

        A mapper clipping plane only discards fragments at render time, so a
        cut through a closed surface shows nothing but the far side of the
        shell.  Clipping the dataset instead regenerates the cells the plane
        passes through, which is what exposes the element faces inside a
        volume mesh and gives a solid cut face.
        """
        mapper = actor.GetMapper()
        if mapper is None:
            return False
        try:
            mapper.Update()
            # Captured before the swap: this is what the actor goes back to
            # when the section is switched off, and it is the displayed
            # surface even when the cut itself runs on the volume.
            displayed = mapper.GetInput()
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not read the dataset to section.", exc_info=True
            )
            return False
        if displayed is None:
            return False
        dataset = self._section_input_for(actor) or displayed
        bounds = dataset.GetBounds()
        if bounds is None or len(bounds) != 6 or bounds[0] > bounds[1]:
            return False
        try:
            keep_scalars = bool(
                mapper.GetScalarVisibility()
                and dataset.GetPointData().GetScalars() is not None
            )
        except Exception:
            keep_scalars = False
        try:
            tail = self._build_section_pipeline(dataset, keep_scalars)
            if tail is None:
                return False
            mapper.SetInputConnection(tail.GetOutputPort())
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not build the section clip pipeline.", exc_info=True
            )
            return False
        self._section_actor = actor
        self._section_mapper = mapper
        self._section_source = displayed
        self._section_clipper = tail
        self._section_bounds = tuple(bounds)
        return True

    def _on_fit_shortcut(self):
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(focused, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox)):
            return
        self._fit_visible_geometry()

    def _on_section_slider_pressed(self):
        if hasattr(self, "_on_interaction_start"):
            self._on_interaction_start()

    def _on_section_slider_released(self):
        if hasattr(self, "_section_timer"):
            self._section_timer.stop()
        self._update_section_cut()
        if hasattr(self, "_on_interaction_end"):
            self._on_interaction_end()

    def _on_section_slider_changed(self, *_args):
        if self._section_slider.isSliderDown():
            if not self._section_timer.isActive():
                self._section_timer.start()
        else:
            self._section_timer.stop()
            self._update_section_cut()

    def _update_section_cut(self, *_args):
        actor = self.current_actor
        if actor is None or actor.GetMapper() is None:
            return
        try:
            if not self._section_enabled:
                self._clear_section_clip()
                self._request_render()
                return
            if (
                self._section_actor is not actor
                or self._section_mapper is not actor.GetMapper()
            ):
                self._clear_section_clip()
                if not self._arm_section_clip(actor):
                    return
            # Positioned against the unclipped bounds: the actor's own bounds
            # shrink as the cut advances, which would make the slider drift.
            bounds = self._section_bounds
            axis = {"X": 0, "Y": 1, "Z": 2}.get(
                self._section_axis.currentText(),
                0,
            )
            fraction = 0.01 * float(self._section_slider.value())
            origin = [
                0.5 * (bounds[0] + bounds[1]),
                0.5 * (bounds[2] + bounds[3]),
                0.5 * (bounds[4] + bounds[5]),
            ]
            origin[axis] = bounds[2 * axis] + fraction * (
                bounds[2 * axis + 1] - bounds[2 * axis]
            )
            normal = [0.0, 0.0, 0.0]
            normal[axis] = 1.0
            if getattr(self, '_section_show_interior', False):
                camera = self.renderer.GetActiveCamera()
                # Open the camera-facing skin so the lattice core is visible.
                if camera.GetPosition()[axis] > origin[axis]:
                    normal[axis] = -1.0
            # The clip filters observe this plane, so moving it re-executes
            # them on the next render without rebuilding the pipeline.
            self._section_plane.SetOrigin(*origin)
            self._section_plane.SetNormal(*normal)
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not update section plane.", exc_info=True
            )

    def _toggle_result_extrema(self, visible):
        """Show or hide cached extrema markers without re-running the study."""
        self._show_extrema = bool(visible)
        if self._show_extrema and not self._result_extrema_actors:
            self._render_result_extrema()
        for actor in self._result_extrema_actors:
            actor.SetVisibility(1 if self._show_extrema else 0)
        try:
            self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not toggle result extrema.", exc_info=True
            )

    def apply_theme(self, theme):
        """Update the VTK canvas, legends, and orientation overlay."""
        light = str(theme).strip().lower() == "light"
        self._light_mode = light
        text_color = (0.12, 0.14, 0.17) if light else (0.90, 0.92, 0.96)
        self._scalar_text_color = text_color
        self._apply_viewport_background(light)
        try:
            self._view_toolbar.setStyleSheet(self._view_toolbar_stylesheet(light))
            self._restyle_toolbar_icons(light)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )
        try:
            self._nav_cube.set_light_mode(light)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )
        try:
            for caption in (
                self.orientation_axes.GetXAxisCaptionActor2D(),
                self.orientation_axes.GetYAxisCaptionActor2D(),
                self.orientation_axes.GetZAxisCaptionActor2D(),
            ):
                caption.GetCaptionTextProperty().SetColor(*text_color)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )
        try:
            if self._crash_wall_label_actor is not None:
                wall_prop = self._crash_wall_label_actor.GetTextProperty()
                wall_color = np.asarray(BC_PALETTE["impact"], dtype=float)
                if light:
                    wall_color *= 0.56
                wall_prop.SetColor(*wall_color)
                wall_prop.SetBackgroundColor(
                    *(0.95, 0.97, 0.99) if light else (0.04, 0.05, 0.07)
                )
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )
        self._style_scalar_bar()
        try:
            if self._cached_bc_data is not None:
                constraints, faces, vectors = self._cached_bc_data
                self.render_bc_overlays(
                    constraint_faces=constraints or None,
                    load_faces=faces or None,
                    load_vectors=vectors or None,
                )
            else:
                self._request_render()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional UI operation failed.", exc_info=True
            )

    def capture_png_bytes(self, *, light_background: bool = True) -> bytes | None:
        """Capture the current 3-D VTK viewport as PNG bytes for reports.

        Temporarily switches to a print-friendly light background when requested
        and restores the viewer's previous theme before returning.
        """
        vtk_widget = getattr(self, "vtkWidget", None)
        if vtk_widget is None or getattr(vtk_widget, "_closed", False):
            return None
        if not vtk_widget.isVisible() or vtk_widget.width() <= 0 or vtk_widget.height() <= 0:
            return None

        previous_light = bool(getattr(self, "_light_mode", False))
        switched_theme = bool(light_background and not previous_light)
        try:
            if switched_theme:
                self.apply_theme("light")
            if getattr(vtk_widget, "_context_active", False):
                rw = vtk_widget.GetRenderWindow()
                rw.Render()
                for read_front in (False, True):
                    w2i = vtk.vtkWindowToImageFilter()
                    w2i.SetInput(rw)
                    w2i.SetInputBufferTypeToRGB()
                    w2i.SetReadFrontBuffer(1 if read_front else 0)
                    w2i.Modified()
                    w2i.Update()
                    img_data = w2i.GetOutput()
                    if img_data is None:
                        continue
                    dims = img_data.GetDimensions()
                    if dims[0] <= 0 or dims[1] <= 0:
                        continue
                    scalars = img_data.GetPointData().GetScalars()
                    if scalars is None:
                        continue
                    lo, hi = scalars.GetRange()
                    if not read_front and hi <= lo:
                        continue
                    writer = vtk.vtkPNGWriter()
                    writer.SetInputConnection(w2i.GetOutputPort())
                    writer.WriteToMemoryOn()
                    writer.Write()
                    raw = writer.GetResult()
                    if raw is not None and raw.GetNumberOfTuples() > 0:
                        return bytes(memoryview(raw))
            pixmap = vtk_widget.grab()
            if not pixmap.isNull():
                buf = QtCore.QBuffer()
                buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
                if pixmap.save(buf, "PNG"):
                    return bytes(buf.data())
            return None
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not capture 3-D viewport snapshot.", exc_info=True
            )
            return None
        finally:
            if switched_theme:
                self.apply_theme("dark")
