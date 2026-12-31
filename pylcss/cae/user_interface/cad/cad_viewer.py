# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The 3D viewer; its parts are in the viewer_* modules."""

from __future__ import annotations

import vtk
from PySide6 import QtCore, QtWidgets

from pylcss.user_interface.common.theme_manager import current_theme

from .color_legend import ColorLegend
from .viewer_animation import ResultAnimationMixin
from .viewer_axes import AxesMixin
from .viewer_boundaries import BoundaryOverlayMixin
from .viewer_cad import CadRenderingMixin
from .viewer_camera import CameraMixin
from .viewer_crash import CrashPlaybackMixin
from .viewer_extrema import ResultExtremaMixin
from .viewer_flow import FlowViewMixin
from .viewer_hover import HoverMixin
from .viewer_increments import IncrementPlaybackMixin
from .viewer_legend import LegendMixin
from .viewer_measure import MeasureMixin
from .viewer_mesh_faces import MeshFacesMixin
from .viewer_navigation import NavigationMixin
from .viewer_picking import PickingMixin
from .viewer_picture import PictureMixin
from .viewer_prepared import PreparedDisplayMixin
from .viewer_probe import ProbeMixin
from .viewer_quality import RenderQualityMixin
from .viewer_queries import SceneQueryMixin
from .viewer_result_settings import ResultSettingsMixin
from .viewer_scene import SceneMixin
from .viewer_section import SectionMixin
from .viewer_simulation import SimulationRenderingMixin
from .viewer_tools import ViewerToolsMixin
from .viewer_topology import TopologyRenderingMixin
from .viewer_zoom import ZoomMixin
from .vtk_widget import VTKRenderWidget

__all__ = ["CQ3DViewer"]


class CQ3DViewer(
    ViewerToolsMixin,
    CrashPlaybackMixin,
    FlowViewMixin,
    IncrementPlaybackMixin,
    PickingMixin,
    MeasureMixin,
    ProbeMixin,
    SceneQueryMixin,
    SectionMixin,
    RenderQualityMixin,
    CameraMixin,
    ZoomMixin,
    NavigationMixin,
    HoverMixin,
    SceneMixin,
    LegendMixin,
    CadRenderingMixin,
    MeshFacesMixin,
    BoundaryOverlayMixin,
    TopologyRenderingMixin,
    PreparedDisplayMixin,
    ResultAnimationMixin,
    ResultExtremaMixin,
    AxesMixin,
    ResultSettingsMixin,
    PictureMixin,
    SimulationRenderingMixin,
    QtWidgets.QWidget,
):
    """3D view of CAD parts, meshes and results, drawn with VTK."""

    face_picked = QtCore.Signal(list)
    placement_face_clicked = QtCore.Signal(int)
    edge_picked = QtCore.Signal(list)
    vertex_picked = QtCore.Signal(list)
    picking_cancelled = QtCore.Signal()
    # Indices picked so far, after every click of a picking session.
    pick_selection_changed = QtCore.Signal(list)
    result_field_changed = QtCore.Signal(str)
    crash_time_changed = QtCore.Signal(float)
    probes_changed = QtCore.Signal()
    probe_table_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer_closed = False
        self._light_mode = current_theme() == "light"
        self._show_edges = True
        self._result_display = False
        self._display_switches = {False: (True, True), True: (False, False)}  # edges and symbols of setup and result

        self._init_scene()
        self._init_boundaries()
        self._init_picking()
        self._init_measuring()
        self._init_probing()
        self._init_section()
        self._init_axes()
        self._init_crash_playback()
        self._init_flow_view()
        self._init_result_settings()
        self._init_result_animation()
        self._init_prepared_display()

        self.result_bar = self._build_result_bar()
        self._picking_toolbar = self._build_picking_toolbar()
        self._probe_row = self._build_probe_row()
        self.vtkWidget = VTKRenderWidget(self)
        self.player = self._build_player()
        self._view_toolbar = self._build_view_toolbar()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for row in (self.result_bar, self._picking_toolbar, self._probe_row):
            layout.addWidget(row)
        layout.addWidget(self.vtkWidget, 1)
        layout.addWidget(self.player)
        layout.addWidget(self._view_toolbar)

        self._build_renderers()
        self.legend = ColorLegend(self.vtkWidget, self.bc_renderer)
        # Observers can be installed before OpenGL starts, which is at the first paint.
        self._init_render_quality()
        self._init_camera()
        self._init_zoom()
        self._init_hover()
        self._init_navigation()
        self._nav_cube = self._build_nav_cube()
        self.renderer.AddObserver("StartEvent", lambda *_: self._place_annotations())
        self._render_observer_id = self.vtkWidget.GetRenderWindow().AddObserver(
            "EndEvent", lambda *_: self._viewer_closed or self._on_first_render()
        )
        self.apply_theme(current_theme())
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def _build_renderers(self) -> None:
        """One renderer for the model, and a transparent one in front of it with the same camera.

        Symbols, outlines and labels are in the second one, so that the model never hides them.
        """
        self.renderer = vtk.vtkRenderer()
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(1.0, -1.0, 1.0)
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        self.bc_renderer = vtk.vtkRenderer()
        self.bc_renderer.SetActiveCamera(camera)
        self.bc_renderer.InteractiveOff()
        self.bc_renderer.PreserveColorBufferOn()
        self.bc_renderer.PreserveDepthBufferOff()
        window = self.vtkWidget.GetRenderWindow()
        window.SetNumberOfLayers(2)
        for layer, renderer in enumerate((self.renderer, self.bc_renderer)):
            renderer.SetLayer(layer)
            window.AddRenderer(renderer)

    def _request_render(self):
        if not self._viewer_closed:
            self.vtkWidget.request_render()

    @QtCore.Slot()
    def shutdown(self):
        """Stop all callbacks before Qt deletes the window."""
        if self._viewer_closed:
            return
        self._viewer_closed = True
        from pylcss.user_interface.background_shutdown import stop_widget_workers

        stop_widget_workers(self)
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

    def _toggle_edges(self, visible):
        """Show or hide the edges of the CAD part or of the elements.

        They are lines of their own, except for linear elements, whose faces are drawn as they are.
        """
        self._show_edges = bool(visible)
        if self._edge_actor is not None:
            self._edge_actor.SetVisibility(self._show_edges)
        elif self.current_actor is not None and getattr(self.current_actor, "_pylcss_material", None) != "cad":
            self.current_actor.GetProperty().SetEdgeVisibility(self._show_edges)
        self._request_render()

    def set_fea_result_display(self, enabled):
        """Edges and symbols are switched on and off for the setup and for a result on their own."""
        enabled = bool(enabled)
        if enabled == self._result_display:
            return
        self._display_switches[self._result_display] = self._btn_edges.isChecked(), self._btn_bc_overlay.isChecked()
        if not enabled:
            self._offer_result_settings(None)
        self._result_display = enabled
        edges, symbols = self._display_switches[enabled]
        self._btn_edges.setChecked(edges)
        self._btn_bc_overlay.setChecked(symbols)

    def apply_theme(self, theme):
        """Use the colors of the theme for the background, legend and cube."""
        self._light_mode = light = theme == "light"
        self._scalar_text_color = (0.12, 0.14, 0.17) if light else (0.90, 0.92, 0.96)
        self._apply_viewport_background(light)
        self._nav_cube.set_light_mode(light)
        self._style_crash_scene()
        self.legend.set_light_mode(light)
        if self._cached_bc_data is None:
            self._request_render()
        else:
            supports, faces, vectors = self._cached_bc_data
            self.render_bc_overlays(
                constraint_faces=supports or None, load_faces=faces or None, load_vectors=vectors or None)
