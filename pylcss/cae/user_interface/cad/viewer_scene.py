# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The empty view, and the prescribed regions beside the model."""

from __future__ import annotations

import vtk

from .viewer_quality import CAD_COLOR
from .vtk_mesh import build_surface_polydata, surface_with_normals

__all__ = ["SceneMixin"]

REGION_COLOR = (0.1, 0.8, 0.95)
SPACE_COLOR = (0.62, 0.66, 0.72)
OBSTACLE_COLOR = (0.9, 0.28, 0.2)


class SceneMixin:
    def _init_scene(self):
        self.current_actor = None  # the body, with its edges and points
        self._edge_actor = self._vertex_actor = None
        self.actors = []
        self._pickable_surface_dataset = None
        self._surface_probes = []  # (dataset, time stamp, search tree)
        self._region_actors = []
        self._companion_actors = []
        self._faded_model = None  # (faded body, its opacity)
        self._layers_shown = None  # (non-design layers of a result, their mesh)

    # -- removing what is drawn --------------------------------------------------------
    def clear(self):
        """Empty the view."""
        if self._crash_frames:
            self.stop_crash_playback()
        self.stop_flow()
        self._offer_result_settings(None)
        self._clear_highlight_actors()
        self._clear_edge_highlight_actors()
        self._clear_vertex_highlight_actors()
        self._clear_hover_actor()
        self._picked_occ_vertices = []
        self._picked_vertex_indices = []
        self._clear_bc_overlays()
        self._cached_bc_data = None
        self._clear_crash_scene()
        self._remove_model()
        self._request_render()

    def _remove_model(self):
        """Remove the drawn body with its edges and points and the marks on it."""
        self.render_regions([], render=False)
        self._remove_companions()
        self._clear_undeformed_overlay()
        self._clear_result_extrema()
        self._result_anim = None
        self._forget_flow()
        self.legend.hide()  # whatever is drawn next names its own colors
        self.stop_measuring()
        self._forget_probed_field()
        self.forget_section_state()
        self._surface_probes = []
        for actor in (self.current_actor, self._edge_actor, self._vertex_actor, *self.actors):
            if actor is not None:
                self.renderer.RemoveActor(actor)
        self.current_actor = self._edge_actor = self._vertex_actor = None
        self.actors = []
        self._all_occ_edges = []
        self._edge_pd_list = []
        self._all_occ_vertices = []
        self._face_map = {}
        self._all_occ_faces = []
        self._face_polydata_list = []
        self._pickable_surface_dataset = None
        self._last_simulation_mesh = None
        self._bc_moment = None

    # -- prescribed regions ------------------------------------------------------------
    def render_regions(self, meshes, *, render=True, fade_base=True):
        """Show regions of the model, such as its non-design layers, from their points and triangles.

        A setup fades the model behind them. On a result only their outlines are drawn, so that
        the material and its holes stay visible.
        """
        for actor in self._region_actors:
            self.renderer.RemoveActor(actor)
        self._region_actors = []
        if self._faded_model is not None:
            body, opacity = self._faded_model
            body.GetProperty().SetOpacity(opacity)
        self._faded_model = None
        if meshes and fade_base and self.current_actor is not None:
            look = self.current_actor.GetProperty()
            self._faded_model = (self.current_actor, look.GetOpacity())
            look.SetOpacity(0.22)
        for mesh in meshes:
            self._add_region(*mesh, filled=fade_base)
        if render:
            self._request_render()

    # -- other bodies ----------------------------------------------------------------------
    def tint_model(self, color):
        """Give the drawn CAD body a color, or its usual one with None."""
        self.apply_cad_material(self.current_actor, CAD_COLOR if color is None else color)
        self._request_render()

    def render_companions(self, bodies):
        """Show other bodies beside the model, which cannot be picked, from points, triangles, color and opacity."""
        if not bodies and not self._companion_actors:
            return
        self._remove_companions()
        for behind, (vertices, triangles, color, opacity) in enumerate(bodies, 2):
            surface = build_surface_polydata(vertices, triangles)
            if surface is None:
                continue
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(surface_with_normals(surface, 30.0, outward=False, consistent=False))
            mapper.ScalarVisibilityOff()
            # Where several bodies have a face in the same place, the model wins and then the first body.
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0 * behind, 2.0 * behind)
            self._cut_with_section(mapper)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetOpacity(opacity)
            actor.PickableOff()
            self.renderer.AddActor(actor)
            self._companion_actors.append(actor)
        self._show_drawn_model()
        self._request_render()

    def _remove_companions(self):
        for actor in self._companion_actors:
            self.renderer.RemoveActor(actor)
        self._companion_actors = []

    def _add_region(self, vertices, triangles, color=REGION_COLOR, *, filled):
        surface = build_surface_polydata(vertices, triangles)
        if surface is None:
            return
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface_with_normals(surface, 30.0, outward=False, consistent=False) if filled
                            else _outlines(surface))
        mapper.ScalarVisibilityOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1.0, -1.0)
        self._cut_with_section(mapper)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(0.8 if filled else 1.0)
        actor.GetProperty().SetLineWidth(2.0)
        if self.current_actor is not None:
            actor.SetUserMatrix(self.current_actor.GetMatrix())
            actor.SetVisibility(self.current_actor.GetVisibility())
        actor.PickableOff()
        self.renderer.AddActor(actor)
        self._region_actors.append(actor)


def _outlines(surface):
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(surface)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOn()
    edges.SetFeatureAngle(30.0)
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.ColoringOff()
    edges.Update()
    return edges.GetOutput()
