# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw CAD shapes with the faces, edges and vertices that can be picked."""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from ...design_studio.topology_optimization.geometry.cad_tessellation import cad_body, display_mesh_of, edge_points
from .vtk_mesh import build_surface_polydata, face_borders, line_polydata, point_polydata, surface_with_normals

__all__ = ["CadRenderingMixin"]


class CadRenderingMixin:
    def render_shape(self, shape):
        """Draw a CadQuery workplane, shape or assembly."""
        if shape is None:
            return
        self.clear()
        self._draw_shape(shape)

    def _draw_shape(self, shape, *, smooth_across_faces=False, display_mesh=None):
        """Add the shape to the empty view."""
        body, borders, shows_edges = cad_body(shape), None, self._show_edges
        if body.Faces():
            mesh = display_mesh or display_mesh_of(shape)
            self._draw_faces(mesh, body.Faces(), smooth_across_faces)
            borders = face_borders(mesh["vertices"], mesh["faces"])
        else:
            self._draw_curves(shape, body)
            shows_edges = False
        self._add_edges(body.Edges(), shows_edges, borders)
        self._add_vertices(body.Vertices())
        self._show_drawn_model()
        self._refresh_render_quality()

    def _draw_faces(self, mesh, faces, smooth_across_faces):
        surface = build_surface_polydata(mesh["vertices"], mesh["faces"])
        self._all_occ_faces = faces
        for number, (start, end, first, last) in enumerate(mesh["face_ranges"]):
            self._face_polydata_list.append(
                build_surface_polydata(mesh["vertices"][start:end], mesh["faces"][first:last] - start))
            self._face_map.update(dict.fromkeys(range(first, last), number))

        normals = mesh.get("normals")
        if smooth_across_faces and normals is not None and len(normals) == len(mesh["vertices"]):
            # The normals of the CAD surfaces are the same on both sides of a smooth seam. Those from the
            # triangles would show the long triangles of a flat face that ends at a rounded edge.
            surface.GetPointData().SetNormals(numpy_to_vtk(np.asarray(normals, dtype=np.float32), deep=True))
        elif smooth_across_faces:
            # Each CAD face has its own points. Joined for the drawing only, they get one normal along
            # a seam, and the triangles keep their numbers for picking. CAD faces already point outward.
            joined = vtk.vtkCleanPolyData()
            joined.SetInputData(surface)
            joined.SetTolerance(1e-8)
            joined.Update()
            surface = surface_with_normals(joined.GetOutput(), 50.0, outward=False)
        else:
            surface = surface_with_normals(surface, 30.0, outward=False)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        # The faces are drawn a little farther away, or they would cover parts of their edges.
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 2.0)
        self.apply_cad_material(self._add_model(mapper))
        if self._section_enabled:
            self._update_section_cut()

    def _draw_curves(self, shape, body):
        """Draw a sketch or the center line of a beam, which have no faces."""
        wires = getattr(getattr(shape, "ctx", None), "pendingWires", None)
        edges = [edge for wire in wires for edge in wire.Edges()] if wires else body.Edges()
        curves = [edge_points(edge, 30) for edge in edges]
        if not curves:
            return
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(_joined_lines(curves))
        look = self._add_model(mapper).GetProperty()
        look.SetColor(0.0, 0.9, 0.9)
        look.SetLineWidth(2.0)
        is_flat = np.ptp(np.concatenate(curves)[:, 2]) < 1e-6
        if self._view_is_fitted and is_flat:
            camera = self.renderer.GetActiveCamera()
            camera.SetPosition(0, 0, 100)
            camera.SetFocalPoint(0, 0, 0)
            camera.SetViewUp(0, 1, 0)

    def _add_edges(self, edges, visible, borders=None):
        """Add the edges as lines. A click finds an edge along the points in ``_edge_pd_list``.

        The drawn lines are the *borders* of the triangles, if there are any. Other points of an edge can
        lie below the triangles, and parts of the line would not show.
        """
        if not edges:
            return
        self._all_occ_edges = edges
        curves = [edge_points(edge) for edge in edges]
        self._edge_pd_list = [_joined_lines([points]) for points in curves]
        self._edge_actor = self._add_overlay(_joined_lines(curves) if borders is None else borders, visible)
        look = self._edge_actor.GetProperty()
        look.SetColor(0.12, 0.12, 0.12)
        look.SetLineWidth(1.5 * self._pixel_ratio())

    def _add_vertices(self, vertices):
        """Add the vertices as points with the same numbers, shown only while they are picked."""
        if not vertices:
            return
        self._all_occ_vertices = vertices
        self._vertex_actor = self._add_overlay(
            point_polydata([vertex.Center().toTuple() for vertex in vertices]), visible=False)
        look = self._vertex_actor.GetProperty()
        look.SetColor(0.0, 0.9, 1.0)
        look.SetPointSize(11.0)
        look.RenderPointsAsSpheresOn()

    def _add_overlay(self, data, visible):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.ScalarVisibilityOff()
        self._cut_with_section(mapper)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().LightingOff()
        actor.PickableOff()
        actor.SetVisibility(bool(visible))
        self.renderer.AddActor(actor)
        return actor


def _joined_lines(curves):
    """One polydata of lines through the points of each curve."""
    ends = np.cumsum([len(points) for points in curves])
    first = np.setdiff1d(np.arange(ends[-1] - 1), ends[:-1] - 1)
    return line_polydata(np.concatenate(curves), np.column_stack([first, first + 1]))
