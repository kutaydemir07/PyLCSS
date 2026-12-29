# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw meshes and results."""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from pylcss.translation import tr

from .result_colors import SAFETY_FACTOR_TOP, result_colors, safety_factor_colors
from .result_fields import (
    activate_modal_mode, available_result_fields, cycle_note, field_unit, result_deformation_scale, result_field_name,
    ply_masks, result_visible_masks, shown_field,
)
from .result_values import NodalValues, nodal_values
from .stress_scale import stress_range
from .viewer_animation import ShapeMotion
from .viewer_probe import DrawnField
from .vtk_mesh import build_surface_polydata, mesh_skin, surface_with_normals, vtk_scalar_array

__all__ = ["SimulationRenderingMixin"]

# The edges of a finer mesh are drawn lighter, or they would hide the colors.
_MESH_WITH_FULL_EDGES = 20_000
_EDGE_COLOR = (0.15, 0.15, 0.17)
_SOLVED = frozenset({"fea", "external_solver", "modal"})


def _shown_elements(data, hidden_parts, field, ply):
    """``(elements, nodes)`` as masks, without hidden parts and deleted elements; None for all."""
    cells, nodes = ply_masks(data, ply) if ply else result_visible_masks(data, hidden_parts)
    failed = data.get("failed_cell")
    if failed is not None and field != "Failed Elements":
        left = np.asarray(failed, dtype=float).reshape(-1) < 0.5
        if left.any() and not left.all():
            cells = left if cells is None else cells & left
    return cells, nodes


def _nodal_movement(data, mesh):
    """Displacement (N, 3) of the nodes, or None."""
    values = data.get("displacement")
    count = np.asarray(mesh.p).shape[1]
    return None if values is None or np.size(values) != 3 * count else np.asarray(values, dtype=float).reshape(-1, 3)


def _quarter_later(data, movement):
    """The movement of a harmonic response a quarter of a cycle after the drawn one, or None."""
    phase, real = data.get("harmonic_phase_deg"), data.get("displacement_xyz")
    if phase is None or real is None or data.get("displacement_imag") is None:
        return None
    from pylcss.cae.solver_backends.calculix_post import evaluate_harmonic_phase

    later = evaluate_harmonic_phase(real, data["displacement_imag"], float(phase) + 90.0)
    return later if later.shape == movement.shape else None


class SimulationRenderingMixin:
    def render_simulation(self, data):
        """Draw a mesh, an imported surface or a result."""
        if data is None:
            return
        kind = data.get("type") if isinstance(data, dict) else None
        self._awaited_display = None
        if self._crash_frames and kind not in {"crash", "crash_frame"}:
            self.stop_crash_playback()
        self._offer_result_settings(data)
        if kind == "crash" and data.get("frames"):
            self.start_crash_playback(data)
            return
        # The highlights belong to the body that is replaced. An active picking session draws its own
        # again. The symbols of the supports and loads stay.
        if not (self._picking_mode or self._edge_picking_mode or self._vertex_picking_mode):
            self._clear_highlight_actors()
            self._clear_edge_highlight_actors()
            self._clear_vertex_highlight_actors()
        self._remove_model()
        if kind == "topopt_voxel":
            self._draw_topology(data)
        elif isinstance(data, dict) and "vertices" in data and "faces" in data:
            self._draw_imported_surface(data)
        else:
            self._draw_result(data)

    def _add_model(self, mapper):
        """Add the body that the view shows and return its actor."""
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        self.renderer.AddActor(actor)
        self.current_actor = actor
        self.actors.append(actor)
        return actor

    def _show_new_model(self):
        """Cut a model that was just drawn if a section is on, and fit the view to it."""
        if self._section_enabled:
            self._update_section_cut()
        self._show_drawn_model()

    def _draw_imported_surface(self, data):
        """Draw the triangles of an STL or OBJ file, before there is a volume mesh."""
        surface = build_surface_polydata(data["vertices"], data["faces"])
        if surface is None:
            return
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface_with_normals(surface, 45.0))
        look = self._add_model(mapper).GetProperty()
        look.SetColor(0.72, 0.76, 0.78)
        look.SetInterpolationToPhong()
        look.SetEdgeVisibility(self._show_edges)
        self._pickable_surface_dataset = surface
        self._show_new_model()

    # -- meshes and their results --------------------------------------------------
    def _draw_result(self, data):
        """Draw a mesh, colored and deformed if *data* is a result on it."""
        result = data if isinstance(data, dict) else {}
        mesh = result.get("mesh") if result else data
        if not hasattr(mesh, "p"):
            return
        field = self._field_to_draw(result)
        elements, nodes = _shown_elements(result, self._hidden_result_parts, field, self._shown_ply)
        skin = mesh_skin(mesh, elements)
        if skin is None:
            return
        points, movement = np.asarray(mesh.p, dtype=float), _nodal_movement(result, mesh)
        scale = result_deformation_scale(result)
        self._active_result_mode = field
        self._shown_deformation_scale = None if movement is None else scale
        places = points if movement is None or not scale else points + scale * movement.T
        surface, volume = skin.surface(places), skin.volume(places)
        drawn = nodal_values(result, field)
        if drawn is not None:
            volume.GetPointData().SetScalars(vtk_scalar_array(drawn.values, drawn.name))
            surface.GetPointData().SetScalars(vtk_scalar_array(drawn.values[skin.nodes], drawn.name))
        self._pickable_surface_dataset = vtk.vtkPolyData()
        self._pickable_surface_dataset.DeepCopy(surface)

        mapper = vtk.vtkDataSetMapper()  # A section puts the cut volume in the place of the surface.
        mapper.SetInputData(surface)
        if drawn is not None:
            self._color_by(mapper, drawn, result, field, skin.nodes, nodes)
        actor = self._add_model(mapper)
        if drawn is None:
            actor.GetProperty().SetColor(0.72, 0.76, 0.78)
        self._show_element_edges(actor, skin.lines(surface), volume.GetNumberOfCells())

        if movement is not None and scale and result.get("type") in _SOLVED:
            quarter = _quarter_later(result, movement)
            self._keep_motion(ShapeMotion(
                points.T, scale * movement, field.startswith("Mode ") or quarter is not None,
                None if quarter is None else scale * quarter), surface, skin.nodes, volume)
        self.register_section_volume(actor, volume)
        if self._section_enabled:
            self._update_section_cut()
        if drawn is not None:
            unit = field_unit(field, drawn.name)
            self._find_result_extrema(
                drawn.values, unit, places.T, skin.nodes, np.unique(vtk_to_numpy(
                    volume.GetCells().GetConnectivityArray())))
            if result.get("type") in _SOLVED | {"crash_frame"}:
                self._set_probed_field(DrawnField(
                    mesh, tr("Relative displacement") if field.startswith("Mode ") else shown_field(field), unit,
                    drawn.values, places.T, result["type"] == "crash_frame"))
        moved = movement is not None and not result.get("is_envelope")
        self._last_simulation_mesh = mesh if moved else None
        self._last_simulation_visible_cells = elements
        if moved and self._show_undeformed:
            self._render_undeformed_overlay(mesh, visible_cells=elements)

        if self._cached_bc_data is not None:
            supports, loads, vectors = self._cached_bc_data
            self.render_bc_overlays(
                constraint_faces=supports or None, load_faces=loads or None, load_vectors=vectors or None)
        # The camera stays while an animation runs, so that the motion can be seen.
        if result.get("_reset_camera", True):
            self._show_drawn_model()
        else:
            self._request_render()

    def _show_element_edges(self, actor, lines, element_count):
        """Draw the edges of the elements: *lines*, or the edges of the drawn faces."""
        opacity = min(1.0, _MESH_WITH_FULL_EDGES / max(element_count, 1))
        look = actor.GetProperty()
        if lines is None:
            look.SetEdgeOpacity(opacity)
            look.SetEdgeColor(*_EDGE_COLOR)
            look.SetEdgeVisibility(self._show_edges)
            return
        # The faces are drawn a little farther away, or they would cover parts of their edges.
        faces = actor.GetMapper()
        faces.SetResolveCoincidentTopologyToPolygonOffset()
        faces.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 2.0)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(lines)
        self._edge_actor = vtk.vtkActor()
        self._edge_actor.SetMapper(mapper)
        self._edge_actor.GetProperty().SetColor(*_EDGE_COLOR)
        self._edge_actor.GetProperty().SetOpacity(opacity)
        self._edge_actor.GetProperty().LightingOff()
        self._edge_actor.PickableOff()
        self._edge_actor.SetVisibility(self._show_edges)
        self.renderer.AddActor(self._edge_actor)

    @staticmethod
    def _field_to_draw(result):
        field = str(result.get("visualization_mode") or "Von Mises Stress")
        if field.startswith("Mode "):
            activate_modal_mode(result, field)
        field = result_field_name(result, field)
        if result.get("type") in {"fea", "external_solver"}:
            # The field selector falls back to the first field the result has; draw the same one.
            fields = available_result_fields(result)
            return field if field in fields else fields[0]
        return field

    def _field_range(self, result, field, values, skin, nodes):
        """``(low, high, note)`` of the colors, with a note where the highest stress lies above them."""
        if field == "Von Mises Stress":
            return stress_range(
                values if nodes is None else values[nodes], str(result.get("stress_location") or ""),
                self._stress_scale_choice)
        on_skin = values[skin]
        on_skin = on_skin[np.isfinite(on_skin)]
        return (float(on_skin.min()), float(on_skin.max()), "") if on_skin.size else (0.0, 1.0, "")

    def _color_by(self, mapper, drawn: NodalValues, result, field, skin, nodes):
        """Color the points by the values, with a legend. *nodes* masks those of the shown parts."""
        title, above = drawn.title, False
        low, high, note = self._field_range(result, field, drawn.values, skin, nodes)
        top = max(high, float(np.nanmax(drawn.values[skin], initial=low)))
        if "_scalar_range" in result:
            low, high = result["_scalar_range"]
            above = bool(result.get("_goes_above_range"))
        elif self._played_result is not None:
            low, high, note = self._range_over_time(field, skin, nodes) or (low, high, note)
        if drawn.name == "SafetyFactor":
            low, high = 0.0, SAFETY_FACTOR_TOP  # a color means the same factor in every result
            colors = safety_factor_colors(self._contour_bands)
        else:
            high = high if high - low >= 1e-10 else low + 1.0
            colors = result_colors(self._contour_bands, uniform=self._uniform_colors,
                                   clipped=bool(note) or above or top > high + 1e-6 * (high - low))
        if field == "Von Mises Stress":
            if note:
                title = tr("Von Mises stress (MPa)\nscale: {note}", note=note)
            if result.get("stress_imag") is not None:
                title += "\n" + tr("Largest in a cycle")
        elif field.startswith("Mode "):
            title = shown_field(field) + "\n" + tr("Relative displacement")
        elif field == "Displacement":
            if self._shown_deformation_scale != 1.0:
                title = tr("Displacement (mm)\nDeformation \u00d7{scale:.3g}", scale=self._shown_deformation_scale)
            title += cycle_note(result)
        mapper.SetScalarModeToUsePointData()
        mapper.SelectColorArray(drawn.name)
        mapper.SetScalarRange(low, high)
        # Color the interpolated value, not a mix of the corner colors: contour lines and the limit
        # of a clipped legend then lie where the field has that value.
        mapper.InterpolateScalarsBeforeMappingOn()
        mapper.SetLookupTable(colors)
        self._show_legend(title, low, high, colors)

    # -- the shape without load ----------------------------------------------------
    def _clear_undeformed_overlay(self):
        """Remove the undeformed mesh."""
        if self._undeformed_actor is None:
            return
        self.renderer.RemoveActor(self._undeformed_actor)
        if self._undeformed_actor in self.actors:
            self.actors.remove(self._undeformed_actor)
        self._undeformed_actor = None

    def _render_undeformed_overlay(self, mesh, *, visible_cells=None):
        """Draw the undeformed mesh as a gray wireframe."""
        skin = mesh_skin(mesh, visible_cells)
        if skin is None:
            return
        mapper = vtk.vtkPolyDataMapper()
        surface = skin.surface(mesh.p)
        mapper.SetInputData(skin.lines(surface) or surface)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetRepresentationToWireframe()
        actor.GetProperty().SetColor(0.65, 0.68, 0.72)
        actor.GetProperty().SetOpacity(0.65)
        actor.SetVisibility(self._show_undeformed)
        self._cut_with_section(mapper)
        self.renderer.AddActor(actor)
        self.actors.append(actor)
        self._undeformed_actor = actor
