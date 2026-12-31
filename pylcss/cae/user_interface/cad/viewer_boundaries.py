# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw supports, loads, walls and connections in the viewer."""

from __future__ import annotations

import logging

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from pylcss.cae.user_interface.cad.scene_text import scene_text, use_scene_font
from pylcss.translation import tr

from .boundary_visuals import BC_PALETTE, bounds_diagonal, pole_surface
from .condition_marks import Mark, load_marks, merge_alternative_forces, support_marks
from .condition_moment import entries_at
from .condition_symbols import SYMBOL_PIXELS, ConditionSymbolLayer

__all__ = ["BoundaryOverlayMixin"]

logger = logging.getLogger(__name__)

# Color of each kind of condition, and its name in the legend.
_SUPPORT_COLORS = {"displacement": "prescribed", "fixed temperature": "heat"}
_LOAD_STYLES = {
    "force": ("force", tr("FORCE")),
    "bearing": ("force", tr("BEARING LOAD")),
    "edge": ("force", tr("EDGE LOAD")),
    "pretension": ("force", tr("PRETENSION")),
    "moment": ("moment", tr("MOMENT")),
    "pressure": ("pressure", tr("PRESSURE")),
    "gravity": ("gravity", tr("GRAVITY")),
    "body_force": ("body_force", tr("BODY FORCE")),
    "rotation": ("rotation", tr("ROTATION")),
    "velocity": ("velocity", tr("VELOCITY")),
    "heat": ("heat", tr("HEAT")),
    "exchange": ("heat", tr("HEAT")),
    "temperature": ("heat", tr("TEMPERATURE")),
    # Boundary conditions of a flow
    "stream": ("inlet", tr("STREAM")),
    "inlet": ("inlet", tr("INLET")),
    "outlet": ("outlet", tr("OUTLET")),
    "opening": ("opening", tr("OPENING")),
    "wall": ("wall", tr("WALL")),
    "warm_wall": ("heat", tr("WALL WITH HEAT")),
    "symmetry": ("symmetry", tr("SYMMETRY")),
}
_FLOW_KINDS = frozenset({"stream", "inlet", "outlet", "opening", "wall", "warm_wall", "symmetry"})
_FILL_OPACITY = {"support": 0.24, "load": 0.16}


def _plane_axes(normal):
    normal = np.asarray(normal, dtype=float)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    helper = np.array([0.0, 0.0, 1.0]) if abs(float(normal[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    axis_u = np.cross(normal, helper)
    axis_u /= max(float(np.linalg.norm(axis_u)), 1e-12)
    return axis_u, np.cross(normal, axis_u)


def _cell_array(cells):
    cells = np.asarray(cells, dtype=np.int64)
    padded = np.column_stack([np.full(len(cells), cells.shape[1], dtype=np.int64), cells])
    array = vtk.vtkCellArray()
    array.SetCells(len(cells), numpy_to_vtkIdTypeArray(np.ascontiguousarray(padded).ravel(), deep=True))
    return array


def _polydata(points, *, polygons=None, lines=None, vertices=None):
    data = vtk.vtkPolyData()
    coordinates = vtk.vtkPoints()
    coordinates.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=True))
    data.SetPoints(coordinates)
    for cells, setter in ((polygons, data.SetPolys), (lines, data.SetLines), (vertices, data.SetVerts)):
        if cells is not None and len(cells):
            setter(_cell_array(cells))
    return data


class BoundaryOverlayMixin:
    def _init_boundaries(self):
        self._show_bc_overlay = True
        self._show_bc_labels = True
        self._bc_overlay_actors = []
        self._bc_symbols = None  # keeps the symbols in size, see render_bc_overlays
        self._cached_bc_data = None  # (supports, load faces, load vectors), drawn again on a result
        self._bc_moment = None  # the increment of the drawn result, see condition_moment

    def set_bc_overlay_data(
        self, constraint_faces=None, load_faces=None, load_vectors=None
    ):
        """Remember the supports and loads, which are drawn again on a result. Without arguments they are forgotten."""
        has_data = bool(
            (constraint_faces and any(f is not None for f in constraint_faces))
            or (load_faces and any(f is not None for f in load_faces))
            or (load_vectors and len(load_vectors) > 0)
        )
        if has_data:
            self._cached_bc_data = (
                list(constraint_faces) if constraint_faces else [],
                list(load_faces) if load_faces else [],
                list(load_vectors) if load_vectors else [],
            )
        else:
            self._cached_bc_data = None

    def render_bc_overlays(self, constraint_faces=None, load_faces=None, load_vectors=None):
        """Draw the supports, loads and the impact over CAD, a mesh or a result.

        The lists hold the entries of ``study.overlay``. Faces and symbols can be hidden by the
        model; outlines, names and a faint copy of each symbol are always in front. On a result the
        symbols show what acts at the drawn increment.
        """
        self._clear_bc_overlays()
        supports = entries_at([entry for entry in constraint_faces or [] if entry], self._bc_moment)
        loads = merge_alternative_forces(
            entries_at([entry for entry in load_vectors or [] if entry], self._bc_moment))
        layer = ConditionSymbolLayer()
        paints = {}
        for entry in supports:
            color = _SUPPORT_COLORS.get(str(entry["kind"]).lower(), "support")
            paints.setdefault((color, "support"), []).extend(entry["patches"])
            self._add_condition(layer, entry, support_marks(entry), BC_PALETTE[color])
        for entry in loads:
            color = "impact" if entry["kind"] == "velocity" else _LOAD_STYLES[entry["kind"]][0]
            paints.setdefault((color, "load"), []).extend(entry["patches"])
            if entry["kind"] == "velocity":
                self._add_impact(layer, entry)
            else:
                self._add_condition(layer, entry, load_marks(entry), BC_PALETTE[color])
        for (color, role), patches in paints.items():
            self._paint_patches(layer, patches, BC_PALETTE[color], _FILL_OPACITY[role])
        for actor, foreground in layer.build():
            self._track_bc_actor(actor, foreground=foreground)
        self._add_bc_notes([entry["text"] for entry in load_faces or [] if entry and entry.get("kind") == "note"])
        self._add_bc_legend(supports, loads)
        self._bc_symbols = layer
        # Hide what is switched off
        self._apply_bc_visibility(render=False)
        # The model is drawn before its symbols, so its view may have no room for them.
        if self._shows_symbols() and not self._fitted_with_symbols:
            self._on_view_resized()
        self._request_render()

    # -- props of the overlay ----------------------------------------------------
    def _clear_bc_overlays(self):
        self._bc_symbols = None
        for actor in list(self._bc_overlay_actors):
            for renderer in (self.renderer, self.bc_renderer):
                renderer.RemoveViewProp(actor)
        self._bc_overlay_actors = []

    def _track_bc_actor(self, actor, *, foreground=True):
        """Add an actor to the main renderer or to the one in front."""
        actor._bc_overlay = True
        target = self.bc_renderer if foreground else self.renderer
        target.AddViewProp(actor)
        self._bc_overlay_actors.append(actor)
        return actor

    def _annotation_color(self, color):
        """Return the color, darker or lighter if the name would be hard to read."""
        rgb = np.clip(np.asarray(color, dtype=float), 0.0, 1.0)
        luminance = float(np.dot(rgb, (0.2126, 0.7152, 0.0722)))
        if self._light_mode and luminance > 0.42:
            rgb = rgb * 0.56
        elif not self._light_mode and luminance < 0.42:
            rgb = 0.72 * rgb + 0.28
        return tuple(float(component) for component in rgb)

    def _style_bc_text(self, prop, size, color, opacity):
        """Text on a background, so that it can be read over the colors of a result."""
        prop.SetFontSize(size)
        prop.BoldOn()
        prop.SetColor(*color)
        prop.SetBackgroundColor(*((0.95, 0.97, 0.99) if self._light_mode else (0.04, 0.05, 0.07)))
        prop.SetBackgroundOpacity(opacity)

    def _text_label(self, text, color):
        """A name that lies on the screen, over lines and symbols."""
        actor = vtk.vtkTextActor()
        actor.SetInput(scene_text(text))
        prop = actor.GetTextProperty()
        use_scene_font(prop)
        self._style_bc_text(prop, 14, self._annotation_color(color), 0.88)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        return actor

    def _add_bc_label(self, layer, text, color, points, shifts=(0.0, 0.0, 0.0)):
        """Name a condition."""
        actor = self._text_label(text, color)
        actor._bc_text_label = True
        layer.add_label(self._track_bc_actor(actor), points, shifts)

    def _bc_flat_actor(self, data, color, *, foreground, opacity=1.0, line_width=1.0):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        look = actor.GetProperty()
        look.SetColor(*color)
        look.SetOpacity(opacity)
        look.SetLineWidth(line_width)
        look.LightingOff()
        return self._track_bc_actor(actor, foreground=foreground)

    # -- one condition -------------------------------------------------------------
    def _add_condition(self, layer, entry, marks, color):
        """Add the symbols of a condition and its name."""
        for mark in marks:
            layer.add(mark.kind, mark.points, mark.directions, color,
                      lift=mark.lift, ratio=mark.ratio, on_top=mark.on_top, faint=mark.faint)
        if not entry.get("label"):
            return
        if marks:
            self._add_bc_label(layer, entry["label"], color, *self._label_anchors(marks[0]))
        else:
            place = entry["patches"][0].center if entry["patches"] else entry["body_center"]
            self._add_bc_label(layer, entry["label"], color, place)

    @staticmethod
    def _label_anchors(mark: Mark):
        """The points of the symbols and the way from each past the outer end of its symbol."""
        directions = np.broadcast_to(np.asarray(mark.directions, dtype=float), mark.points.shape)
        if mark.kind in ("arrow", "pressure"):
            directions = -directions
        lift = np.broadcast_to(0.0 if mark.lift is None else np.asarray(mark.lift, dtype=float), mark.points.shape)
        length = SYMBOL_PIXELS[mark.kind] * np.broadcast_to(mark.ratio, (len(mark.points),))[:, None]
        if mark.kind == "moment":
            inward = (lift * directions).sum(axis=1, keepdims=True) < -0.5
            directions, lift = np.where(inward, -directions, directions), np.where(inward, lift + directions, lift)
        return mark.points, directions * (length + 14.0) + lift * length

    def _paint_patches(self, layer, patches, color, opacity):
        """Tint the selected faces and outline them; one actor per color."""
        unique = list({id(patch): patch for patch in patches}.values())
        if not unique:
            return
        starts = np.cumsum([0, *(len(patch.vertices) for patch in unique)])
        points = np.concatenate([patch.vertices for patch in unique])
        triangles = np.concatenate([patch.triangles + start for patch, start in zip(unique, starts)])
        lines = np.concatenate([patch.lines + start for patch, start in zip(unique, starts)])
        dots = [start for patch, start in zip(unique, starts) if len(patch.vertices) == 1]
        if len(triangles):
            data = _polydata(points, polygons=triangles)
            actor = self._bc_flat_actor(data, color, foreground=False, opacity=opacity)
            actor._bc_on_model = True
            # The tint lies on the face it covers and has to win the depth test.
            mapper = actor.GetMapper()
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)
            self._cut_with_section(mapper)
            layer.add_surface(data)
        if len(lines) or dots:
            data = _polydata(points, lines=lines, vertices=np.asarray(dots, dtype=np.int64).reshape(-1, 1))
            actor = self._bc_flat_actor(data, color, foreground=True, line_width=3.0)
            actor._bc_on_model = True
            self._cut_with_section(actor.GetMapper())
            actor.GetProperty().SetPointSize(11.0)
            actor.GetProperty().RenderPointsAsSpheresOn()
            layer.add_surface(data)

    # -- impact ----------------------------------------------------------------------
    def _add_impact(self, layer, entry):
        """The velocity arrow and the wall or pole of a crash study."""
        velocity = np.asarray(entry["vector"], dtype=float)
        direction = velocity / float(np.linalg.norm(velocity))
        patches = entry["patches"]
        weights = [max(patch.area, 1e-12) for patch in patches]
        target = (np.average([patch.center for patch in patches], axis=0, weights=weights) if patches
                  else np.asarray(entry["body_center"], dtype=float))
        center, half = self._body_box(entry)
        if not str(entry["wall"]["application_scope"]).startswith("Moving body"):
            # The impactor meets the front of the part, on the side that it comes from.
            target = target + direction * (float((center - target) @ direction) - float(np.abs(direction) @ half))
        mark = Mark("arrow", target[None], direction[None], on_top=True, ratio=1.25)
        color = BC_PALETTE["velocity"]
        layer.add(mark.kind, mark.points, mark.directions, color, ratio=mark.ratio, on_top=True)
        self._add_bc_label(layer, entry["label"], color, *self._label_anchors(mark))
        if self._crash_scene is None or not self._crash_scene.wall_actors:
            self._add_impact_wall(layer, entry, direction, target)

    def _body_box(self, entry):
        """Center and half extents of the shown model."""
        bounds = self.current_actor.GetBounds() if self.current_actor is not None else None
        if bounds is None or bounds[0] > bounds[1]:
            return np.asarray(entry["body_center"], dtype=float), np.full(3, 0.3 * entry["body_size"])
        box = np.asarray(bounds, dtype=float).reshape(3, 2)
        return box.mean(axis=1), 0.5 * (box[:, 1] - box[:, 0])

    def _add_impact_wall(self, layer, entry, normal, target):
        wall = entry["wall"]
        center, half = self._body_box(entry)
        scale = 0.07 * float(np.linalg.norm(half))
        gap = 0.35 * scale
        scope = str(wall.get("application_scope") or "").strip().lower()
        moving_body = scope.startswith("moving body")
        color = BC_PALETTE["impact"]
        reach = center + normal * (float(np.abs(normal) @ half) + gap)
        if str(wall.get("impactor_shape") or "") == "Rigid pole":
            axis = np.eye(3)["XYZ".index(str(wall.get("pole_axis") or "Z").upper())]
            radius = 0.5 * abs(float(wall.get("pole_diameter_mm") or 0.0))
            if radius <= 0.0 or abs(float(axis @ normal)) > 0.9:
                return
            middle = reach + normal * radius if moving_body else target - normal * (gap + radius)
            # The middle of the pole at the part
            middle = middle + axis * float((center - middle) @ axis)
            half_length = 1.08 * float(np.abs(axis) @ half) + radius
            points, quads = pole_surface(middle, axis, radius, half_length)
            self._bc_flat_actor(_polydata(points, polygons=quads), color, foreground=False, opacity=0.22)
            ring = np.arange(len(quads))
            edges = np.column_stack([ring, np.roll(ring, -1)])
            outline = np.vstack([edges, edges + len(quads)])
            label, place = tr("FIXED POLE") if moving_body else tr("MOVING POLE"), middle + 0.92 * half_length * axis
        else:
            middle = reach if moving_body else target - normal * gap
            label = (tr("FIXED WALL") if moving_body
                     else tr("MOVING WALL") if scope.startswith("prescribed") else tr("IMPACTOR"))
            axes = _plane_axes(normal)
            sizes = [float(np.abs(axis) @ half) for axis in axes]
            if entry["patches"] and entry["part_is_mesh"]:
                corners = np.concatenate([patch.vertices for patch in entry["patches"]])
                sizes = [0.5 * float(np.ptp(corners @ axis)) for axis in axes]
            first, second = (max(0.75 * scale, 1.08 * size) * axis for size, axis in zip(sizes, axes))
            points = middle + np.array([-first - second, first - second, first + second, second - first])
            data = _polydata(points, polygons=[[0, 1, 2, 3]])
            self._bc_flat_actor(data, color, foreground=False, opacity=0.22)
            outline = [[0, 1], [1, 2], [2, 3], [3, 0]]
            place = middle + 0.78 * first + 0.92 * second
        self._bc_flat_actor(_polydata(points, lines=outline), color, foreground=True, line_width=2.5)
        self._add_bc_label(layer, label, color, place)

    # -- text on the screen --------------------------------------------------------------
    def _bc_screen_text(self, text, position, size, color, opacity):
        actor = vtk.vtkTextActor()
        actor.SetInput(scene_text(text))
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(*position)
        prop = actor.GetTextProperty()
        use_scene_font(prop)
        self._style_bc_text(prop, size, color, opacity)
        prop.SetVerticalJustificationToTop()
        return self._track_bc_actor(actor)

    def _add_bc_notes(self, notes):
        """Show which conditions have no symbol."""
        if not notes:
            return
        shown = [note if len(note) <= 90 else note[:88] + "…" for note in dict.fromkeys(notes)]
        if len(shown) > 4:
            shown = [*shown[:3], tr("… and {count} more", count=len(shown) - 3)]
        actor = self._bc_screen_text("\n".join(shown), (0.5, 0.985), 12,
                                     self._annotation_color(BC_PALETTE["prescribed"]), 0.80)
        actor.GetTextProperty().SetJustificationToCentered()

    def _add_bc_legend(self, supports, loads):
        """Legend of the colors, shown when the symbols have no names."""
        rows = [
            (tr("PRESCRIBED U") if str(entry["kind"]).lower() == "displacement" else entry["label"],
             _SUPPORT_COLORS.get(str(entry["kind"]).lower(), "support"))
            for entry in supports
        ]
        rows.extend((_LOAD_STYLES[entry["kind"]][1], _LOAD_STYLES[entry["kind"]][0]) for entry in loads)
        if any(entry["kind"] == "velocity" for entry in loads):
            rows.append((tr("IMPACT"), "impact"))
        if not rows:
            return
        of_flow = any(entry["kind"] in _FLOW_KINDS for entry in loads)
        title = self._bc_screen_text(tr("Boundary conditions") if of_flow else tr("Supports and loads"), (0.015, 0.975), 15,
                                     self._scalar_text_color, 0.92)
        title._bc_legend = True
        for index, (label, color) in enumerate(dict.fromkeys(rows)):
            actor = self._bc_screen_text(label, (0.017, 0.922 - 0.041 * index), 13,
                                         self._annotation_color(BC_PALETTE[color]), 0.86)
            actor._bc_legend = True

    # -- switches --------------------------------------------------------------------------
    def _apply_bc_visibility(self, render=True):
        """Show or hide the symbols and their texts. The symbols are drawn anew for each selection
        and result, so this is called each time.
        """
        show_text = self._show_bc_overlay and self._show_bc_labels
        crash_actors = self._crash_scene.actors if self._crash_scene is not None else ()
        for actor in (*self._bc_overlay_actors, *crash_actors):
            shown = show_text if getattr(actor, "_bc_text_label", False) else self._show_bc_overlay
            if getattr(actor, "_bc_legend", False):
                # The colors need names only while the symbols have none.
                shown = self._show_bc_overlay and not show_text
            actor.SetVisibility(shown)
        if render:
            self._request_render()

    def _toggle_bc_overlay(self, visible):
        """Show or hide all supports and loads."""
        self._show_bc_overlay = bool(visible)
        self._btn_bc_labels.setEnabled(self._show_bc_overlay)
        self._apply_bc_visibility()

    def _toggle_bc_labels(self, visible):
        """Show or hide the texts at the supports and loads."""
        self._show_bc_labels = bool(visible)
        self._apply_bc_visibility()

    # -- following the view ----------------------------------------------------------------
    def _place_annotations(self):
        """Resize the symbols and place the names before each frame."""
        width, height = self.renderer.GetSize()
        ratio = self._pixel_ratio()
        diagonal = bounds_diagonal(self.current_actor.GetBounds() if self.current_actor is not None else None)
        section = None
        if self._section_is_cut():
            section = self._section_plane.GetOrigin(), self._section_plane.GetNormal()
        shown = self._show_bc_overlay
        layers = ((self._bc_symbols if shown else None, self._drawn_deformation() if shown else None),
                  (self._measure_layer, None), (self._extrema_layer, None), (self._pin_layer, None),
                  (self._axes_layer, None))
        try:
            for layer, result in layers:
                if layer is not None:
                    layer.update(self.renderer.GetActiveCamera(), height / ratio, ratio, diagonal, result,
                                 viewport=width / ratio, section=section)
        except Exception:
            # An error here must not stop the drawing.
            logger.debug("Placing the symbols and names failed.", exc_info=True)

    def _drawn_deformation(self):
        """Points, displacement and factor of the deformed shape on screen."""
        anim = self._result_anim
        if not anim or anim.get("actor") is not self.current_actor:
            return None
        base, displacement = anim["base"], anim["disp"]
        node = int(np.argmax(np.einsum("ij,ij->i", displacement, displacement)))
        longest = float(displacement[node] @ displacement[node])
        if longest <= 0.0:
            return None
        moved = np.asarray(anim["poly"].GetPoint(node)) - base[node]
        return base, displacement, float(moved @ displacement[node]) / longest
