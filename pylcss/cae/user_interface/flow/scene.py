# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Draws a flow in layers: the walls, a cut plane with arrows, streamlines and an isosurface.

All layers share one field and one color scale, so a color means the same everywhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.openfoam.flow_field import FlowField
from pylcss.cae.user_interface.cad.result_colors import result_colors
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.cae.user_interface.cad.viewer_probe import DrawnField
from pylcss.cae.user_interface.cad.vtk_mesh import surface_with_normals
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.language import dotted

from .view_settings import FlowView

__all__ = ["FlowScene", "field_title"]

_WALL = (0.72, 0.76, 0.78)
_OPENINGS = {"inlet": (0.30, 0.55, 0.85), "opening": (0.45, 0.65, 0.55), "outlet": (0.80, 0.50, 0.35)}
_LAYERS = ("walls", "plane", "lines", "surface", "outline")
# What each setting changes besides the colors.
_BY_SETTING = {
    "walls": ("walls", "lines"), "wall_colors": ("walls", "lines"),
    "plane": ("plane", "lines"), "plane_axis": ("plane", "lines"), "plane_place": ("plane", "lines"),
    "plane_colors": ("plane", "lines"), "plane_mesh": ("plane",), "arrows": ("plane",), "arrow_count": ("plane",),
    "lines": ("lines",), "line_start": ("lines",), "line_count": ("lines",),
    "surface": ("surface",), "surface_field": ("surface",), "surface_value": ("surface",),
}
# On a wall the fluid stands still, so only these say something there.
_ON_WALLS = frozenset({"Pressure", "Total pressure", "Pressure coefficient", "Temperature"})


def field_title(field: str, unit: str | None = None) -> str:
    """Name and unit, such as "Pressure (Pa)"."""
    from .texts import field_name

    unit = FlowField.unit(field) if unit is None else unit
    return f"{field_name(field)} ({unit})" if unit else field_name(field)


def _mapper(data: Any) -> Any:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.ScalarVisibilityOff()
    return mapper


def _actor(data: Any, color: tuple[float, float, float], *, lit: bool = True, width: float = 1.0) -> Any:
    actor = vtk.vtkActor()
    actor.SetMapper(_mapper(data))
    look = actor.GetProperty()
    look.SetColor(*color)
    look.SetLineWidth(width)
    look.SetLighting(lit)
    return actor


def _sharp_edges(data: Any) -> Any:
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(data)
    edges.SetFeatureAngle(35.0)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOn()
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.ColoringOff()
    edges.Update()
    return edges.GetOutput()


class Particles:
    """Dots that run along the streamlines with the speed of the fluid."""

    _COUNT = 1500
    _CROSSING = 150  # pictures in which the mean flow crosses the region

    def __init__(self, lines: Any) -> None:
        corners = vtk_to_numpy(lines.GetLines().GetConnectivityArray())
        starts = vtk_to_numpy(lines.GetLines().GetOffsetsArray())
        time = vtk_to_numpy(lines.GetPointData().GetArray("IntegrationTime")).astype(float)[corners]
        long = [(first, last) for first, last in zip(starts[:-1], starts[1:]) if last - first > 1
                and time[last - 1] > time[first]]
        # One axis for all lines: each starts where the last one ends, a little later so that they stay apart.
        spans = np.array([time[last - 1] - time[first] for first, last in long])
        self._begins = np.concatenate([[0.0], np.cumsum(spans * 1.000001)])
        rows = np.concatenate([np.arange(first, last) for first, last in long])
        self._axis = np.concatenate([time[first:last] - time[first] + begin
                                     for (first, last), begin in zip(long, self._begins)])
        points = vtk_to_numpy(lines.GetPoints().GetData()).astype(float)[corners]
        self._places = points[rows]
        self._rows = corners[rows]
        self._lines = lines
        length = np.linalg.norm(np.ptp(points, axis=0))
        speed = float(np.median(vtk_to_numpy(lines.GetPointData().GetArray("Velocity magnitude")))) or 1.0
        self._pace = length / speed / self._CROSSING
        total = self._begins[-1]
        self._at = np.linspace(0.0, total, min(self._COUNT, 40 * len(long)), endpoint=False)
        self._data = vtk.vtkPolyData()
        holder = vtk.vtkPoints()
        holder.SetData(numpy_to_vtk(self._where().astype(np.float32), deep=True))
        self._data.SetPoints(holder)
        vertices = vtk.vtkVertexGlyphFilter()
        vertices.SetInputData(self._data)
        vertices.Update()
        self._data = vertices.GetOutput()
        self.actor = _actor(self._data, (0.98, 0.98, 0.98))
        look = self.actor.GetProperty()
        look.SetPointSize(6.0)
        look.RenderPointsAsSpheresOn()
        self.actor.PickableOff()
        self.actor.VisibilityOff()

    def _where(self) -> np.ndarray:
        return np.column_stack([np.interp(self._at, self._axis, self._places[:, axis]) for axis in range(3)])

    def show(self, visible: bool) -> None:
        self.actor.SetVisibility(visible)

    def step(self) -> None:
        """Move every dot on; at the end of its line it starts again."""
        line = np.searchsorted(self._begins, self._at, side="right") - 1
        line = np.clip(line, 0, len(self._begins) - 2)
        begin, span = self._begins[line], np.diff(self._begins)[line]
        self._at = begin + (self._at - begin + self._pace) % span
        points = self._data.GetPoints()
        vtk_to_numpy(points.GetData())[:] = self._where()
        points.Modified()
        self._data.Modified()


class FlowScene:
    """The layers of one flow. *view* says what is drawn; :meth:`change` follows its settings."""

    def __init__(self, flow: FlowField, view: FlowView) -> None:
        self.flow, self.view = flow, view
        self._scale_of = flow  # the colors of all times follow the first one shown
        self.viewer: Any = None
        self.particles: Particles | None = None
        self.plane: Any = None  # the cut plane as VTK data
        self.problem = ""
        self._layers: dict[str, list[Any]] = {}
        self._colored: list[Any] = []

    @property
    def is_result(self) -> bool:
        return bool(self.flow.fields)

    @property
    def field(self) -> str:
        return str(self.view.get_property("field"))

    # -- drawing ---------------------------------------------------------------------------
    def draw(self, viewer: Any) -> None:
        self.viewer = viewer
        self._draw_layers(_LAYERS)

    def change(self, name: str) -> None:
        """Draw again what the setting *name* changes."""
        if self.viewer is None:
            return
        self._draw_layers(_BY_SETTING.get(name, _LAYERS))
        self.viewer.flow_layers_changed()

    def show(self, flow: FlowField) -> None:
        """Draw another time of the same run."""
        self.flow = flow
        self._scale_of.prepare(self.field)
        self._draw_layers(("walls", "plane", "lines", "surface"))
        self.viewer._request_render()

    def recolor(self) -> None:
        self._color()

    def _draw_layers(self, names: tuple[str, ...]) -> None:
        self.problem = ""
        if self.is_result:
            self.flow.prepare(self.field)
        if "plane" in names or self.plane is None:
            self.plane = self.flow.cut(self.view.axis, float(self.view.get_property("plane_place")))
        if names == ("plane", "lines") and self.view.get_property("line_start") != "Cut plane":
            names = ("plane",)  # the streamlines do not start on the plane
        for name in names:
            for actor in self._layers.pop(name, []):
                self.viewer.renderer.RemoveActor(actor)
                if actor in self.viewer.actors:
                    self.viewer.actors.remove(actor)
            self._layers[name] = getattr(self, f"_{name}")()
            for actor in self._layers[name]:
                self.viewer.renderer.AddActor(actor)
                self.viewer.actors.append(actor)
        self._open_walls()
        walls = self._layers["walls"]
        self.viewer.current_actor = walls[0] if walls else None
        self._color()
        self._offer_values()

    def _colors_walls(self) -> bool:
        field = self.field
        return self.is_result and (field in self.flow.wall_fields or (
            field in _ON_WALLS and bool(self.view.get_property("wall_colors"))))

    def _walls(self) -> list[Any]:
        """The surface of the part; in a flat flow only its outline on the plane."""
        choice, flow = self.view.get_property("walls"), self.flow
        only_here = self.is_result and self.field in flow.wall_fields
        if choice == "Hidden" and not only_here:
            return []
        if flow.flat_axis is not None:
            return [actor for actor in map(self._wall_outline, flow.walls) if actor is not None]
        actors = []
        names = flow.walls if self.is_result else tuple(
            name for name in flow.patches if not (flow.payload["patches"].get(name) or {}).get("outer"))
        for name in names:
            surface = surface_with_normals(flow.patches[name], 35.0, outward=False, consistent=False)
            kind = (flow.payload["patches"].get(name) or {}).get("kind")
            actor = _actor(surface, _WALL if self.is_result else _OPENINGS.get(kind, _WALL))
            look = actor.GetProperty()
            look.SetInterpolationToPhong()
            look.SetAmbient(0.15)
            look.SetSpecular(0.12)
            if choice == "Transparent" and not only_here:
                look.SetOpacity(0.18)
                look.BackfaceCullingOff()
            actor.flow_wall = True
            if self._colors_walls():
                actor.flow_colored = True
            if not self.is_result:
                look.EdgeVisibilityOn()
                look.SetEdgeColor(0.18, 0.20, 0.23)
                look.SetEdgeOpacity(0.65)
            actors.append(actor)
            if self.is_result:
                edges = _actor(_sharp_edges(flow.patches[name]), (0.25, 0.28, 0.32), lit=False)
                edges.GetProperty().SetOpacity(0.55)
                edges.PickableOff()
                actors.append(edges)
        return actors

    def _open_walls(self) -> None:
        """Leave out the solid walls between the viewer and what is drawn inside of them."""
        inside = any(self._layers.get(name) for name in ("plane", "lines", "surface"))
        opened = inside and not self.flow.payload.get("external") and self.view.get_property("walls") == "Solid" and not (
            self.is_result and self.field in self.flow.wall_fields)
        for actor in self._layers.get("walls", []):
            if getattr(actor, "flow_wall", False):
                actor.GetProperty().SetFrontfaceCulling(opened)

    def _wall_outline(self, name: str) -> Any:
        plane, cutter = vtk.vtkPlane(), vtk.vtkCutter()
        axis = self.view.axis
        plane.SetOrigin(*(self.flow.middle(axis) if other == axis else 0.0 for other in range(3)))
        plane.SetNormal(*(1.0 if other == axis else 0.0 for other in range(3)))
        cutter.SetInputData(self.flow.patches[name])
        cutter.SetCutFunction(plane)
        cutter.Update()
        if not cutter.GetOutput().GetNumberOfCells():
            return None
        actor = _actor(cutter.GetOutput(), (0.20, 0.22, 0.26), lit=False, width=3.0)
        if self.is_result and self.field in self.flow.wall_fields:
            actor.flow_colored = True
            actor.GetProperty().SetLineWidth(6.0)
        return actor

    def _plane(self) -> list[Any]:
        view, actors = self.view, []
        if not view.get_property("plane") or not self.plane.GetNumberOfCells():
            return []
        only_walls = self.is_result and self.field in self.flow.wall_fields
        colored = self.is_result and bool(view.get_property("plane_colors")) and not only_walls
        shows_mesh, shows_arrows = bool(view.get_property("plane_mesh")), self.is_result and bool(view.get_property("arrows"))
        if colored or shows_mesh or not self.is_result:
            sheet = _actor(self.flow.near_the_part(self.plane), (0.80, 0.83, 0.86), lit=False)
            mapper = sheet.GetMapper()  # a little behind the mesh lines and arrows
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 2.0)
            sheet.flow_colored = colored
            actors.append(sheet)
        if shows_mesh:
            try:
                lines = self.flow.mesh_lines(view.axis, float(view.get_property("plane_place")))
            except SolverBackendError as exc:
                self.problem = tr_message(str(exc))
            else:
                grid = _actor(self.flow.near_the_part(lines), (0.13, 0.15, 0.18), lit=False)
                grid.GetProperty().SetOpacity(0.7 if colored else 0.9)
                grid.PickableOff()
                actors.append(grid)
        if shows_arrows:
            arrows = self._arrow_layer(over_colors=colored)
            if arrows is not None:
                actors.append(arrows)
        return actors

    def _arrow_layer(self, *, over_colors: bool) -> Any:
        places, gap = self.flow.arrows(self.plane, self.view.axis, max(10, int(self.view.get_property("arrow_count"))))
        if places is None or not places.GetNumberOfPoints():
            return None
        speeds = vtk_to_numpy(places.GetPointData().GetArray("Velocity magnitude"))
        fastest = float(np.percentile(speeds, 98)) or float(speeds.max())
        if not fastest > 0.0:
            return None
        shape = vtk.vtkArrowSource()
        shape.SetTipResolution(16)
        shape.SetShaftResolution(8)
        shape.SetShaftRadius(0.035)
        shape.SetTipRadius(0.12)
        shape.SetTipLength(0.32)
        mapper = vtk.vtkGlyph3DMapper()
        mapper.SetInputData(places)
        mapper.SetSourceConnection(shape.GetOutputPort())
        mapper.OrientOn()
        mapper.SetOrientationModeToDirection()
        mapper.SetOrientationArray("Velocity")
        mapper.ScalingOn()
        mapper.SetScaleModeToScaleByMagnitude()
        mapper.SetScaleArray("Velocity magnitude")
        mapper.SetScaleFactor(1.5 * gap / fastest)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.08, 0.09, 0.11)
        actor.GetProperty().SetLighting(not over_colors)
        actor.PickableOff()
        actor.flow_colored = not over_colors
        return actor

    def _lines(self) -> list[Any]:
        self.particles = None
        view = self.view
        if not self.is_result or not view.get_property("lines"):
            return []
        start = view.get_property("line_start")
        seeds = self.flow.seeds(start, max(2, int(view.get_property("line_count"))), self.plane)
        if not len(seeds):
            return []
        lines = self.flow.streamlines(seeds, both_ways=start != "Inlets")
        if not lines.GetNumberOfLines():
            return []
        # On the colors of a two-dimensional flow, lines with the same colors could not be seen. Beside a part with
        # colors they are plain, like smoke in a wind tunnel.
        on_colors = self.flow.flat_axis is not None and bool(view.get_property("plane_colors"))
        smoke = self._shows_smoke()
        color = (0.08, 0.10, 0.12) if on_colors else self._smoke_color() if smoke else (0.35, 0.50, 0.70)
        actor = _actor(lines, color, width=1.5 if on_colors or smoke else 2.5)
        look = actor.GetProperty()
        look.RenderLinesAsTubesOn()
        # In two dimensions they lie in the cut plane, which would hide parts of them.
        actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(0.0, -60000.0)
        actor.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
        look.SetAmbient(0.25)
        actor.flow_colored = self.field not in self.flow.wall_fields and not on_colors and not smoke
        self.particles = Particles(lines)
        return [actor, self.particles.actor]

    def _shows_smoke(self) -> bool:
        return (self.flow.flat_axis is None and bool(self.flow.payload.get("external")) and self._colors_walls()
                and self.view.get_property("walls") == "Solid")

    def _smoke_color(self) -> tuple[float, float, float]:
        dark = sum(self.viewer.renderer.GetBackground()) < 1.5
        return (0.80, 0.85, 0.90) if dark else (0.30, 0.36, 0.42)

    def _surface(self) -> list[Any]:
        view = self.view
        if not self.is_result or not view.get_property("surface"):
            return []
        surface = self.flow.isosurface(view.get_property("surface_field"), float(view.get_property("surface_value")))
        if not surface.GetNumberOfCells():
            return []
        actor = _actor(surface, (0.45, 0.62, 0.78))
        actor.GetProperty().SetOpacity(0.75)
        actor.flow_colored = self.field not in self.flow.wall_fields
        return [actor]

    def _outline(self) -> list[Any]:
        """The limits of the region around a part."""
        if not self.flow.payload.get("external") or self.flow.flat_axis is not None:
            return []
        box = vtk.vtkOutlineSource()
        box.SetBounds(*self.flow.bounds.ravel())
        box.Update()
        actor = _actor(box.GetOutput(), (0.55, 0.60, 0.66), lit=False)
        actor.PickableOff()
        actor.UseBoundsOff()  # the view is fitted to the part and what is around it
        return [actor]

    # -- colors ----------------------------------------------------------------------------
    def limits(self) -> tuple[float, float, str]:
        """``(low, high, note)`` of the color scale; the note names values beyond it."""
        low, high = self._scale_of.range(self.field)[:2]
        lowest, highest = self.flow.range(self.field)[2:]
        if self.view.get_property("scale") == "Custom":
            low, high = sorted((float(self.view.get_property("low")), float(self.view.get_property("high"))))
        if not high - low > 1e-9 * max(abs(low), abs(high), 1e-30):
            low, high = low - 0.5 * (abs(low) or 1.0) * 1e-3, high + 0.5 * (abs(high) or 1.0) * 1e-3
        reach = 1e-3 * (high - low)
        note = ""
        if lowest < low - reach or highest > high + reach:
            note = tr("from {low} to {high}", low=format_number(lowest), high=format_number(highest))
        return low, high, note

    def _color(self) -> None:
        if not self.is_result:
            self.viewer.legend.hide()
            return
        field, name = self.field, self.flow.array(self.field)
        low, high, note = self.limits()
        colors = result_colors(self.viewer._contour_bands, uniform=self.viewer._uniform_colors)
        shown = False
        for actor in (actor for layer in self._layers.values() for actor in layer):
            if not getattr(actor, "flow_colored", False):
                continue
            mapper = actor.GetMapper()
            mapper.ScalarVisibilityOn()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(name)
            mapper.SetScalarRange(low, high)
            if hasattr(mapper, "InterpolateScalarsBeforeMappingOn"):
                mapper.InterpolateScalarsBeforeMappingOn()
            mapper.SetLookupTable(colors)
            shown = True
        if shown:
            self.viewer._show_legend(field_title(field) + (f"\n{note}" if note else ""), low, high, colors)
        else:
            self.viewer.legend.hide()

    # -- pictures of the report ------------------------------------------------------------
    def pictures(self) -> list[tuple[str, str, dict[str, Any]]]:
        """Title, caption and settings of each picture: the current view, the other main fields and the mesh."""
        from .texts import field_name

        view = self.view
        place = tr("Cut plane {axis} = {place} mm", axis=view.get_property("plane_axis"),
                   place=format_number(float(view.get_property("plane_place"))))
        caption = place if view.get_property("plane") and self.flow.flat_axis is None else ""
        if not self.flow.payload["steady"]:
            caption = dotted(caption, tr("at {time} s", time=format_number(self.flow.time)))
        found = [(field_name(self.field), caption, {})]
        for field in ("Velocity", "Pressure", "Temperature"):
            if field != self.field and field in self.flow.fields:
                found.append((field_name(field), caption, {"field": field, "scale": "Automatic"}))
        found.append((tr("Mesh"), "" if self.flow.flat_axis is not None else place, {
            "field": self.flow.fields[0], "plane": True, "plane_mesh": True, "plane_colors": False, "arrows": False,
            "lines": False, "surface": False, "wall_colors": False}))
        return found

    def apply(self, values: dict[str, Any]) -> None:
        """Draw with these settings."""
        self.view.update(values)
        self._draw_layers(_LAYERS)

    # -- reading values --------------------------------------------------------------------
    def plane_values(self) -> dict[str, float]:
        """Means and the flow over the cut plane, if there is one."""
        if not (self.is_result and self.view.get_property("plane") and self.flow.flat_axis is None):
            return {}
        return self.flow.through(self.plane, self.view.axis)

    def _offer_values(self) -> None:
        viewer = self.viewer
        viewer._clear_result_extrema()
        if not self.is_result:
            return
        from .texts import field_name

        mesh, values = self.flow.probed(self.field)
        places, unit = mesh.p.T, self.flow.unit(self.field)
        nodes = np.arange(len(values))
        viewer._find_result_extrema(values, unit, places, nodes, nodes)
        viewer._set_probed_field(DrawnField(mesh, field_name(self.field), unit, values, places))
        viewer._btn_probe.show()

    def point_under(self, x: float, y: float) -> np.ndarray | None:
        """The nearest drawn point at a pixel."""
        start, end = self.viewer._ray(x, y)
        found = []
        for actor in (actor for layer in self._layers.values() for actor in layer):
            data = actor.GetMapper().GetInput()
            if not actor.GetPickable() or not actor.GetVisibility() or not data.IsA("vtkPolyData") or (
                    not data.GetNumberOfPolys()) or actor.GetProperty().GetOpacity() < 0.3:
                continue
            opened = actor.GetProperty().GetFrontfaceCulling()  # only its far side is drawn
            hit = self.viewer._surface_probe(data).first_hit(*((end, start) if opened else (start, end)))
            if hit is not None:
                found.append(np.asarray(hit[0], dtype=float))
        return min(found, key=lambda point: float(np.linalg.norm(point - start))) if found else None
