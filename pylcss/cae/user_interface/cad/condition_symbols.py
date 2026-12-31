# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Support and load symbols that keep their size on the screen.

Each symbol is a small shape along +x whose origin touches the model. Symbols of one shape and color
share one actor. Before every frame each symbol gets the length at which it looks equally large at
its distance, up to a fraction of the model size. A symbol is drawn twice: solid in the scene and
faint on top of it, so that symbols behind the part can be told apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

__all__ = ["ConditionSymbolLayer", "SYMBOL_PIXELS"]

# Length of each symbol in logical pixels.
SYMBOL_PIXELS = {
    "arrow": 56.0,
    "pull": 56.0,
    "pressure": 40.0,
    "suction": 40.0,
    "moment": 64.0,
    "rotation": 74.0,
    "stop": 30.0,
    "turn_stop": 34.0,
    "roller": 32.0,
    "spring": 44.0,
    "gap": 36.0,
    "bulb": 34.0,
    "wave": 40.0,
    "cube": 12.0,
}
# The longest symbol covers at most this part of the model's diagonal.
_MODEL_FRACTION = 0.20
_HIDDEN_OPACITY = 0.28
_FAINT_OPACITY = 0.35
_LABEL_HEIGHT = 19.0
_LABEL_CHARACTER = 8.6


def _tube(points, radius, sides=10):
    line = vtk.vtkPolyLineSource()
    line.SetNumberOfPoints(len(points))
    for index, point in enumerate(points):
        line.SetPoint(index, *(float(value) for value in point))
    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(line.GetOutputPort())
    tube.SetRadius(radius)
    tube.SetNumberOfSides(sides)
    tube.CappingOn()
    return tube


def _cone(tip, height, radius, direction=(1.0, 0.0, 0.0)):
    """A cone that ends in *tip* and points along *direction*."""
    direction = np.asarray(direction, dtype=float)
    cone = vtk.vtkConeSource()
    cone.SetResolution(22)
    cone.SetHeight(height)
    cone.SetRadius(radius)
    cone.SetDirection(*direction)
    cone.SetCenter(*(np.asarray(tip, dtype=float) - 0.5 * height * direction))
    return cone


def _sphere(center, radius):
    sphere = vtk.vtkSphereSource()
    sphere.SetCenter(*center)
    sphere.SetRadius(radius)
    sphere.SetThetaResolution(18)
    sphere.SetPhiResolution(12)
    return sphere


def _plate(x, radius, thickness=0.07):
    return _tube([(x, 0.0, 0.0), (x + thickness, 0.0, 0.0)], radius, sides=24)


def _shape(kind):
    """The parts of a symbol: length 1 along +x, origin on the model."""
    shaft, head, width = 0.035, 0.30, 0.105
    if kind == "arrow":  # pushes: the tip touches the model
        return [_tube([(-1, 0, 0), (-head, 0, 0)], shaft), _cone((0, 0, 0), head, width)]
    if kind == "pull":  # pulls: the tail touches the model
        return [_tube([(0, 0, 0), (1 - head, 0, 0)], shaft), _cone((1, 0, 0), head, width)]
    if kind == "pressure":
        return [_tube([(-1, 0, 0), (-0.36, 0, 0)], 0.045), _cone((0, 0, 0), 0.36, 0.14)]
    if kind == "suction":
        return [_tube([(0, 0, 0), (0.64, 0, 0)], 0.045), _cone((1, 0, 0), 0.36, 0.14)]
    if kind == "moment":  # two heads: a moment or rotation, right-hand rule
        return [_tube([(0, 0, 0), (0.52, 0, 0)], shaft),
                _cone((0.78, 0, 0), 0.26, width), _cone((1.0, 0, 0), 0.26, width)]
    if kind == "rotation":  # an arc about +x that turns with the right-hand rule
        angles = np.radians(np.linspace(0.0, 285.0, 48))
        radius = 0.42
        arc = [(0.0, radius * np.cos(a), radius * np.sin(a)) for a in angles]
        end = angles[-1]
        tangent = (0.0, -np.sin(end), np.cos(end))
        tip = np.asarray(arc[-1]) + 0.26 * np.asarray(tangent)
        return [_tube(arc, 0.032), _cone(tip, 0.28, 0.10, tangent),
                _tube([(-0.5, 0, 0), (0.24, 0, 0)], 0.022), _cone((0.5, 0, 0), 0.26, 0.085)]
    if kind == "stop":  # a held direction: the classic support triangle
        return [_cone((0, 0, 0), 0.72, 0.36, (-1, 0, 0)), _plate(0.74, 0.50, 0.12)]
    if kind == "turn_stop":  # a held rotation: two triangles in a row
        return [_cone((0.42, 0, 0), 0.34, 0.26, (-1, 0, 0)), _cone((0.68, 0, 0), 0.34, 0.26, (-1, 0, 0))]
    if kind == "roller":  # free to slide: the triangle stands on rollers
        return [_cone((0, 0, 0), 0.56, 0.32, (-1, 0, 0)),
                *(_sphere((0.68, 0.24 * np.cos(a), 0.24 * np.sin(a)), 0.12)
                  for a in np.radians((90.0, 210.0, 330.0))),
                _plate(0.82, 0.48, 0.08)]
    if kind == "spring":
        turns = np.linspace(0.0, 4.0 * 2.0 * np.pi, 72)
        coil = [(0.14 + 0.62 * t / turns[-1], 0.17 * np.cos(t), 0.17 * np.sin(t)) for t in turns]
        return [_tube([(0, 0, 0), (0.14, 0, 0), *coil, (0.76, 0, 0), (0.88, 0, 0)], 0.035),
                _plate(0.88, 0.34, 0.08)]
    if kind == "gap":  # touches only when pressed: the triangle stands off
        return [_cone((0.26, 0, 0), 0.50, 0.30, (-1, 0, 0)), _plate(0.78, 0.44, 0.10),
                _plate(0.0, 0.26, 0.05)]
    if kind == "bulb":
        return [_sphere((0.20, 0, 0), 0.20), _tube([(0.3, 0, 0), (0.95, 0, 0)], 0.09)]
    if kind == "wave":  # heat that passes the surface both ways
        x = np.linspace(0.0, 1.0, 40)
        return [_tube([(t, 0.12 * np.sin(4.0 * np.pi * t), s) for t in x], 0.035) for s in (-0.22, 0.0, 0.22)]
    if kind == "cube":
        cube = vtk.vtkCubeSource()
        return [cube]
    raise ValueError(f"Unknown symbol {kind!r}.")


_SHAPES: dict[str, vtk.vtkPolyData] = {}


def symbol_shape(kind):
    """The triangles of a symbol, built once."""
    if kind not in _SHAPES:
        joined = vtk.vtkAppendPolyData()
        for part in _shape(kind):
            joined.AddInputConnection(part.GetOutputPort())
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputConnection(joined.GetOutputPort())
        triangles.PassLinesOff()
        triangles.PassVertsOff()
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(triangles.GetOutputPort())
        normals.SetFeatureAngle(40.0)
        normals.Update()
        _SHAPES[kind] = normals.GetOutput()
    return _SHAPES[kind]


@dataclass
class _Group:
    """Every symbol of one shape and color."""

    kind: str
    points: np.ndarray
    directions: np.ndarray
    lifts: np.ndarray  # shift off the surface, in symbol lengths
    ratios: np.ndarray
    data: vtk.vtkPolyData = None
    owner: np.ndarray = None  # nearest point of the drawn result


class ConditionSymbolLayer:
    """Collects symbols and names, creates their actors and keeps their size."""

    def __init__(self):
        self._pending = {}
        self._groups = []
        self._labels = []
        self._surfaces = []
        self._state = None
        self._reference = None
        self._section = None, 0.0

    def has_symbols(self):
        return bool(self._groups)

    # -- collecting ------------------------------------------------------------
    def add(self, kind, points, directions, color, *, lift=None, ratio=1.0, on_top=False, faint=False):
        """Place symbols of *kind* at *points*, pointing along *directions*; *faint* for a load that is zero."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        directions = np.broadcast_to(np.asarray(directions, dtype=float), points.shape)
        if not len(points):
            return
        lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        lift = np.zeros_like(points) if lift is None else np.broadcast_to(np.asarray(lift, dtype=float), points.shape)
        ratios = np.broadcast_to(np.asarray(ratio, dtype=float), (len(points),))
        key = (kind, tuple(float(value) for value in color), bool(on_top), bool(faint))
        self._pending.setdefault(key, []).append(
            (points, directions / np.maximum(lengths, 1e-300), lift, ratios))

    def add_label(self, actor, points, shifts=(0.0, 0.0, 0.0), offset=(0.0, 0.0)):
        """Keep a name next to the first of *points* that a section leaves visible.

        *shifts* moves it along the model and *offset* across the screen, both in pixels.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        label = {"actor": actor, "points": points, "offset": offset, "owner": None,
                 "shifts": np.broadcast_to(np.asarray(shifts, dtype=float), points.shape)}
        self._labels.append(label)
        return label

    def move_label(self, label, point):
        label["points"] = np.asarray(point, dtype=float).reshape(1, 3)
        self._state = None

    def add_surface(self, data):
        """Let the points of a painted face follow a deformed result."""
        self._surfaces.append({"data": data, "owner": None,
                               "points": np.array(vtk_to_numpy(data.GetPoints().GetData()), dtype=float)})

    def build(self):
        """Create the actors: (actor, drawn on top of the scene) pairs."""
        props = []
        for (kind, color, on_top, faint), parts in self._pending.items():
            group = _Group(kind, *(np.concatenate([part[i] for part in parts]) for i in range(4)))
            data = vtk.vtkPolyData()
            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(group.points, deep=True, array_type=vtk.VTK_DOUBLE))
            data.SetPoints(points)
            for name, values in (("direction", group.directions), ("size", np.ones(len(group.points)))):
                array = numpy_to_vtk(np.ascontiguousarray(values), deep=True, array_type=vtk.VTK_DOUBLE)
                array.SetName(name)
                data.GetPointData().AddArray(array)
            group.data = data
            glyph = vtk.vtkGlyph3D()
            glyph.SetInputData(data)
            glyph.SetSourceData(symbol_shape(kind))
            glyph.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "size")
            glyph.SetInputArrayToProcess(1, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "direction")
            glyph.SetScaleModeToScaleByScalar()
            glyph.SetVectorModeToUseVector()
            glyph.OrientOn()
            glyph.ScalingOn()
            glyph.SetScaleFactor(1.0)
            for foreground in ((True,) if on_top else (False, True)):
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(glyph.GetOutputPort())
                mapper.ScalarVisibilityOff()
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.PickableOff()
                actor.UseBoundsOff()
                look = actor.GetProperty()
                look.SetColor(*color)
                look.SetAmbient(0.72)
                look.SetDiffuse(0.34)
                look.SetSpecular(0.0)
                look.SetOpacity((_FAINT_OPACITY if faint else 1.0) * (
                    _HIDDEN_OPACITY if foreground and not on_top else 1.0))
                props.append((actor, foreground))
            self._groups.append(group)
        self._pending = {}
        return props

    # -- following the camera ----------------------------------------------------
    @staticmethod
    def _camera_state(camera, height, ratio):
        return (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(), camera.GetViewAngle(),
                camera.GetParallelProjection(), camera.GetParallelScale(), camera.GetWindowCenter(),
                height, ratio)

    @staticmethod
    def _world_per_pixel(points, camera, height):
        """World length of one logical pixel at each point."""
        if camera.GetParallelProjection():
            return np.full(len(points), 2.0 * camera.GetParallelScale() / height)
        depth = (points - np.asarray(camera.GetPosition())) @ np.asarray(camera.GetDirectionOfProjection())
        depth = np.maximum(depth, 1e-3 * max(camera.GetDistance(), 1e-12))
        return 2.0 * np.tan(np.radians(0.5 * camera.GetViewAngle())) * depth / height

    def _moved(self, item, points, result):
        """Points carried along by the drawn deformation of a result."""
        if result is None:
            return points
        base, displacement, factor = result
        if item is None:
            return points
        owner = item["owner"] if isinstance(item, dict) else item.owner
        if owner is None or self._reference is not base:
            from scipy.spatial import cKDTree

            if self._reference is not base:
                self._reference = base
                self._tree = cKDTree(base)
                for group in self._groups:
                    group.owner = None
                for other in (*self._labels, *self._surfaces):
                    other["owner"] = None
            owner = self._tree.query(np.atleast_2d(points))[1]
            if isinstance(item, dict):
                item["owner"] = owner
            else:
                item.owner = owner
        return points + (factor * displacement[owner]).reshape(np.shape(points))

    def update(self, camera, height, ratio, diagonal, result=None, *, viewport=None, section=None):
        """Resize and place everything for the coming frame.

        *height* is the view height in logical pixels, *ratio* the display
        scale. *result* holds the points, the displacement and the factor of a
        deformed shape that is on screen, *section* the origin and the normal of the plane
        that cuts the model; symbols on the side taken away are not drawn.
        """
        height = max(float(height), 1.0)
        section = None if section is None else (tuple(section[0]), tuple(section[1]))
        self._section = section, 1e-6 * float(diagonal)
        state = (self._camera_state(camera, height, ratio), viewport, round(float(diagonal), 9), section,
                 tuple(label["actor"].GetVisibility() for label in self._labels),
                 None if result is None else (id(result[0]), id(result[1]), round(float(result[2]), 5)))
        if state == self._state:
            return
        self._state = state
        limit = _MODEL_FRACTION * max(float(diagonal), 1e-12) / max(SYMBOL_PIXELS.values())
        for group in self._groups:
            points = self._moved(group, group.points, result)
            unit = np.minimum(self._world_per_pixel(points, camera, height), limit)
            size = SYMBOL_PIXELS[group.kind] * unit * group.ratios * self._is_shown(points)
            vtk_to_numpy(group.data.GetPoints().GetData())[:] = points + group.lifts * size[:, None]
            array = group.data.GetPointData().GetArray("size")
            vtk_to_numpy(array)[:] = size
            array.Modified()
            group.data.GetPoints().Modified()
            group.data.Modified()
        for surface in self._surfaces:
            if result is None and surface["owner"] is None:
                continue
            vtk_to_numpy(surface["data"].GetPoints().GetData())[:] = self._moved(
                surface, surface["points"], result)
            surface["data"].GetPoints().Modified()
            surface["data"].Modified()
        self._place_labels(camera, height, ratio, limit, result, viewport)

    def _is_shown(self, points):
        """Whether points lie on the side of the section that is drawn."""
        section, slack = self._section
        if section is None:
            return np.ones(np.shape(points)[:-1], dtype=bool)
        return (points - np.asarray(section[0])) @ np.asarray(section[1]) >= -slack

    def _place_labels(self, camera, height, ratio, limit, result, viewport):
        """Put each name past its symbol and move names apart that would overlap."""
        if not self._labels:
            return
        width = float(viewport or height)
        projection = camera.GetCompositeProjectionTransformMatrix(width / height, -1.0, 1.0)
        projection = np.array([[projection.GetElement(i, j) for j in range(4)] for i in range(4)])
        taken = []
        for label in self._labels:
            if not label["actor"].GetVisibility():
                continue
            points = self._moved(label, label["points"], result)
            shown = np.flatnonzero(self._is_shown(points))
            depth = 0.0
            if len(shown):
                point = points[shown[0]]
                unit = float(min(self._world_per_pixel(point[None], camera, height)[0], limit))
                x, y, _, depth = projection @ np.append(point + label["shifts"][shown[0]] * unit, 1.0)
            if depth <= 0.0:
                label["actor"].SetPosition(-1e4, -1e4)
                continue
            x = 0.5 * width * (1.0 + x / depth) + label["offset"][0]
            y = 0.5 * height * (1.0 + y / depth) + label["offset"][1]
            half = 0.5 * _LABEL_CHARACTER * len(label["actor"].GetInput()) + 3.0
            if 0.0 < x < width and 0.0 < y < height:
                # Names stay whole; a symbol at the edge would lose its name.
                x = min(max(x, half + 4.0), max(width - half - 4.0, half + 4.0))
                y = min(max(y, _LABEL_HEIGHT), height - _LABEL_HEIGHT)
            for _ in range(len(taken) + 1):
                clash = next((other for other in taken if abs(other[0] - x) < other[2] + half
                              and abs(other[1] - y) < _LABEL_HEIGHT), None)
                if clash is None:
                    break
                y = clash[1] + _LABEL_HEIGHT + 1.0
            taken.append((x, y, half))
            label["actor"].SetPosition(round(x * ratio), round(y * ratio))
