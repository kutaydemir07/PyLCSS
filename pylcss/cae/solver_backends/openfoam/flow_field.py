# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What can be seen in a solution: cut planes, streamlines, arrows, isosurfaces and values at points.

Lengths are in mm, as in the CAD model, and velocities in m/s; the time along a streamline is in ms.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..base import SolverBackendError
from .solution import SCALAR_UNITS, grid_of, surface_of

__all__ = ["AXES", "WALL_FIELDS", "FlowField", "FlowMesh", "surface_area"]

AXES = {"X": 0, "Y": 1, "Z": 2}
WALL_FIELDS = ("Wall shear stress", "y+", "Heat flux")
_COMPONENTS = {f"Velocity {axis}": number for axis, number in AXES.items()}
_FROM_GRADIENT = ("Vorticity", "Q-criterion")
_UNITS = {**SCALAR_UNITS, **dict.fromkeys(_COMPONENTS, "m/s"), "Q-criterion": "1/s²"}


def _arrays(data: Any) -> set[str]:
    points = data.GetPointData()
    return {points.GetArrayName(index) for index in range(points.GetNumberOfArrays())}


def _numpy(data: Any, name: str) -> np.ndarray:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    return vtk_to_numpy(data.GetPointData().GetArray(name))


def _add(data: Any, name: str, values: np.ndarray) -> None:
    from vtkmodules.util.numpy_support import numpy_to_vtk

    array = numpy_to_vtk(np.ascontiguousarray(values, dtype=np.float32), deep=True)
    array.SetName(name)
    data.GetPointData().AddArray(array)


def _places(data: Any) -> np.ndarray:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    points = data.GetPoints()
    return vtk_to_numpy(points.GetData()).astype(float) if points is not None else np.empty((0, 3))


def _triangles(surface: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(corners, areas)`` of a surface cut into triangles."""
    import vtk
    from vtkmodules.util.numpy_support import vtk_to_numpy

    cutter = vtk.vtkTriangleFilter()
    cutter.SetInputData(surface)
    cutter.PassLinesOff()
    cutter.PassVertsOff()
    cutter.Update()
    output = cutter.GetOutput()
    if not output.GetNumberOfPolys():
        return np.empty((0, 3), dtype=np.int64), np.empty(0)
    corners = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    places = _places(output)[corners]
    return corners, 0.5 * np.linalg.norm(np.cross(places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]), axis=1)


def surface_area(surface: Any) -> float:
    return float(_triangles(surface)[1].sum())


def _spread_evenly(places: np.ndarray, count: int) -> np.ndarray:
    """Which *count* of the points are as far from each other as possible."""
    if len(places) <= count:
        return np.arange(len(places))
    chosen = [int(np.argmin(np.linalg.norm(places - places.mean(axis=0), axis=1)))]
    away = np.full(len(places), np.inf)
    for _ in range(count - 1):
        away = np.minimum(away, np.einsum("ij,ij->i", places - places[chosen[-1]], places - places[chosen[-1]]))
        chosen.append(int(away.argmax()))
    return np.array(chosen)


def _points_on(surface: Any, count: int) -> tuple[np.ndarray, np.ndarray]:
    """About *count* points spread evenly over a surface, not on its rim, and the normals there."""
    corners, areas = _triangles(surface)
    if not areas.sum() > 0.0:
        return np.empty((0, 3)), np.empty((0, 3))
    draw = np.random.default_rng(1)
    rows = draw.choice(len(areas), size=30 * count, p=areas / areas.sum())
    shares = draw.dirichlet((1.0, 1.0, 1.0), size=len(rows))
    corners = _places(surface)[corners[rows]]
    places = np.einsum("ij,ijk->ik", shares, corners)
    chosen = _spread_evenly(places, count)
    normals = np.cross(corners[chosen, 1] - corners[chosen, 0], corners[chosen, 2] - corners[chosen, 0])
    return places[chosen], normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)


class FlowMesh:
    """The points of a drawn mesh and the search for the cell around a place, for the Probe tool."""

    def __init__(self, data: Any) -> None:
        self.data = data
        self.p = _places(data).T

    @cached_property
    def _locator(self) -> Any:
        import vtk

        locator = vtk.vtkStaticCellLocator()
        locator.SetDataSet(self.data)
        locator.BuildLocator()
        return locator

    def shares(self, point: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """The points of the cell around *point* and their shares in its value, or None beside the mesh."""
        import vtk

        from ..vtk_grid import cell_shares

        cell, closest = vtk.vtkGenericCell(), [0.0] * 3
        number, part, distance = vtk.mutable(-1), vtk.mutable(0), vtk.mutable(0.0)
        self._locator.FindClosestPoint([float(value) for value in point], closest, cell, number, part, distance)
        if int(number) < 0 or float(distance) > (2e-3 * self.data.GetLength()) ** 2:
            return None
        return cell_shares(cell, closest)

    def read(self, values: np.ndarray, places: np.ndarray) -> np.ndarray:
        """Values at *places*; one beside the mesh is nan."""
        found = []
        for place in np.asarray(places, dtype=float).reshape(-1, 3):
            shares = self.shares(place)
            found.append(np.nan if shares is None else float(shares[1] @ values[shares[0]]))
        return np.asarray(found, dtype=float)


class FlowField:
    """A solution with the views of it. Fields that need the gradient are calculated when they are asked for."""

    def __init__(self, payload: dict[str, Any], solution: dict[str, Any] | None = None) -> None:
        self.payload = payload
        self.solution = payload["solution"] if solution is None else solution
        self.grid = grid_of(self.solution)
        self.patches = {name: surface_of(self.solution, name) for name in self.solution["patches"]}
        self.bounds = np.asarray(self.grid.GetBounds()).reshape(3, 2)
        flat = payload.get("flat_axis")
        self.flat_axis = None if flat is None else int(flat)
        reference = payload.get("reference") or {}
        self._dynamic = 0.5 * float(payload.get("rho") or 0.0) * float(reference.get("speed") or 0.0) ** 2
        for data in (self.grid, *self.patches.values()):
            self._add_simple_fields(data)

    def _add_simple_fields(self, data: Any) -> None:
        names = _arrays(data)
        if "Velocity" in names:
            velocity = _numpy(data, "Velocity")
            for name, axis in _COMPONENTS.items():
                _add(data, name, velocity[:, axis])
        if "Pressure" in names and self.payload.get("external") and self._dynamic > 0.0:
            _add(data, "Pressure coefficient", _numpy(data, "Pressure") / self._dynamic)

    # -- fields ----------------------------------------------------------------------------
    @property
    def time(self) -> float:
        return float(self.solution["time"])

    @cached_property
    def fields(self) -> tuple[str, ...]:
        """The fields of the fluid that can be drawn."""
        names = _arrays(self.grid)
        order = ("Velocity", *_COMPONENTS, "Pressure", "Total pressure", "Pressure coefficient", "Temperature",
                 "Turbulent kinetic energy", "Turbulent viscosity", "Specific dissipation rate", "Dissipation rate")
        kept = [name for name in order if name in names]
        if self.flat_axis is not None:
            kept = [name for name in kept if _COMPONENTS.get(name) != self.flat_axis]
        return (*kept, *(_FROM_GRADIENT if "Velocity" in names else ()))

    @cached_property
    def wall_fields(self) -> tuple[str, ...]:
        """The fields that only the walls have."""
        names = set().union(*(_arrays(self.patches[name]) for name in self.walls)) if self.walls else set()
        return tuple(name for name in WALL_FIELDS if name in names)

    @cached_property
    def walls(self) -> tuple[str, ...]:
        """The patches that belong to the part; the sides of the region around it do not."""
        kinds = self.payload.get("patches") or {}
        return tuple(name for name in self.patches if kinds.get(name, {}).get("kind") == "wall"
                     and not kinds[name].get("outer"))

    def patches_of(self, *kinds: str) -> tuple[str, ...]:
        known = self.payload.get("patches") or {}
        return tuple(name for name in self.patches if known.get(name, {}).get("kind") in kinds)

    @staticmethod
    def unit(field: str) -> str:
        return _UNITS.get(field, "")

    @staticmethod
    def array(field: str) -> str:
        """The scalar array of a field; of the velocity it is the speed."""
        return "Velocity magnitude" if field == "Velocity" else field

    def prepare(self, field: str) -> str:
        """Calculate *field* if it is not there yet, and return the name of its scalar array."""
        if field in _FROM_GRADIENT and field not in _arrays(self.grid):
            self._add_gradients()
        return self.array(field)

    def _add_gradients(self) -> None:
        import vtk

        gradient = vtk.vtkGradientFilter()
        gradient.SetInputData(self.grid)
        gradient.SetInputScalars(vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "Velocity")
        gradient.ComputeGradientOff()
        gradient.ComputeVorticityOn()
        gradient.ComputeQCriterionOn()
        gradient.SetVorticityArrayName("spin")
        gradient.SetQCriterionArrayName("Q")
        gradient.Update()
        found = gradient.GetOutput()
        # The coordinates are in mm.
        _add(self.grid, "Vorticity", 1e3 * np.linalg.norm(_numpy(found, "spin"), axis=1))
        _add(self.grid, "Q-criterion", 1e6 * _numpy(found, "Q"))

    def values(self, field: str) -> np.ndarray:
        """The values at the points of the fluid, or at those of the walls for a field that only they have."""
        name = self.prepare(field)
        if field in self.wall_fields:
            return np.concatenate([_numpy(self.patches[wall], name) for wall in self.walls])
        return _numpy(self.grid, name)

    def range(self, field: str) -> tuple[float, float, float, float]:
        """``(low, high, lowest, highest)``: a color scale without outliers, and the true limits."""
        values = self.values(field)
        values = values[np.isfinite(values)]
        if not len(values):
            return 0.0, 1.0, 0.0, 1.0
        lowest, highest = float(values.min()), float(values.max())
        low, high = (float(value) for value in np.percentile(values, (0.2, 99.8)))
        # A few cells at a sharp edge would take most of the colors.
        spread = highest - lowest
        low = low if low - lowest > 0.15 * spread else lowest
        high = high if highest - high > 0.15 * spread else highest
        return low, high, lowest, highest

    def write_vtu(self, path: Path) -> None:
        """Save the cells with all fields for ParaView and other programs, in m and SI units."""
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk

        copy, points = vtk.vtkUnstructuredGrid(), vtk.vtkPoints()
        copy.ShallowCopy(self.grid)
        points.SetData(numpy_to_vtk((1e-3 * _places(self.grid)).astype(np.float32), deep=True))
        copy.SetPoints(points)
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(copy)
        if not writer.Write():
            raise OSError(f"{Path(path).name} could not be written.")

    # -- cut planes ------------------------------------------------------------------------
    @cached_property
    def surroundings(self) -> np.ndarray:
        """``(low, high)`` along each axis of what a view shows at first.

        Around a part that is the part with the beginning of its wake, because the region reaches much further.
        """
        if not (self.payload.get("external") and self.walls):
            return self.bounds
        low, high = self._part_bounds()
        stream = np.asarray((self.payload.get("reference") or {}).get("stream") or (1.0, 0.0, 0.0), dtype=float)
        size = high - low
        if self.flat_axis is not None:
            size[self.flat_axis] = 0.0
        along = float(size @ np.abs(stream))
        across = float((size * (1.0 - np.abs(stream))).max())
        wake = 5.0 if self.flat_axis is not None else 2.0  # vortices behind a cylinder stay visible much longer
        beside = max(0.25 * along, across) if self.flat_axis is not None else max(0.15 * along, 0.5 * across)
        behind = max(0.5 * along, wake * across)
        reach = np.maximum((behind - beside) * stream, 0.0), np.maximum((beside - behind) * stream, 0.0)
        found = np.column_stack((low - beside - reach[1], high + beside + reach[0]))
        return np.clip(found, self.bounds[:, :1], self.bounds[:, 1:])

    def _part_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = np.array([self.patches[name].GetBounds() for name in self.walls]).reshape(-1, 3, 2)
        return bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0)

    def _within(self, axis: int, place: float) -> float:
        """The place, not on the very edge of the region, where a plane would miss some of the cells."""
        low, high = self.bounds[axis]
        edge = 1e-5 * (high - low)
        return float(np.clip(place, low + edge, high - edge))

    def middle(self, axis: int) -> float:
        """Where a plane across *axis* shows most: on a symmetry plane, through the part, or the middle of the region."""
        for name in self.patches_of("symmetry"):
            low, high = np.asarray(self.patches[name].GetBounds()).reshape(3, 2)[axis]
            if high - low < 1e-6 * float(np.ptp(self.bounds, axis=1).max()):
                return self._within(axis, 0.5 * (low + high))
        if self.payload.get("external") and self.walls:
            low, high = (corner[axis] for corner in self._part_bounds())
        else:
            low, high = self.bounds[axis]
        return self._within(axis, 0.5 * (low + high))

    def cut(self, axis: int, place: float) -> Any:
        """The fluid on the plane across *axis* at *place*, with all fields."""
        import vtk

        origin, normal = [0.0] * 3, [0.0] * 3
        origin[axis], normal[axis] = self._within(axis, place), 1.0
        plane = vtk.vtkPlane()
        plane.SetOrigin(origin)
        plane.SetNormal(normal)
        cutter = vtk.vtkPlaneCutter()
        cutter.SetInputData(self.grid)
        cutter.SetPlane(plane)
        cutter.ComputeNormalsOff()
        cutter.InterpolateAttributesOn()
        cutter.Update()
        output = cutter.GetOutputDataObject(0)
        if output.IsA("vtkPolyData"):
            return output
        joined = vtk.vtkAppendPolyData()  # one piece per thread
        for index in range(output.GetNumberOfPartitions()):
            joined.AddInputData(output.GetPartition(index))
        joined.Update()
        return joined.GetOutput()

    def near_the_part(self, surface: Any) -> Any:
        """What is worth drawing of a cut plane or of streamlines. Far away from a part the flow is uniform."""
        import vtk

        if self.flat_axis is not None or not (self.payload.get("external") and self.walls):
            return surface
        for axis, limits in enumerate(self.surroundings):
            for limit, sign in zip(limits, (1.0, -1.0)):
                plane = vtk.vtkPlane()
                plane.SetOrigin(*(limit if other == axis else 0.0 for other in range(3)))
                plane.SetNormal(*(sign if other == axis else 0.0 for other in range(3)))
                clip = vtk.vtkClipPolyData()
                clip.SetInputData(surface)
                clip.SetClipFunction(plane)
                clip.Update()
                surface = clip.GetOutput()
        return surface

    def through(self, surface: Any, axis: int) -> dict[str, float]:
        """Area in mm², volume flow in m³/s and the means over a cut plane."""
        corners, areas = _triangles(surface)
        area = float(areas.sum())
        if not area > 0.0:
            return {}

        def mean(name: str) -> float:
            return float(areas @ _numpy(surface, name)[corners].mean(axis=1)) / area

        found = {"area": area, "speed": mean("Velocity magnitude"), "pressure": mean("Pressure"),
                 "flow": 1e-6 * area * mean(f"Velocity {'XYZ'[axis]}")}
        if "Temperature" in _arrays(surface):
            found["temperature"] = mean("Temperature")
        return found

    def mesh_lines(self, axis: int, place: float) -> Any:
        """The faces of the mesh where the plane cuts them, as lines."""
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

        from .polymesh import mesh_faces

        folder = Path(self.payload["work_dir"])
        if not (folder / "constant/polyMesh/faces").is_file():
            raise SolverBackendError("The case folder of this run is gone. Run the study again to see the mesh inside.")
        points, starts, corners = mesh_faces(folder)
        points = 1000.0 * points
        side = points[:, axis] - self._within(axis, place)
        side[side == 0.0] = 1e-9
        following = np.arange(1, len(corners) + 1)
        following[starts[1:] - 1] = starts[:-1]
        first, second = corners, corners[following]
        crossed = np.flatnonzero((side[first] > 0.0) != (side[second] > 0.0))
        share = side[first[crossed]] / (side[first[crossed]] - side[second[crossed]])
        places = points[first[crossed]] + share[:, None] * (points[second[crossed]] - points[first[crossed]])
        # A plane crosses the edge of a face twice, one after the other.
        count = 2 * (len(places) // 2)
        lines = vtk.vtkCellArray()
        lines.SetData(numpy_to_vtkIdTypeArray(np.arange(0, count + 1, 2, dtype=np.int64), deep=True),
                      numpy_to_vtkIdTypeArray(np.arange(count, dtype=np.int64), deep=True))
        kept = vtk.vtkPoints()
        kept.SetData(numpy_to_vtk(places[:count].astype(np.float32), deep=True))
        drawn = vtk.vtkPolyData()
        drawn.SetPoints(kept)
        drawn.SetLines(lines)
        return drawn

    # -- streamlines -----------------------------------------------------------------------
    @cached_property
    def seed_places(self) -> tuple[str, ...]:
        """Where streamlines can start."""
        kinds = ["Around the part"] if self.payload.get("external") else []
        if self.patches_of("inlet", "opening"):
            kinds.append("Inlets")
        return (*kinds, "Cut plane", "Whole region")

    def seeds(self, place: str, count: int, plane: Any = None) -> np.ndarray:
        """About *count* points where streamlines start."""
        if place == "Cut plane" and plane is not None:
            if not self.payload.get("external"):
                return _points_on(plane, count)[0]
            axis = int(np.argmin(np.ptp(np.asarray(plane.GetBounds()).reshape(3, 2), axis=1)))
            return _places(self.arrows(plane, axis, count)[0])
        if place == "Inlets":
            surfaces = [self.patches[name] for name in self.patches_of("inlet", "opening")]
            areas = np.array([_triangles(surface)[1].sum() for surface in surfaces])
            shares = np.maximum(1, np.round(count * areas / max(areas.sum(), 1e-30))).astype(int)
            return self._inward(np.vstack([_points_on(surface, int(share))[0] for surface, share in zip(surfaces, shares)]))
        if place == "Around the part" and self.walls:
            return self._rake(count) if self.flat_axis is not None else self._beside_the_part(count)
        draw = np.random.default_rng(1).random((40 * count, 3))
        inside = self._inside(self.surroundings[:, 0] + draw * np.ptp(self.surroundings, axis=1))
        return inside[_spread_evenly(inside, count)]

    def _inward(self, places: np.ndarray) -> np.ndarray:
        """Move the points from a face of the region a little into it."""
        middle = self.bounds.mean(axis=1)
        return places + 1e-4 * (middle - places)

    def _inside(self, places: np.ndarray) -> np.ndarray:
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        if self.flat_axis is not None:
            places[:, self.flat_axis] = self.middle(self.flat_axis)
        asked, points = vtk.vtkPolyData(), vtk.vtkPoints()
        points.SetData(numpy_to_vtk(places, deep=True))
        asked.SetPoints(points)
        probe = vtk.vtkProbeFilter()
        probe.SetInputData(asked)
        probe.SetSourceData(self.grid)
        probe.PassPointArraysOff()
        probe.Update()
        return places[vtk_to_numpy(probe.GetOutput().GetPointData().GetArray(probe.GetValidPointMaskArrayName())) > 0]

    def _beside_the_part(self, count: int) -> np.ndarray:
        """Points just off the surface of the part. The lines through them follow it and show its wake."""
        import vtk

        joined = vtk.vtkAppendPolyData()
        for name in self.walls:
            joined.AddInputData(self.patches[name])
        joined.Update()
        places, normals = _points_on(joined.GetOutput(), count)
        low, high = self._part_bounds()
        away = 0.03 * float(np.sort(high - low)[1])
        return self._inside(np.vstack((places + away * normals, places - away * normals)))

    def _rake(self, count: int) -> np.ndarray:
        """Points on a line in front of the part, a little longer than the part is high."""
        stream = np.asarray((self.payload.get("reference") or {}).get("stream") or (1.0, 0.0, 0.0), dtype=float)
        low, high = self._part_bounds()
        middle, size = 0.5 * (low + high), high - low
        axis = int(np.abs(stream).argmax())
        other = next(other for other in range(3) if other not in (axis, self.flat_axis))
        spread = np.array([max(0.75 * size[other], 0.15 * size.max()) for other in range(3)])
        reach = np.ptp(self.bounds, axis=1)  # a ground or symmetry plane can be close to the part
        first, last = self.bounds[:, 0] + 1e-3 * reach, self.bounds[:, 1] - 1e-3 * reach
        begin, end = np.maximum(middle - spread, first), np.minimum(middle + spread, last)
        start = np.clip(middle - stream * (0.5 * abs(stream) @ size + 0.4 * size.max()), first, last)
        places = np.tile(start, (max(count, 2), 1))
        places[:, other] = np.linspace(begin[other], end[other], len(places))
        return self._inside(places)

    def streamlines(self, seeds: np.ndarray, *, both_ways: bool) -> Any:
        """The paths of massless particles through *seeds* in the velocity field of this moment."""
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk

        source, points = vtk.vtkPolyData(), vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.asarray(seeds, dtype=float).reshape(-1, 3), deep=True))
        source.SetPoints(points)
        speed = float(np.max(_numpy(self.grid, "Velocity magnitude"), initial=0.0))
        length = float(np.linalg.norm(np.ptp(self.bounds, axis=1)))
        tracer = vtk.vtkStreamTracer()
        tracer.SetInputData(self.grid)
        tracer.SetSourceData(source)
        tracer.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "Velocity")
        tracer.SetIntegratorTypeToRungeKutta45()
        tracer.SetInterpolatorTypeToCellLocator()
        tracer.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
        tracer.SetInitialIntegrationStep(0.3)
        tracer.SetMinimumIntegrationStep(0.02)
        tracer.SetMaximumIntegrationStep(1.0)
        tracer.SetMaximumPropagation(8.0 * length)
        tracer.SetMaximumNumberOfSteps(3000)
        tracer.SetTerminalSpeed(1e-6 * speed)
        tracer.SetComputeVorticity(False)
        tracer.SetIntegrationDirection(
            vtk.vtkStreamTracer.BOTH if both_ways else vtk.vtkStreamTracer.FORWARD)
        tracer.Update()
        return self._near_the_part(tracer.GetOutput())

    def _near_the_part(self, lines: Any) -> Any:
        """The pieces of streamlines around a part. Beyond them the flow is uniform."""
        import vtk
        from vtkmodules.util.numpy_support import vtk_to_numpy

        if self.flat_axis is not None or not (self.payload.get("external") and self.walls) or not lines.GetNumberOfLines():
            return lines
        places = _places(lines)
        shown = np.all((places >= self.surroundings[:, 0]) & (places <= self.surroundings[:, 1]), axis=1)
        cells = lines.GetLines()
        points, starts = vtk_to_numpy(cells.GetConnectivityArray()), vtk_to_numpy(cells.GetOffsetsArray())
        kept = vtk.vtkCellArray()
        for begin, end in zip(starts[:-1], starts[1:]):
            line = points[begin:end]
            for piece in np.split(line, np.flatnonzero(np.diff(shown[line].astype(int))) + 1):
                if len(piece) > 1 and shown[piece[0]]:
                    kept.InsertNextCell(len(piece), piece.tolist())
        found = vtk.vtkPolyData()
        found.SetPoints(lines.GetPoints())
        found.GetPointData().ShallowCopy(lines.GetPointData())
        found.SetLines(kept)
        clean = vtk.vtkCleanPolyData()  # leaves out the points of the other pieces
        clean.PointMergingOff()
        clean.SetInputData(found)
        clean.Update()
        return clean.GetOutput()

    # -- arrows and isosurfaces ------------------------------------------------------------
    def arrows(self, plane: Any, axis: int, count: int) -> tuple[Any, float]:
        """About *count* evenly spaced points on a cut plane with their values, and the distance between them."""
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk

        bounds = np.asarray(plane.GetBounds()).reshape(3, 2)
        first, second = (other for other in range(3) if other != axis)
        area = float(_triangles(plane)[1].sum())
        if not area > 0.0:
            return None, 0.0
        if self.payload.get("external"):
            low = np.maximum(bounds[:, 0], self.surroundings[:, 0])
            high = np.maximum(np.minimum(bounds[:, 1], self.surroundings[:, 1]), low)
            bounds = np.column_stack((low, high))
            area = float(np.prod(np.delete(high - low, axis)))
            if not area > 0.0:
                return None, 0.0
        gap = (area / count) ** 0.5
        rows = [np.arange(bounds[other, 0] + 0.5 * gap, bounds[other, 1], gap) for other in (first, second)]
        rows = [row if len(row) else bounds[other].mean(keepdims=True) for row, other in zip(rows, (first, second))]
        across, along = (part.ravel() for part in np.meshgrid(*rows, indexing="ij"))
        places = np.zeros((len(across), 3), dtype=np.float32)
        places[:, axis], places[:, first], places[:, second] = bounds[axis].mean(), across, along
        asked, points = vtk.vtkPolyData(), vtk.vtkPoints()
        points.SetData(numpy_to_vtk(places, deep=True))
        asked.SetPoints(points)
        probe = vtk.vtkProbeFilter()
        probe.SetInputData(asked)
        probe.SetSourceData(plane)
        probe.ComputeToleranceOff()
        probe.SetTolerance(1e-3 * gap)
        probe.Update()
        kept = vtk.vtkThresholdPoints()
        kept.SetInputData(probe.GetOutput())
        kept.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, probe.GetValidPointMaskArrayName())
        kept.ThresholdByUpper(0.5)
        kept.Update()
        return kept.GetOutput(), gap

    def isosurface(self, field: str, value: float) -> Any:
        """The surface on which *field* has *value*."""
        import vtk

        name = self.prepare(field)
        self.grid.GetPointData().SetActiveScalars(name)
        contour = vtk.vtkContour3DLinearGrid()
        contour.SetInputData(self.grid)
        contour.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, name)
        contour.SetValue(0, float(value))
        contour.MergePointsOn()
        contour.InterpolateAttributesOn()
        contour.ComputeNormalsOn()
        contour.Update()
        return contour.GetOutput()

    # -- reading ---------------------------------------------------------------------------
    def probed(self, field: str) -> tuple[FlowMesh, np.ndarray]:
        """The mesh and the values that the Probe tool reads for *field*."""
        name = self.prepare(field)
        if field not in self.wall_fields:
            return FlowMesh(self.grid), _numpy(self.grid, name).astype(float)
        import vtk

        joined = vtk.vtkAppendPolyData()
        for wall in self.walls:
            joined.AddInputData(self.patches[wall])
        joined.Update()
        surface = joined.GetOutput()
        return FlowMesh(surface), _numpy(surface, name).astype(float)
