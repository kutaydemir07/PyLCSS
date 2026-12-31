# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The fields of a finished run: read from the case folder, kept as plain arrays, and drawn with VTK.

OpenFOAM stores one value per cell. For smooth contours the values are brought to the mesh points, and
the points on a wall or opening take the value of the boundary, so that the velocity is zero at a wall.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..base import SolverBackendError
from .fluids import ABSOLUTE_ZERO, ATMOSPHERE
from .mesh import FRONT_BACK

__all__ = ["SCALAR_UNITS", "VECTOR_FIELDS", "grid_of", "read_mesh", "read_solution", "stored_times", "surface_of"]

# Name in the results, its file, and the factor and offset to the shown unit; "rho" is the density.
_FLUID_FIELDS = (
    ("Velocity", "U", 1.0, 0.0),
    ("Temperature", "T", 1.0, ABSOLUTE_ZERO),
    ("Turbulent kinetic energy", "k", 1.0, 0.0),
    ("Specific dissipation rate", "omega", 1.0, 0.0),
    ("Dissipation rate", "epsilon", 1.0, 0.0),
    ("Turbulent viscosity", "nut", 1.0, 0.0),
)
_WALL_FIELDS = (("Wall shear stress", "wallShearStress"), ("y+", "yPlus"), ("Heat flux", "wallHeatFlux"))
VECTOR_FIELDS = frozenset({"Velocity"})
SCALAR_UNITS = {
    "Velocity": "m/s", "Pressure": "Pa", "Total pressure": "Pa", "Pressure coefficient": "", "Temperature": "°C",
    "Turbulent kinetic energy": "m²/s²", "Specific dissipation rate": "1/s", "Dissipation rate": "m²/s³",
    "Turbulent viscosity": "m²/s", "Wall shear stress": "Pa", "y+": "", "Heat flux": "W/m²", "Vorticity": "1/s",
}


# -- reading -------------------------------------------------------------------------------
def _reader(folder: Path) -> Any:
    """Cells with hanging nodes are cut into simple ones, which VTK contours much faster than polyhedra."""
    import vtk

    marker = folder / "case.foam"
    marker.touch()
    reader = vtk.vtkOpenFOAMReader()
    reader.SetFileName(str(marker))
    reader.CreateCellToPointOff()
    reader.DecomposePolyhedraOn()
    reader.ReadZonesOff()
    reader.SkipZeroTimeOn()
    reader.UpdateInformation()
    reader.EnableAllPatchArrays()
    reader.EnableAllCellArrays()
    reader.DisableAllPointArrays()
    return reader


def stored_times(folder: Path) -> list[float]:
    """The times with results in a case folder, without the start."""
    times = []
    for path in Path(folder).iterdir() if Path(folder).is_dir() else ():
        try:
            value = float(path.name)
        except ValueError:
            continue
        if value > 0.0 and path.is_dir() and ((path / "U").is_file() or (path / "U.gz").is_file()):
            times.append(value)
    return sorted(times)


def _blocks(output: Any) -> tuple[Any, dict[str, Any]]:
    """The mesh of the fluid, and the surface of each patch."""
    import vtk

    grid, patches = None, {}
    for index in range(output.GetNumberOfBlocks()):
        block = output.GetBlock(index)
        if isinstance(block, vtk.vtkUnstructuredGrid):
            grid = block
        elif isinstance(block, vtk.vtkMultiBlockDataSet):
            for number in range(block.GetNumberOfBlocks()):
                surface = block.GetBlock(number)
                if surface is not None and surface.GetNumberOfCells():
                    patches[block.GetMetaData(number).Get(vtk.vtkCompositeDataSet.NAME())] = surface
    if grid is None or grid.GetNumberOfCells() == 0:
        raise SolverBackendError("The case folder contains no solution.")
    return grid, patches


def _cell_arrays(data: Any) -> dict[str, np.ndarray]:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    cells = data.GetCellData()
    return {cells.GetArrayName(index): vtk_to_numpy(cells.GetArray(index)) for index in range(cells.GetNumberOfArrays())}


def _shown_fields(cells: dict[str, np.ndarray], rho: float, heat: bool, *, on_wall: bool) -> dict[str, np.ndarray]:
    """The fields under the names and in the units of the results."""
    shown = {}
    for name, stored, factor, offset in _FLUID_FIELDS:
        if stored in cells:
            shown[name] = cells[stored] * factor + offset
    if heat and "p_rgh" in cells:
        shown["Pressure"] = cells["p_rgh"] - ATMOSPHERE
    elif "p" in cells:
        shown["Pressure"] = cells["p"] * rho
    if on_wall:
        for name, stored in _WALL_FIELDS:
            if stored in cells:
                values = cells[stored]
                if values.ndim == 2:  # the shear stress; only its size is shown
                    values = np.linalg.norm(values, axis=1) * (1.0 if heat else rho)
                shown[name] = values
    return shown


def _spread(points: np.ndarray, offsets: np.ndarray, corners: np.ndarray, count: int):
    """How cell values go to the points around them, the closer the more. Returns the function for it."""
    sizes = np.diff(offsets)
    owners = np.repeat(np.arange(len(sizes)), sizes)
    places = points[corners]
    centres = np.column_stack([np.bincount(owners, places[:, axis], len(sizes)) for axis in range(3)])
    centres /= np.maximum(sizes, 1)[:, None]
    weights = 1.0 / np.maximum(np.linalg.norm(places - centres[owners], axis=1), 1e-30)
    total = np.maximum(np.bincount(corners, weights, count), 1e-300)

    def to_points(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, float)
        if values.ndim == 1:
            return np.bincount(corners, weights * values[owners], count) / total
        return np.column_stack([
            np.bincount(corners, weights * values[owners, axis], count) / total for axis in range(values.shape[1])])

    return to_points


def _layout(data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(points, offsets, corners)`` of the cells of a VTK mesh."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    cells = data.GetCells() if hasattr(data, "GetCells") and data.IsA("vtkUnstructuredGrid") else data.GetPolys()
    return (vtk_to_numpy(data.GetPoints().GetData()).astype(float), vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64),
            vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64))


def _read(folder: Path, time: float | None) -> tuple[Any, dict[str, Any]]:
    """The mesh and its patches with the fields of *time*, or without fields before a run."""
    import vtk

    warnings = vtk.vtkObject.GetGlobalWarningDisplay()
    vtk.vtkObject.GlobalWarningDisplayOff()  # VTK announces that it may drop the cutting of polyhedra one day
    try:
        reader = _reader(folder)
        if time is None:
            reader.SkipZeroTimeOff()
            reader.Update()
        else:
            reader.UpdateTimeStep(time)
        return _blocks(reader.GetOutput())
    finally:
        vtk.vtkObject.SetGlobalWarningDisplay(warnings)


def _patch(surface: Any, fields: dict[str, np.ndarray]) -> dict[str, Any]:
    places, starts, ends = _layout(surface)
    return {"points": (1000.0 * places).astype(np.float32), "offsets": starts.astype(np.int32),
            "corners": ends.astype(np.int32), "fields": fields}


def _volume(grid: Any, fields: dict[str, np.ndarray]) -> dict[str, Any]:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    points, offsets, corners = _layout(grid)
    return {"points": (1000.0 * points).astype(np.float32),
            "offsets": offsets.astype(np.int32 if len(corners) < 2 ** 31 else np.int64), "corners": corners.astype(np.int32),
            "types": vtk_to_numpy(grid.GetCellTypesArray()).astype(np.uint8),
            "fields": {name: values.astype(np.float32) for name, values in fields.items()}}


def _near_wall(surface: Any, values: np.ndarray) -> dict[str, float]:
    """How y+ spreads over the area of a wall. One face in a corner says little about it."""
    points, offsets, corners = _layout(surface)
    owners = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    following = np.arange(len(corners)) + 1
    following[offsets[1:] - 1] = offsets[:-1]
    places = points - points.mean(axis=0)
    turns = np.cross(places[corners], places[corners[following]])
    areas = 0.5 * np.linalg.norm(np.column_stack(
        [np.bincount(owners, turns[:, axis], len(values)) for axis in range(3)]), axis=1)
    total = max(float(areas.sum()), 1e-300)
    return {"average": float(values @ areas) / total, "max": float(values.max(initial=0.0)),
            **{f"share_below_{limit}": float(areas[values <= limit].sum()) / total for limit in (5, 300)}}


def read_mesh(folder: Path) -> dict[str, Any]:
    """The mesh of a case that was not solved yet, in the form of a solution without fields."""
    grid, surfaces = _read(Path(folder), None)
    return {"time": 0.0, **_volume(grid, {}),
            "patches": {name: _patch(surface, {}) for name, surface in surfaces.items() if name not in FRONT_BACK}}


def read_solution(folder: Path, *, rho: float, heat: bool, walls: list[str], time: float | None = None) -> dict[str, Any]:
    """Mesh and point values at *time*, or at the end. Lengths are in mm, as in the CAD model."""
    from scipy.spatial import cKDTree

    folder = Path(folder)
    times = stored_times(folder)
    if not times:
        raise SolverBackendError("The run wrote no results.")
    chosen = times[-1] if time is None else min(times, key=lambda value: abs(value - time))
    grid, surfaces = _read(folder, chosen)
    points, offsets, corners = _layout(grid)
    to_points = _spread(points, offsets, corners, len(points))
    fields = {name: to_points(values) for name, values in _shown_fields(
        _cell_arrays(grid), rho, heat, on_wall=False).items()}
    tree = cKDTree(points)
    patches: dict[str, Any] = {}
    # The walls come last: where a wall meets an inlet, the fluid sticks to the wall.
    for name in sorted(surfaces, key=lambda item: item in walls):
        if name in FRONT_BACK:
            continue  # beside a two-dimensional flow there is no boundary
        surface = surfaces[name]
        shown = _shown_fields(_cell_arrays(surface), rho, heat, on_wall=name in walls)
        places, starts, ends = _layout(surface)
        on_patch = _spread(places, starts, ends, len(places))
        values = {field: on_patch(cells).astype(np.float32) for field, cells in shown.items()}
        _distance, rows = tree.query(places)
        for field in fields.keys() & values.keys():
            fields[field][rows] = values[field]
        patches[name] = _patch(surface, values)
        if "y+" in shown and len(shown["y+"]):
            patches[name]["y_plus"] = _near_wall(surface, shown["y+"])
    if "Pressure" in fields:
        speed = np.linalg.norm(fields["Velocity"], axis=1)
        fields["Total pressure"] = fields["Pressure"] + 0.5 * rho * speed ** 2
    return {"time": chosen, **_volume(grid, fields), "patches": patches}


# -- drawing -------------------------------------------------------------------------------
def _with_fields(data: Any, fields: dict[str, np.ndarray]) -> Any:
    from vtkmodules.util.numpy_support import numpy_to_vtk

    for name, values in fields.items():
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(name)
        data.GetPointData().AddArray(array)
        if values.ndim == 2:
            size = numpy_to_vtk(np.linalg.norm(values, axis=1).astype(np.float32), deep=True)
            size.SetName(f"{name} magnitude")
            data.GetPointData().AddArray(size)
    return data


def _vtk_cells(part: dict[str, Any]) -> Any:
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray

    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(part["offsets"].astype(np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(part["corners"].astype(np.int64), deep=True))
    return cells


def _vtk_points(part: dict[str, Any]) -> Any:
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(part["points"]), deep=True))
    return points


def grid_of(solution: dict[str, Any]) -> Any:
    """The fluid as a VTK mesh with all its fields at the points."""
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(_vtk_points(solution))
    grid.SetCells(numpy_to_vtk(solution["types"], deep=True, array_type=vtk.VTK_UNSIGNED_CHAR), _vtk_cells(solution))
    return _with_fields(grid, solution["fields"])


def surface_of(solution: dict[str, Any], patch: str) -> Any:
    """A patch as a VTK surface with its fields."""
    import vtk

    part = solution["patches"][patch]
    surface = vtk.vtkPolyData()
    surface.SetPoints(_vtk_points(part))
    surface.SetPolys(_vtk_cells(part))
    return _with_fields(surface, part["fields"])
