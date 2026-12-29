# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""VTK grids from node and element arrays, and nodal results at any point of a mesh."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from pylcss.cae.solver_backends.element_faces import element_blocks

logger = logging.getLogger(__name__)

_CELL_TYPES = {
    ("tet", 4): vtk.VTK_TETRA, ("tet", 10): vtk.VTK_QUADRATIC_TETRA,
    ("hex", 8): vtk.VTK_HEXAHEDRON, ("hex", 20): vtk.VTK_QUADRATIC_HEXAHEDRON,
    ("wedge", 6): vtk.VTK_WEDGE, ("wedge", 15): vtk.VTK_QUADRATIC_WEDGE,
    ("tri", 3): vtk.VTK_TRIANGLE, ("tri", 6): vtk.VTK_QUADRATIC_TRIANGLE,
    ("quad", 4): vtk.VTK_QUAD, ("quad", 8): vtk.VTK_QUADRATIC_QUAD,
}
# The facets of a curved surface lie beside its elements, by less than this share of the model.
_BESIDE = 2e-3


def vtk_points_from_array(coordinates):
    """vtkPoints from a (3, n) coordinate array, without a Python loop."""
    array = np.ascontiguousarray(
        np.asarray(coordinates, dtype=np.float64).T[:, :3]
    )
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(array, deep=True))
    return points


def set_mixed_cells(grid, blocks, n_points):
    """Populate `grid` from [(vtk_cell_type, connectivity), ...] in one pass."""
    kept: list[tuple[int, np.ndarray]] = []
    for cell_type, connectivity in blocks:
        cells = np.asarray(connectivity, dtype=np.int64)
        if cells.ndim != 2 or len(cells) == 0:
            continue
        valid = np.all((cells >= 0) & (cells < int(n_points)), axis=1)
        if not np.all(valid):
            logger.warning(
                "Dropping %d of %d cells with out-of-range node indices.",
                int(np.count_nonzero(~valid)),
                len(cells),
            )
            cells = cells[valid]
        if len(cells):
            kept.append((int(cell_type), cells))
    if not kept:
        return False

    total = sum(len(cells) for _, cells in kept)
    offsets = np.empty(total + 1, dtype=np.int64)
    connectivity = np.empty(
        sum(cells.size for _, cells in kept), dtype=np.int64
    )
    types = np.empty(total, dtype=np.uint8)
    cell_index = 0
    value_index = 0
    offsets[0] = 0
    for cell_type, cells in kept:
        width = int(cells.shape[1])
        count = len(cells)
        connectivity[value_index : value_index + cells.size] = cells.ravel()
        offsets[cell_index + 1 : cell_index + count + 1] = (
            value_index + width * np.arange(1, count + 1, dtype=np.int64)
        )
        types[cell_index : cell_index + count] = cell_type
        cell_index += count
        value_index += cells.size

    array = vtk.vtkCellArray()
    array.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(connectivity, deep=True),
    )
    type_array = numpy_to_vtk(types, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    grid.SetCells(type_array, array)
    return True


def cell_shares(cell: vtk.vtkCell, point: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """The points of a cell and their shares in the value at *point*."""
    count = cell.GetNumberOfPoints()
    weights, parametric = [0.0] * count, [0.0] * 3
    cell.EvaluatePosition(point, [0.0] * 3, vtk.mutable(0), parametric, vtk.mutable(0.0), weights)
    return np.array([cell.GetPointId(index) for index in range(count)]), np.asarray(weights)


class MeshSampler:
    """Interpolates nodal values with the shape functions of the elements."""

    def __init__(self, mesh: Any, places: np.ndarray | None = None) -> None:
        """*places* are the positions of the nodes if the mesh is deformed, one row each."""
        points = np.asarray(mesh.p, dtype=float) if places is None else np.asarray(places, dtype=float).T
        self.grid = vtk.vtkUnstructuredGrid()
        self.grid.SetPoints(vtk_points_from_array(points))
        blocks = []
        for family, cells in element_blocks(mesh):
            if (family, cells.shape[1]) in _CELL_TYPES:
                blocks.append((_CELL_TYPES[family, cells.shape[1]], cells))
        self._locator = None
        if set_mixed_cells(self.grid, blocks, points.shape[1]):
            self._locator = vtk.vtkStaticCellLocator()
            self._locator.SetDataSet(self.grid)
            self._locator.BuildLocator()
            self._beside = _BESIDE * self.grid.GetLength()

    def shares(self, point: Sequence[float]) -> tuple[np.ndarray, np.ndarray] | None:
        """The nodes around *point* and their shares in its value, or None outside the mesh."""
        if self._locator is None:
            return None
        cell, closest = vtk.vtkGenericCell(), [0.0] * 3
        cell_id, sub_id, distance = vtk.mutable(-1), vtk.mutable(0), vtk.mutable(0.0)
        self._locator.FindClosestPoint([float(value) for value in point], closest, cell, cell_id, sub_id, distance)
        if int(cell_id) < 0 or float(distance) > self._beside**2:
            return None
        return cell_shares(cell, closest)

    def read(self, values: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Values at *points*; one outside the mesh or beside a node without a value is nan."""
        values, found = np.asarray(values, dtype=float), []
        for point in np.asarray(points, dtype=float).reshape(-1, 3):
            shares = self.shares(point)
            found.append(np.full(values.shape[1:], np.nan) if shares is None else np.tensordot(
                shares[1], values[shares[0]], axes=1))
        return np.asarray(found, dtype=float)


__all__ = ["MeshSampler", "cell_shares", "set_mixed_cells", "vtk_points_from_array"]
