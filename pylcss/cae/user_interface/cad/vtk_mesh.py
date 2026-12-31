# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""VTK points, cells and arrays from the numpy arrays of a mesh."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from pylcss.cae.solver_backends.vtk_grid import set_mixed_cells, vtk_points_from_array

__all__ = [
    "NODE_ARRAY", "MeshSkin", "build_surface_polydata", "face_borders", "line_polydata", "mesh_cells", "mesh_skin",
    "point_polydata", "surface_triangles", "surface_with_normals", "vtk_cell_kinds", "vtk_scalar_array",
]

logger = logging.getLogger(__name__)

NODE_ARRAY = "_Node"  # the number of the mesh node at each drawn point


def build_surface_polydata(vertices, faces):
    """Build a vtkPolyData from vertex/face arrays, or None if unusable.

    The arrays are passed as a whole, because a loop over the 700,000 triangles of a topology
    surface took 9 s. The indices are checked first: VTK does not check them, and a wrong one would
    crash the application without a message. Non-finite coordinates are equally unsafe: they
    propagate into bounds computation and leave the camera and locators in an undefined state. Both
    are validated here instead of being trusted.
    """
    try:
        verts = np.asarray(vertices, dtype=np.float64)
        cells = np.asarray(faces)
    except (TypeError, ValueError):
        return None
    if verts.ndim != 2 or verts.shape[1] < 3 or len(verts) == 0:
        return None
    verts = np.ascontiguousarray(verts[:, :3])
    if not np.all(np.isfinite(verts)):
        logger.warning(
            "Surface has %d non-finite vertex coordinates; not rendering.",
            int(np.count_nonzero(~np.isfinite(verts))),
        )
        return None
    if cells.ndim != 2 or cells.shape[1] < 3 or len(cells) == 0:
        return None
    try:
        cells = np.ascontiguousarray(cells.astype(np.int64, casting="unsafe"))
    except (TypeError, ValueError):
        return None

    valid = np.all((cells >= 0) & (cells < len(verts)), axis=1)
    if not np.all(valid):
        dropped = int(np.count_nonzero(~valid))
        logger.warning(
            "Dropping %d of %d faces with out-of-range vertex indices.",
            dropped,
            len(cells),
        )
        cells = cells[valid]
        if len(cells) == 0:
            return None

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(verts, deep=True))

    poly_data = vtk.vtkPolyData()
    poly_data.SetPoints(points)
    poly_data.SetPolys(_packed_cell_array(cells))
    return poly_data


def line_polydata(points, lines):
    """Polydata of straight lines between pairs of points."""
    data = vtk.vtkPolyData()
    data.SetPoints(vtk_points_from_array(np.asarray(points).T))
    data.SetLines(_packed_cell_array(lines))
    return data


def face_borders(vertices, triangles):
    """Lines along the borders of the CAD faces, which each have vertices of their own."""
    triangles = np.asarray(triangles, dtype=np.int64)
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    # A side inside a face belongs to two triangles.
    numbers, count = np.unique(sides[:, 0] * len(vertices) + sides[:, 1], return_counts=True)
    ends = numbers[count == 1]
    return line_polydata(vertices, np.column_stack([ends // len(vertices), ends % len(vertices)]))


def point_polydata(points):
    """Polydata of single points."""
    data = vtk.vtkPolyData()
    data.SetPoints(vtk_points_from_array(np.asarray(points).T))
    data.SetVerts(_packed_cell_array(np.arange(len(points))[:, None]))
    return data


def surface_triangles(surface):
    """The points and the triangles of a polydata, with the cell of each triangle.

    A cell with more corners gives a fan of triangles.
    """
    points = vtk_to_numpy(surface.GetPoints().GetData()).astype(float)
    ends = vtk_to_numpy(surface.GetPolys().GetOffsetsArray()).astype(np.int64)
    corners = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).astype(np.int64)
    fans = np.maximum(np.diff(ends) - 2, 0)
    cells = np.repeat(np.arange(len(fans)), fans)
    second = ends[cells] + 1 + np.arange(len(cells)) - np.repeat(np.cumsum(fans) - fans, fans)
    return points, np.column_stack([corners[ends[cells]], corners[second], corners[second + 1]]), cells


def vtk_scalar_array(values, name):
    """Named vtkFloatArray from a 1D sequence, without a Python loop."""
    array = np.ascontiguousarray(
        np.asarray(values, dtype=np.float32).reshape(-1)
    )
    scalars = numpy_to_vtk(array, deep=True, array_type=vtk.VTK_FLOAT)
    scalars.SetName(str(name))
    return scalars


def _packed_cell_array(connectivity):
    """vtkCellArray from an (n_cells, nodes_per_cell) index array."""
    cells = np.ascontiguousarray(np.asarray(connectivity, dtype=np.int64))
    width = int(cells.shape[1])
    packed = np.empty((len(cells), width + 1), dtype=np.int64)
    packed[:, 0] = width
    packed[:, 1:] = cells
    array = vtk.vtkCellArray()
    array.SetCells(len(cells), numpy_to_vtkIdTypeArray(packed.ravel(), deep=True))
    return array


def _shell_cells(mesh, shown):
    """The triangles of a shell mesh; a quadrilateral, stored as two of them, stays one cell."""
    from pylcss.cae.solver_backends.mesh import shell_quad_triangles

    triangles = np.asarray(mesh.t, dtype=np.int64)[:3].T
    shown = np.ones(len(triangles), dtype=bool) if shown is None else shown
    pairs = shell_quad_triangles(mesh)
    if not pairs.size or len(triangles) <= int(pairs.max()):
        return [(vtk.VTK_TRIANGLE, triangles[shown])]
    quads = np.column_stack([triangles[pairs[:, 0]], triangles[pairs[:, 1], 2]])[shown[pairs[:, 0]]]
    lone = shown.copy()
    lone[pairs.ravel()] = False
    return [(vtk.VTK_QUAD, quads), (vtk.VTK_TRIANGLE, triangles[lone])]


def mesh_cells(mesh, shown=None):
    """``[(VTK cell type, connectivity)]`` of a mesh; *shown* masks its elements."""
    from pylcss.cae.solver_backends.mesh import tet10_connectivity

    blocks = getattr(mesh, "cell_blocks", None)
    if not blocks:
        if np.asarray(mesh.t).shape[0] == 3:
            return _shell_cells(mesh, shown)
        quadratic = tet10_connectivity(mesh)
        cells = np.asarray(mesh.t if quadratic is None else quadratic, dtype=np.int64)
        blocks = [("tetra", cells[:4].T) if quadratic is None else ("tetra10", cells[:10].T)]
    kinds, found, start = vtk_cell_kinds(), [], 0
    for name, connectivity in blocks:
        cells = np.asarray(connectivity, dtype=np.int64)
        kind = kinds.get(str(name).lower())
        if kind is not None and len(cells) and cells.shape[1] >= kind[1]:
            keep = slice(None) if shown is None else shown[start:start + len(cells)]
            found.append((kind[0], cells[keep][:, :kind[1]]))
        start += len(cells)
    return found


@dataclass(frozen=True)
class MeshSkin:
    """The cells of a mesh and the faces on its outside, without positions."""

    cells: vtk.vtkUnstructuredGrid
    faces: vtk.vtkPolyData
    nodes: np.ndarray  # mesh node of each point of the faces
    edges: vtk.vtkCellArray | None  # lines along the edges of quadratic elements

    def volume(self, points: np.ndarray) -> vtk.vtkUnstructuredGrid:
        """All elements, with their nodes at *points* (3, N)."""
        grid = vtk.vtkUnstructuredGrid()
        grid.CopyStructure(self.cells)
        grid.SetPoints(vtk_points_from_array(points))
        grid.GetPointData().AddArray(self.cells.GetPointData().GetArray(NODE_ARRAY))
        return grid

    def surface(self, points: np.ndarray) -> vtk.vtkPolyData:
        """The outside, with the nodes of the mesh at *points* (3, N)."""
        faces = vtk.vtkPolyData()
        faces.CopyStructure(self.faces)
        faces.SetPoints(vtk_points_from_array(np.asarray(points)[:, self.nodes]))
        faces.GetPointData().AddArray(self.faces.GetPointData().GetArray(NODE_ARRAY))
        return faces

    def lines(self, surface: vtk.vtkPolyData) -> vtk.vtkPolyData | None:
        """The edges of the elements on *surface*, None if they are those of its faces.

        VTK draws a quadratic face with several triangles, whose edges would show a finer mesh than
        the one that was solved.
        """
        if self.edges is None:
            return None
        lines = vtk.vtkPolyData()
        lines.SetPoints(surface.GetPoints())  # shared, so that the edges follow an animation
        lines.SetLines(self.edges)
        return lines


def mesh_skin(mesh, shown=None):
    """The :class:`MeshSkin` of a mesh, or None without elements; *shown* masks its elements.

    Finding the outside takes most of the time of a redraw, 0.4 s for 150,000 Tet10 elements, so
    the mesh keeps it. A field, a deformation or a time only moves and colors the points.
    """
    if shown is not None and np.all(shown):
        shown = None
    key = None if shown is None else np.packbits(shown).tobytes()
    kept = getattr(mesh, "_pylcss_skins", {})
    if key in kept:
        return kept[key]
    points = np.asarray(mesh.p, dtype=float)
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(vtk_points_from_array(points))
    if not set_mixed_cells(grid, mesh_cells(mesh, shown), points.shape[1]):
        return None
    # The filter's own list of the original points is wrong for quadratic elements.
    numbers = numpy_to_vtk(np.arange(points.shape[1]), deep=True, array_type=vtk.VTK_ID_TYPE)
    numbers.SetName(NODE_ARRAY)
    grid.GetPointData().AddArray(numbers)
    outside = vtk.vtkDataSetSurfaceFilter()
    outside.SetInputData(grid)
    outside.Update()
    faces = outside.GetOutput()
    nodes = vtk_to_numpy(faces.GetPointData().GetArray(NODE_ARRAY))
    skin = MeshSkin(grid, faces, nodes, _element_edges(faces, nodes, _middle_nodes(grid)))
    try:
        # That of the whole mesh, and of the last selection of elements.
        mesh._pylcss_skins = {name: kept[name] for name in (None,) if name in kept} | {key: skin}
    except AttributeError:
        pass
    return skin


# Corner nodes of the quadratic cells; the nodes after them lie on the edges.
_CORNERS = {
    vtk.VTK_QUADRATIC_TRIANGLE: 3, vtk.VTK_QUADRATIC_QUAD: 4, vtk.VTK_QUADRATIC_TETRA: 4,
    vtk.VTK_QUADRATIC_HEXAHEDRON: 8, vtk.VTK_QUADRATIC_WEDGE: 6,
}


def _middle_nodes(grid):
    """Mask of the nodes on the edges of quadratic elements."""
    middle = np.zeros(grid.GetNumberOfPoints(), dtype=bool)
    kinds = vtk_to_numpy(grid.GetCellTypesArray())
    ends = vtk_to_numpy(grid.GetCells().GetOffsetsArray())
    nodes = vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    for kind, corners in _CORNERS.items():
        of_kind = np.flatnonzero(kinds == kind)
        if of_kind.size:
            count = int(ends[of_kind[0] + 1] - ends[of_kind[0]])
            middle[nodes[ends[of_kind][:, None] + np.arange(corners, count)]] = True
    return middle


def _element_edges(faces, nodes, middle):
    """Lines from the corners to the *middle* nodes of the edges; None if there are none.

    The other sides of the triangles of *faces* are inside a face of an element.
    """
    if not middle.any():
        return None
    middle = middle[nodes]
    ends = vtk_to_numpy(faces.GetPolys().GetOffsetsArray()).astype(np.int64)
    start = vtk_to_numpy(faces.GetPolys().GetConnectivityArray()).astype(np.int64)
    following = np.arange(1, len(start) + 1)
    following[ends[1:] - 1] = ends[:-1]
    sides = np.sort(np.column_stack([start, start[following]]), axis=1)
    sides = sides[middle[sides].sum(axis=1) < 2]
    count = len(nodes)
    keys = np.unique(sides[:, 0] * count + sides[:, 1])
    return _packed_cell_array(np.column_stack([keys // count, keys % count]))


def surface_with_normals(surface, feature_angle, *, outward=True, consistent=True):
    """A copy of *surface* with normals that is smooth up to *feature_angle* in degrees.

    *outward* turns closed surfaces so that they point outward, *consistent* turns triangles like their
    neighbors. Without them the triangles must all point the right way already.
    """
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(surface)
    normals.SetConsistency(consistent)
    normals.SetAutoOrientNormals(outward)
    normals.SplittingOn()
    normals.SetFeatureAngle(feature_angle)
    normals.Update()
    return normals.GetOutput()


def vtk_cell_kinds():
    """The VTK cell type and node count of each element name of a mesh."""
    kinds = {
        (vtk.VTK_VERTEX, 1): "vertex",
        (vtk.VTK_LINE, 2): "line",
        (vtk.VTK_TRIANGLE, 3): "triangle s3 cps3 cpe3 cax3",
        (vtk.VTK_QUADRATIC_TRIANGLE, 6): "triangle6 s6 cps6 cpe6 cax6",
        (vtk.VTK_QUAD, 4): "quad s4 s4r cps4 cpe4 cax4",
        (vtk.VTK_QUADRATIC_QUAD, 8): "quad8 s8 s8r cps8 cpe8 cax8",
        (vtk.VTK_TETRA, 4): "tetra c3d4",
        (vtk.VTK_QUADRATIC_TETRA, 10): "tetra10 c3d10 c3d10t",
        (vtk.VTK_HEXAHEDRON, 8): "hexahedron c3d8 c3d8r c3d8i",
        (vtk.VTK_QUADRATIC_HEXAHEDRON, 20): "hexahedron20 c3d20 c3d20r",
        (vtk.VTK_WEDGE, 6): "wedge c3d6",
        (vtk.VTK_QUADRATIC_WEDGE, 15): "wedge15 c3d15",
        (vtk.VTK_PYRAMID, 5): "pyramid",
    }
    return {name: kind for kind, names in kinds.items() for name in names.split()}
