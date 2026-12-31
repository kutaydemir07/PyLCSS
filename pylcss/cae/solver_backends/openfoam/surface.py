# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The boundary of a flow region as triangles in metres, sorted into named patches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base import SolverBackendError

__all__ = ["FlowSurface", "cad_surface", "stl_surface"]

MM = 1e-3
_FEATURE_ANGLE_DEG = 20.0  # edges sharper than this are kept in the mesh
_SHADOW_PIXELS = 1600


@dataclass
class FlowSurface:
    """Triangles with shared points. ``patches`` maps a patch to the rows of ``triangles``."""

    points: np.ndarray  # (n, 3) in m
    triangles: np.ndarray  # (m, 3)
    patches: dict[str, np.ndarray]
    faces: np.ndarray = field(default_factory=lambda: np.empty(0, int))  # CAD face of each triangle, if known

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)

    def corners(self, patch: str | None = None) -> np.ndarray:
        rows = self.triangles if patch is None else self.triangles[self.patches[patch]]
        return self.points[rows]

    def area_vectors(self, patch: str | None = None) -> np.ndarray:
        """Normal times area of each triangle, pointing out of the body that they bound."""
        a, b, c = np.moveaxis(self.corners(patch), 1, 0)
        return 0.5 * np.cross(b - a, c - a)

    def area(self, patch: str | None = None) -> float:
        return float(np.linalg.norm(self.area_vectors(patch), axis=1).sum())

    @property
    def volume(self) -> float:
        corners = self.corners() - self.points.mean(axis=0)
        return float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)

    def normal(self, patch: str) -> np.ndarray:
        """Mean outward direction of a patch."""
        total = self.area_vectors(patch).sum(axis=0)
        length = float(np.linalg.norm(total))
        return total / length if length > 0.0 else total

    def centre(self, patch: str) -> np.ndarray:
        weights = np.linalg.norm(self.area_vectors(patch), axis=1)
        return np.average(self.corners(patch).mean(axis=1), axis=0, weights=np.maximum(weights, 1e-300))

    def is_flat(self, patch: str) -> bool:
        vectors = self.area_vectors(patch)
        return float(np.linalg.norm(vectors.sum(axis=0))) > 0.9999 * float(np.linalg.norm(vectors, axis=1).sum())

    def frontal_area(self, direction: Sequence[float]) -> float:
        """Area of the shadow that the body casts along *direction*.

        The shadow is painted row by row, so triangles may overlap or leave small gaps.
        """
        axis = np.asarray(direction, float) / np.linalg.norm(direction)
        first = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
        first /= np.linalg.norm(first)
        flat = self.points @ np.column_stack((first, np.cross(axis, first)))
        low, high = flat.min(axis=0), flat.max(axis=0)
        step = float((high - low).max()) / _SHADOW_PIXELS
        if step <= 0.0:
            return 0.0
        width, height = np.maximum(np.ceil((high - low) / step).astype(int), 1)
        # How often each pixel is entered and left along its row; the sum along the row is the coverage.
        change = np.zeros((height, width + 1), np.int32)
        corners = (flat[self.triangles] - low) / step - 0.5
        lowest = np.maximum(np.ceil(corners[:, :, 1].min(axis=1)), 0).astype(int)
        highest = np.minimum(np.floor(corners[:, :, 1].max(axis=1)), height - 1).astype(int)
        crossed = highest >= lowest
        corners, lowest, highest = corners[crossed], lowest[crossed], highest[crossed]
        counts = highest - lowest + 1
        which = np.repeat(np.arange(len(corners)), counts)
        rows = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + lowest[which]
        left, right = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
        for start, end in ((0, 1), (1, 2), (2, 0)):
            x0, y0 = corners[which, start].T
            x1, y1 = corners[which, end].T
            rise = np.where(y1 == y0, np.nan, y1 - y0)
            share = (rows - y0) / rise
            place = np.where((share >= 0.0) & (share <= 1.0), x0 + share * (x1 - x0), np.nan)
            left, right = np.fmin(left, place), np.fmax(right, place)
        hit = right >= left
        begin = np.clip(np.ceil(left[hit]), 0, width).astype(int)
        finish = np.clip(np.floor(right[hit]) + 1, 0, width).astype(int)
        full = finish > begin
        np.add.at(change, (rows[hit][full], begin[full]), 1)
        np.add.at(change, (rows[hit][full], finish[full]), -1)
        return float((np.cumsum(change, axis=1)[:, :width] > 0).sum()) * step * step

    # -- shape --------------------------------------------------------------------------
    def _edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each edge once, the triangles beside it (-1 for none), and how many use it."""
        corners = self.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        owners = np.repeat(np.arange(len(self.triangles)), 3)
        edges, inverse, counts = np.unique(np.sort(corners, axis=1), axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(inverse.reshape(-1), kind="stable")
        starts = np.cumsum(counts) - counts
        first = owners[order][starts]
        second = np.where(counts > 1, owners[order][np.minimum(starts + 1, len(order) - 1)], -1)
        return edges, np.column_stack((first, second)), counts

    def open_edges(self) -> int:
        return int((self._edges()[2] % 2 == 1).sum())

    def feature_edges(self) -> np.ndarray:
        """Edges at corners and between two patches, as pairs of points."""
        edges, beside, _counts = self._edges()
        patch_of = np.zeros(len(self.triangles), int)
        for number, rows in enumerate(self.patches.values()):
            patch_of[rows] = number
        normals = self.area_vectors()
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        first, second = beside.T
        sharp = np.einsum("ij,ij->i", normals[first], normals[second]) < np.cos(np.radians(_FEATURE_ANGLE_DEG))
        if self.faces.size:  # inside a curved CAD face there is no corner, however coarse its triangles are
            sharp &= self.faces[first] != self.faces[second]
        return edges[(second < 0) | sharp | (patch_of[first] != patch_of[second])]

    def curvature(self) -> np.ndarray:
        """1 / radius at each triangle, from the bend towards its neighbours. Corners do not count."""
        edges, beside, counts = self._edges()
        vectors = self.area_vectors()
        areas = np.linalg.norm(vectors, axis=1)
        paired = (counts == 2) & (areas[beside[:, 0]] > 0.0) & (areas[beside[:, 1]] > 0.0)
        (first, second), ends = beside[paired].T, self.points[edges[paired]]
        cosine = np.einsum("ij,ij->i", vectors[first], vectors[second]) / (areas[first] * areas[second])
        bend = np.arccos(np.clip(cosine, -1.0, 1.0))
        # Two strips of a round surface lie as far apart as the triangles are high on their common edge.
        apart = (areas[first] + areas[second]) / np.maximum(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), 1e-300)
        smooth = (bend > np.radians(1.0)) & (bend < np.radians(_FEATURE_ANGLE_DEG))
        if self.faces.size:
            smooth |= (bend >= np.radians(_FEATURE_ANGLE_DEG)) & (self.faces[first] == self.faces[second])
        found = np.zeros(len(self.triangles))
        for side in (first, second):
            np.maximum.at(found, side[smooth], bend[smooth] / apart[smooth])
        return found

    def inside_point(self, clearance: float) -> np.ndarray:
        """A point in the enclosed space, in its widest place among those tried."""
        import vtk

        tree = vtk.vtkStaticCellLocator()
        tree.SetDataSet(self.polydata())
        tree.BuildLocator()
        vectors = self.area_vectors()
        areas = np.linalg.norm(vectors, axis=1)
        starts = self.corners().mean(axis=1)
        reach = float(np.linalg.norm(np.subtract(*self.bounds))) * 1.01
        best, farthest = None, 0.0
        parameter, distance, part, cell = vtk.mutable(0.0), vtk.mutable(0.0), vtk.mutable(0), vtk.mutable(0)
        hit, local = [0.0] * 3, [0.0] * 3
        tried = np.concatenate((np.argsort(-areas)[:60], np.linspace(0, len(areas) - 1, 140).astype(int)))
        for row in np.unique(tried[areas[tried] > 0.0]):
            inward = -vectors[row] / areas[row]
            start = starts[row] + 1e-6 * reach * inward
            if not tree.IntersectWithLine(start, start + reach * inward, 1e-12, parameter, hit, local, part, cell):
                continue
            middle = 0.5 * (starts[row] + np.asarray(hit))
            tree.FindClosestPoint(middle, hit, cell, part, distance)
            if float(distance) > farthest:
                best, farthest = middle, float(distance)
        if best is None:
            raise SolverBackendError("The flow region has no inside. Check that the solid is closed.")
        # Off the grid lines of the mesh, which often pass through the middle of a part.
        return best + np.array([0.137, 0.213, 0.171]) * min(clearance, 0.3 * farthest ** 0.5)

    def polydata(self, patch: str | None = None) -> Any:
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

        rows = self.triangles if patch is None else self.triangles[self.patches[patch]]
        data = vtk.vtkPolyData()
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(self.points), deep=True))
        data.SetPoints(points)
        cells = vtk.vtkCellArray()
        cells.SetCells(len(rows), numpy_to_vtkIdTypeArray(
            np.column_stack((np.full(len(rows), 3), rows)).astype(np.int64).ravel(), deep=True))
        data.SetPolys(cells)
        return data

    # -- files --------------------------------------------------------------------------
    def write_obj(self, path: Path) -> None:
        """All patches as groups of one OBJ file, which keeps the points shared."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="ascii", newline="\n") as stream:
            np.savetxt(stream, self.points, fmt="v %.12g %.12g %.12g")
            for name, rows in self.patches.items():
                stream.write(f"g {name}\n")
                np.savetxt(stream, self.triangles[rows] + 1, fmt="f %d %d %d")

    def write_feature_edges(self, path: Path) -> int:
        edges = self.feature_edges()
        used, inverse = np.unique(edges, return_inverse=True)
        with path.open("w", encoding="ascii", newline="\n") as stream:
            stream.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class featureEdgeMesh;\n"
                         f"    object {path.name};\n}}\n\n{len(used)}\n(\n")
            np.savetxt(stream, self.points[used], fmt="(%.12g %.12g %.12g)")
            stream.write(f")\n\n{len(edges)}\n(\n")
            np.savetxt(stream, inverse.reshape(-1, 2), fmt="(%d %d)")
            stream.write(")\n")
        return len(edges)


def _joined(corners: np.ndarray, faces: np.ndarray, patches: Mapping[str, np.ndarray]) -> FlowSurface:
    """Share the points of triangles that touch, drop triangles without area, and turn all outward."""
    flat = corners.reshape(-1, 3)
    size = float(np.ptp(flat, axis=0).max()) or 1.0
    _keys, first, inverse = np.unique(
        np.round(flat / (1e-7 * size)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    kept = ((triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2])
            & (triangles[:, 2] != triangles[:, 0]))
    rows = np.cumsum(kept) - 1
    surface = FlowSurface(flat[first], triangles[kept], {
        name: rows[members[kept[members]]] for name, members in patches.items()},
        faces[kept] if faces.size else faces)
    if surface.volume < 0.0:
        surface.triangles = surface.triangles[:, ::-1]
    return surface


def cad_surface(shape: Any, groups: Mapping[str, Sequence[int]], *, tolerance_mm: float,
                angle_rad: float = 0.15) -> FlowSurface:
    """Triangulate a CAD body in mm. *groups* gives the faces of each patch by their index."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape.wrapped, float(tolerance_mm), False, float(angle_rad), True)
    corners, numbers = [], []
    for number, face in enumerate(shape.Faces()):
        place = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face.wrapped, place)
        if mesh is None:
            raise SolverBackendError("A face of the part could not be triangulated. Repair the CAD geometry.")
        move = place.Transformation()
        nodes = (mesh.Node(index).Transformed(move) for index in range(1, mesh.NbNodes() + 1))
        points = np.array([[node.X(), node.Y(), node.Z()] for node in nodes])
        rows = np.array([mesh.Triangle(index).Get() for index in range(1, mesh.NbTriangles() + 1)]) - 1
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            rows = rows[:, ::-1]
        corners.append(points[rows])
        numbers.append(np.full(len(rows), number))
    faces = np.concatenate(numbers)
    return _joined(np.concatenate(corners) * MM, faces, {
        name: np.flatnonzero(np.isin(faces, list(members))) for name, members in groups.items()})


def stl_surface(path: Path, scale: float, name: str) -> FlowSurface:
    """The triangles of an STL file as one patch."""
    import vtk
    from vtkmodules.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    data = reader.GetOutput()
    if data.GetNumberOfPolys() == 0:
        raise SolverBackendError(f"{path.name} contains no triangles.")
    points = vtk_to_numpy(data.GetPoints().GetData()).astype(float) * scale
    rows = vtk_to_numpy(data.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return _joined(points[rows], np.empty(0, int), {name: np.arange(len(rows))})
