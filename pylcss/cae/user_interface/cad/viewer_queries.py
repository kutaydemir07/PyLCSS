# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What lies under the pointer or inside a box of the 3D view.

Rays are cast against the surface that is drawn, so a section or a body in
front hides what is behind it. A sectioned surface has new cells; a point on it
is looked up on the uncut surface, whose cells belong to known faces.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

__all__ = ["SceneQueryMixin", "SurfaceProbe"]

# How near the pointer has to be, in logical pixels.
_EDGE_REACH = 8.0
_VERTEX_REACH = 12.0
# A face that is narrower than this on the screen, such as the rim of a sheet, is caught beside it.
_NARROW_FACE = 6.0
_NARROW_REACH = 5.0
# Rays per side of a selection box.
_BOX_RAYS = 28
_POINTS_PER_FACE = 12


class SurfaceProbe:
    """Rays and nearest cells of one dataset, with its search tree."""

    def __init__(self, dataset):
        self._cell = vtk.vtkGenericCell()
        self._locator = vtk.vtkStaticCellLocator()
        self._locator.SetDataSet(dataset)
        self._locator.BuildLocator()
        # Without a tolerance some rays pass through faces parallel to an axis.
        self._tolerance = 1e-6 * dataset.GetLength()

    def first_hit(self, start, end):
        """The first point of the surface on the way from *start* to *end*, and its cell."""
        t, sub_id, cell_id = vtk.mutable(0.0), vtk.mutable(0), vtk.mutable(-1)
        point, parametric = [0.0] * 3, [0.0] * 3
        if not self._locator.IntersectWithLine(
                start, end, self._tolerance, t, point, parametric, sub_id, cell_id, self._cell):
            return None
        return np.asarray(point), int(cell_id)

    def nearest_cell(self, point):
        closest, cell_id, sub_id, distance = [0.0] * 3, vtk.mutable(-1), vtk.mutable(0), vtk.mutable(0.0)
        self._locator.FindClosestPoint(point, closest, self._cell, cell_id, sub_id, distance)
        return int(cell_id)


class SceneQueryMixin:
    """Maps between the screen and the entities of the shown model."""

    # -- screen and world -----------------------------------------------------------
    def _view_projection(self):
        """World to normalized view coordinates, with the view size in pixels."""
        width, height = self.renderer.GetSize()
        width, height = max(width, 1), max(height, 1)
        matrix = self.renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            width / height, -1.0, 1.0)
        return np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)]), width, height

    def _to_screen(self, points):
        """Viewport pixels of world points; a point behind the camera becomes nan."""
        matrix, width, height = self._view_projection()
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        image = np.column_stack([points, np.ones(len(points))]) @ matrix.T
        depth = np.where(image[:, 3] > 0.0, image[:, 3], np.nan)
        return 0.5 * (1.0 + image[:, :2] / depth[:, None]) * (width, height)

    def _ray(self, x, y):
        """Where the line of sight through a pixel enters and leaves the drawn depth."""
        matrix, width, height = self._view_projection()
        view = np.array([[2.0 * x / width - 1.0, 2.0 * y / height - 1.0, side, 1.0] for side in (-1.0, 1.0)])
        ends = np.linalg.solve(matrix, view.T).T
        return ends[0, :3] / ends[0, 3], ends[1, :3] / ends[1, 3]

    def _pixel_ratio(self):
        return max(float(self.vtkWidget.devicePixelRatioF()), 1.0)

    # -- the drawn surface -------------------------------------------------------------
    def _surface_probe(self, dataset):
        """The search tree of a dataset, rebuilt only after the dataset changed."""
        if dataset is None or dataset.GetNumberOfCells() == 0:
            return None
        stamp = dataset.GetMTime()
        for index, (known, known_stamp, probe) in enumerate(self._surface_probes):
            if known is dataset and known_stamp == stamp:
                return probe
            if known is dataset:
                del self._surface_probes[index]
                break
        probe = SurfaceProbe(dataset)
        self._surface_probes = [(dataset, stamp, probe), *self._surface_probes[:2]]
        return probe

    def _drawn_surface(self):
        mapper = self.current_actor.GetMapper() if self.current_actor is not None else None
        if mapper is None:
            return None
        mapper.Update()
        return mapper.GetInput()

    def _surface_hit(self, x, y):
        """The point of the model drawn at a pixel, and its cell of the drawn surface."""
        probe = self._surface_probe(self._drawn_surface())
        return probe.first_hit(*self._ray(x, y)) if probe is not None else None

    def _model_size(self):
        bounds = self.current_actor.GetBounds() if self.current_actor is not None else (0, 1, 0, 1, 0, 1)
        return max(float(np.linalg.norm(np.diff(np.asarray(bounds).reshape(3, 2), axis=1))), 1e-9)

    def _face_of_hit(self, hit):
        """The face index of a hit; the cut surface of a section belongs to no face."""
        point, cell = hit
        if self._section_is_cut():
            if abs(float(self._section_side(point)[0])) < 1e-6 * self._model_size():
                return None
            probe = self._surface_probe(self._section_source)
            cell = probe.nearest_cell(point) if probe is not None else -1
        return self._face_map.get(cell)

    def _sees(self, point, screen=None):
        """Whether nothing of the model lies in front of a point."""
        point = np.asarray(point, dtype=float)
        slack = 5e-4 * self._model_size()
        if self._section_is_cut() and float(self._section_side(point)[0]) < -slack:
            return False
        x, y = self._to_screen(point)[0] if screen is None else screen
        if not np.isfinite(x):
            return False
        probe = self._surface_probe(self._drawn_surface())
        if probe is None:
            return True
        start, _ = self._ray(x, y)
        way = point - start
        length = float(np.linalg.norm(way))
        if length <= slack:
            return True
        return probe.first_hit(start, point - way / length * slack) is None

    # -- one entity ---------------------------------------------------------------------
    def _face_index_at(self, x, y):
        """The face under a point in VTK viewport coordinates."""
        hit = self._surface_hit(x, y)
        return self._face_of_hit(hit) if hit is not None else None

    def _face_near(self, x, y):
        """The face under the pointer, or a narrow one right beside the pointer."""
        under = self._face_index_at(x, y)
        if under is not None and self._is_narrow(under, x, y):
            return under
        reach = _NARROW_REACH * self._pixel_ratio()
        for radius in (0.5 * reach, reach):
            for angle in np.arange(8) * 0.25 * np.pi:
                place = x + radius * np.cos(angle), y + radius * np.sin(angle)
                index = self._face_index_at(*place)
                if index is not None and index != under and self._is_narrow(index, *place):
                    return index
        return under

    def _is_narrow(self, index, x, y):
        """Whether a face looks like a line where the ray through a pixel hits it."""
        data = self._face_polydata_list[index] if index < len(self._face_polydata_list) else None
        if data is None:
            return False
        start, end = self._ray(x, y)
        way = (end - start) / np.linalg.norm(end - start)
        up = np.asarray(self.renderer.GetActiveCamera().GetViewUp(), dtype=float)
        up = up - (up @ way) * way
        point = self._surface_hit(x, y)[0]
        ends = self._to_screen([point, point + _mean_width(data) * up / np.linalg.norm(up)])
        return float(np.linalg.norm(ends[1] - ends[0])) < _NARROW_FACE * self._pixel_ratio()

    def _edge_segments(self):
        """Ends of the drawn pieces of all edges and the edge each belongs to."""
        starts, ends, owners = [], [], []
        for index, data in enumerate(self._edge_pd_list):
            if data is None:
                continue
            points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
            starts.append(points[:-1])
            ends.append(points[1:])
            owners.append(np.full(len(points) - 1, index))
        if not starts:
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=int)
        return np.concatenate(starts), np.concatenate(ends), np.concatenate(owners)

    def _nearest_seen(self, points, owners, distances, reach):
        """The owner of the nearest point within reach that the user can see."""
        near = np.flatnonzero(distances <= reach)
        tried = set()
        for candidate in near[np.argsort(distances[near])]:
            owner = int(owners[candidate])
            if owner in tried:
                continue
            tried.add(owner)
            if self._sees(points[candidate]):
                return owner, points[candidate]
        return None

    def _edge_at(self, x, y, reach=_EDGE_REACH):
        """The visible edge next to a pixel and the point on it."""
        starts, ends, owners = self._edge_segments()
        if not len(owners):
            return None
        first, second = self._to_screen(starts), self._to_screen(ends)
        along = second - first
        pointer = np.array([x, y], dtype=float)
        length = np.maximum(np.einsum("ij,ij->i", along, along), 1e-12)
        t = np.clip(np.einsum("ij,ij->i", pointer - first, along) / length, 0.0, 1.0)[:, None]
        distances = np.nan_to_num(np.linalg.norm(first + t * along - pointer, axis=1), nan=np.inf)
        return self._nearest_seen(starts + t * (ends - starts), owners, distances, reach * self._pixel_ratio())

    def _vertex_points(self):
        if self._vertex_actor is None:
            return np.empty((0, 3))
        return vtk_to_numpy(self._vertex_actor.GetMapper().GetInput().GetPoints().GetData()).astype(float)

    def _vertex_at(self, x, y, reach=_VERTEX_REACH):
        """The visible vertex next to a pixel and its position."""
        points = self._vertex_points()
        if not len(points):
            return None
        distances = np.nan_to_num(np.linalg.norm(self._to_screen(points) - (x, y), axis=1), nan=np.inf)
        return self._nearest_seen(points, np.arange(len(points)), distances, reach * self._pixel_ratio())

    def _entity_index_at(self, kind, x, y):
        """The index of the face, edge or vertex under the pointer."""
        if self.current_actor is None and kind == "face":
            return None
        if kind == "face":
            return self._face_near(x, y)
        found = self._edge_at(x, y) if kind == "edge" else self._vertex_at(x, y)
        return found[0] if found is not None else None

    # -- several entities -----------------------------------------------------------------
    def _entities_in_box(self, kind, corner, opposite, touched):
        """Visible faces, edges or vertices inside a box, or touched by it."""
        low, high = np.minimum(corner, opposite).astype(float), np.maximum(corner, opposite).astype(float)

        def inside(points):
            with np.errstate(invalid="ignore"):
                screen = self._to_screen(points)
                return np.all((screen >= low) & (screen <= high), axis=1)

        if kind == "vertex":
            points = self._vertex_points()
            return [int(i) for i in np.flatnonzero(inside(points)) if self._sees(points[i])]
        found = []
        if kind == "face":
            seen = set()
            for x in np.linspace(low[0], high[0], _BOX_RAYS):
                for y in np.linspace(low[1], high[1], _BOX_RAYS):
                    index = self._face_index_at(x, y)
                    if index is not None:
                        seen.add(index)
        datasets = self._face_polydata_list if kind == "face" else self._edge_pd_list
        for index, data in enumerate(datasets):
            if data is None or data.GetNumberOfPoints() == 0:
                continue
            points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
            within = inside(points)
            if not (within.any() if touched else within.all()):
                if kind == "face" and touched and index in seen:
                    found.append(index)
                continue
            if kind == "face" and index in seen:
                found.append(index)
                continue
            # A small face can fall between the rays; its own points decide then.
            if kind == "face":
                points = _facet_centers(data)
                points = points[inside(points)]
            else:
                points = 0.5 * (points[:-1] + points[1:])
                points = points[inside(points)] if touched else points
            step = max(1, len(points) // _POINTS_PER_FACE)
            if any(self._sees(point) for point in points[::step]):
                found.append(index)
        return found


def _mean_width(data):
    """Twice the area by the length of the border: the width of a long strip or a thin ring."""
    if not hasattr(data, "_mean_width"):
        size, border = vtk.vtkMassProperties(), vtk.vtkFeatureEdges()
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputData(data)
        size.SetInputConnection(triangles.GetOutputPort())
        border.SetInputData(data)
        border.FeatureEdgesOff()
        border.NonManifoldEdgesOff()
        border.Update()
        lines = border.GetOutput()
        ends = [lines.GetCell(index).GetBounds() for index in range(lines.GetNumberOfCells())]
        length = sum(float(np.linalg.norm(np.diff(np.reshape(bounds, (3, 2)), axis=1))) for bounds in ends)
        data._mean_width = 2.0 * size.GetSurfaceArea() / length if length > 0.0 else np.inf
    return data._mean_width


def _facet_centers(data):
    polygons = data.GetPolys()
    if polygons is None or polygons.GetNumberOfCells() == 0:
        return np.empty((0, 3))
    points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    offsets = vtk_to_numpy(polygons.GetOffsetsArray())
    corners = points[vtk_to_numpy(polygons.GetConnectivityArray())]
    return np.add.reduceat(corners, offsets[:-1]) / np.diff(offsets)[:, None]
