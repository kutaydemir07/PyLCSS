# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Measure a lattice: surface, wall thickness, pores, overhangs, closed pockets and channels."""

from __future__ import annotations

import math
from functools import cached_property
from typing import Any

import numpy as np
from scipy import ndimage as ndi

#: A face this close to the surface of the part, in grid spacings, is a cut and not a cell wall.
CUT_TOLERANCE = 0.3
#: Rays that measure the wall thickness.
THICKNESS_RAYS = 4000
#: Percentile that stands for the thinnest wall; rays in the creases between struts are shorter.
THINNEST_SHARE = 5.0
#: Samples for the pore size; a finer grid is thinned out to about this many.
PORE_SAMPLES = 4_000_000

BUILD_DIRECTIONS = {"+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0),
                    "-Y": (0.0, -1.0, 0.0), "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0)}


def _triangle_locator(vertices, faces):
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator

    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(vertices, dtype=np.float64), deep=True))
    faces = np.asarray(faces, dtype=np.int64)
    cells = vtkCellArray()
    cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(
        np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces)).ravel(), deep=True))
    surface = vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()
    return locator


class SurfaceProbe:
    """Rays through the solid behind a closed surface, from points spread evenly over it."""

    def __init__(self, vertices, faces):
        self.vertices, self.faces = np.asarray(vertices, dtype=float), np.asarray(faces)
        corners = self.vertices[self.faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        doubled = np.linalg.norm(normals, axis=1)
        self.normals = normals / np.maximum(doubled, 1e-300)[:, None]
        self.areas, self.centers = 0.5 * doubled, corners.mean(axis=1)

    @cached_property
    def _locator(self):
        return _triangle_locator(self.vertices, self.faces)

    def points(self, count: int, selected=None, seed: int = 0):
        """Return ``count`` points of the surface, or of its ``selected`` faces, and their normals."""
        areas = self.areas if selected is None else np.where(selected, self.areas, 0.0)
        total = np.cumsum(areas)
        if not len(total) or total[-1] <= 0.0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        random = np.random.default_rng(seed)
        chosen = np.searchsorted(total, (np.arange(count) + random.random(count)) / count * total[-1], side="right")
        chosen = np.minimum(chosen, np.flatnonzero(areas)[-1])
        a, b = np.sqrt(random.random((count, 1))), random.random((count, 1))
        triangle = self.vertices[self.faces[chosen]]
        points = (1.0 - a) * triangle[:, 0] + a * (1.0 - b) * triangle[:, 1] + a * b * triangle[:, 2]
        return points, self.normals[chosen]

    def thickness(self, count: int = 2000, selected=None) -> np.ndarray:
        """Distance through the solid against the outward normal, in mm."""
        from vtkmodules.vtkCommonCore import mutable

        longest = float(np.linalg.norm(np.ptp(self.vertices, axis=0)))
        start = 1e-6 * longest
        distance, hit, local, sub = mutable(0.0), [0.0] * 3, [0.0] * 3, mutable(0)
        result = []
        for point, normal in zip(*self.points(count, selected)):
            near, far = point - start * normal, point - 1.01 * longest * normal
            if self._locator.IntersectWithLine(near.tolist(), far.tolist(), 0.0, distance, hit, local, sub):
                result.append(start + math.dist(hit, near))
        return np.asarray(result)


def _overhangs(surface: SurfaceProbe, direction: str, limit_deg: float) -> dict[str, Any]:
    """Area that faces the build plate at less than ``limit_deg`` to it.

    Faces on the plate itself do not count.
    """
    up = np.asarray(BUILD_DIRECTIONS[direction])
    height, faces_down = surface.centers @ up, -(surface.normals @ up)
    ends = surface.vertices @ up
    lowest, highest = float(ends.min()), float(ends.max())
    above_plate = height > lowest + max(1e-3 * (highest - lowest), 1e-4)
    limit = float(np.clip(limit_deg, 1.0, 89.0))
    area = float(surface.areas[above_plate & (faces_down > math.cos(math.radians(limit)))].sum())
    return {"build_direction": list(up), "overhang_limit_deg": limit, "overhang_area_mm2": area,
            "overhang_fraction": area / float(surface.areas.sum())}


def _pores(material: np.ndarray, inside: np.ndarray, spacing) -> dict[str, Any]:
    """Pore size, and pockets without a way out for powder."""
    void = inside & ~material
    report: dict[str, Any] = {"trapped_void_count": 0, "trapped_void_volume_mm3": 0.0, "powder_drainable": True}
    if not np.any(void):
        return report
    step = max(1, math.ceil((void.size / PORE_SAMPLES) ** (1.0 / 3.0)))
    coarse = np.pad(void[::step, ::step, ::step], 1)
    edges = np.asarray(spacing, dtype=float) * step
    distance = ndi.distance_transform_edt(coarse, sampling=edges)
    ridge = coarse & (distance >= ndi.maximum_filter(distance, size=3) - 1e-9)
    # The nearest sample of the wall lies half a spacing behind its surface.
    report["median_pore_diameter_mm"] = max(2.0 * float(np.median(distance[ridge])) - float(np.mean(edges)), 0.0)

    labels, count = ndi.label(~material)
    outside = np.zeros(count + 1, dtype=bool)
    outside[np.unique(labels[~inside])] = True
    for axis in range(3):
        for end in (0, -1):
            outside[np.unique(np.take(labels, end, axis=axis))] = True
    trapped = ~outside
    trapped[0] = False
    if np.any(trapped):
        size = np.bincount(labels.ravel(), minlength=count + 1)[trapped]
        report.update(trapped_void_count=int(trapped.sum()), powder_drainable=False,
                      trapped_void_volume_mm3=float(size.sum()) * float(np.prod(spacing)))
    return report


def measure_lattice(vertices, faces, *, distance_to_part, material: np.ndarray, inside: np.ndarray, spacing,
                    solid_volume: float, part_volume: float, build_direction: str = "+Z",
                    overhang_limit_deg: float = 45.0) -> dict[str, Any]:
    """Return the measured values of a lattice surface.

    ``distance_to_part`` gives the distance of points to the surface of the part, positive inside.
    ``material`` and ``inside`` are the samples in the lattice and in the part.
    """
    surface = SurfaceProbe(vertices, faces)
    areas = surface.areas
    depth = distance_to_part(surface.centers)
    cell_wall = depth > CUT_TOLERANCE * float(np.min(spacing))
    wall_area = float(areas[cell_wall].sum())
    void_volume = max(part_volume - solid_volume, 0.0)
    report: dict[str, Any] = {
        "surface_area_mm2": float(areas.sum()),
        "cell_surface_area_mm2": wall_area,
        "envelope_volume_mm3": part_volume,
        "relative_density": solid_volume / part_volume,
        "porosity": void_volume / part_volume,
        "specific_surface_area_inv_mm": wall_area / part_volume,
        "hydraulic_diameter_mm": 4.0 * void_volume / wall_area if wall_area > 0.0 else 0.0,
        **_overhangs(surface, build_direction, overhang_limit_deg),
        **_pores(material, inside, spacing),
    }
    if wall_area > 0.0:
        thickness = surface.thickness(THICKNESS_RAYS // 4, cell_wall)
        # A ray that starts near a cut face can leave through it, and then it is too short.
        deep = depth > float(np.median(thickness)) if len(thickness) else cell_wall
        if np.any(deep):
            thickness = surface.thickness(THICKNESS_RAYS, deep)
        if len(thickness):
            report["min_wall_thickness_mm"] = float(np.percentile(thickness, THINNEST_SHARE))
            report["median_wall_thickness_mm"] = float(np.median(thickness))
    return report


def measure_channels(side: np.ndarray, material: np.ndarray, inside: np.ndarray, spacing) -> dict[str, Any]:
    """Check that the two channels of a sheet TPMS do not meet.

    ``side`` is the level-set function: positive in one channel and negative in the other.
    """
    void = inside & ~material
    first, second = void & (side > 0.0), void & (side <= 0.0)
    contacts = 0
    for axis in range(3):
        ahead = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
        behind = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
        contacts += int(np.count_nonzero(first[ahead] & second[behind]) + np.count_nonzero(second[ahead] & first[behind]))
    volume = float(np.prod(spacing))
    sizes = [volume * int(np.count_nonzero(channel)) for channel in (first, second)]
    return {
        "channels_separated": contacts == 0 and min(sizes) > 0.0,
        "leakage_contact_voxels": contacts,
        "channel_a_volume_mm3": sizes[0],
        "channel_b_volume_mm3": sizes[1],
    }


__all__ = ["SurfaceProbe", "measure_channels", "measure_lattice"]
