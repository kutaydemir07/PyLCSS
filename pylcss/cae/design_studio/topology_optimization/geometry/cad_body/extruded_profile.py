# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CAD solid of a design with a constant section: an extruded profile of lines and tangent curves."""

from __future__ import annotations

from collections.abc import Callable

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import find_contours, points_in_poly

from ..surface_recovery import SurfaceRecovery
from .brep import solid_volume

# All lengths are in voxels. The profile reaches this far past the part.
OVERHANG = 2.0
# Distance of the points on an outline, and of those that a curve goes through
SPACING, CURVE_SPACING = 0.5, 1.5
# A stretch is straight if its points are this close to a line on average (root mean square).
STRAIGHTNESS = 0.06
# The curve beside a line starts this far before the end of the straight stretch.
TRIMMED = 1.0
SHORTEST_LINE = 4.0

# From places in the plane of the profile to points of the CAD body
Placement = Callable[[np.ndarray], cq.Vector]


def extruded_solid(recovery: SurfaceRecovery) -> tuple[cq.Shape, dict[str, float]]:
    """The solid of a smoothed design that is constant along an axis, and how well it follows the design."""
    axis, voxel = recovery.constant_axis, float(np.max(recovery.spacing))
    across = [other for other in range(3) if other != axis]
    low, high = recovery.extent(axis)
    start, stop = low - OVERHANG * voxel, high + OVERHANG * voxel

    def placed(place: np.ndarray) -> cq.Vector:
        coordinates = np.full(3, start)
        coordinates[across] = place
        return cq.Vector(*coordinates)

    outlines = _outlines(recovery, axis, 0.5 * (low + high))
    wires = [cq.Wire.assembleEdges(profile_edges(points, voxel, placed)) for points in outlines]
    along = cq.Vector(*(stop - start if other == axis else 0.0 for other in range(3)))
    solids = []
    for outer, wire in zip(outlines, wires):
        if _area(outer) > 0.0:
            holes = [other for points, other in zip(outlines, wires)
                     if _area(points) < 0.0 and points_in_poly(points[:1], outer)[0]]
            solids.append(cq.Solid.extrudeLinear(wire, holes, along))
    solid = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
    if not solids or not solid.isValid() or solid_volume(solid.wrapped) <= 0.0:
        raise RuntimeError("The curves of the profile cross each other.")
    distance = np.concatenate([
        _distances(points, wire, across, voxel) for points, wire in zip(outlines, wires)])
    return solid, {"mean_deviation": float(distance.mean()), "maximum_deviation": float(distance.max()),
                   "largest_angle_between_smooth_faces": 0.0}


def _outlines(recovery: SurfaceRecovery, axis: int, height: float) -> list[np.ndarray]:
    """The closed curves of the design in its middle plane, counterclockwise around the material."""
    across = [other for other in range(3) if other != axis]
    place = int(round((height - recovery.origin[axis]) / recovery.step[axis]))
    section = np.take(recovery.samples, place, axis=axis)
    low, high = recovery.extent(axis)
    curves = [(recovery.origin[across] + contour[:-1] * recovery.step[across])[::-1]
              for contour in find_contours(section, 0.0)]
    return [points for points in curves if abs(_area(points)) * (high - low) >= recovery.smallest_shell]


def _area(points: np.ndarray) -> float:
    x, y = points.T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def profile_edges(points: np.ndarray, voxel: float, placed: Placement) -> list[cq.Edge]:
    """Lines where the closed curve through *points* is straight, and tangent curves between them."""
    points = _evenly_spaced(points, SPACING * voxel)
    count, trimmed = len(points), int(round(TRIMMED / SPACING))
    lines = []
    for first, length in straight_stretches(points, STRAIGHTNESS * voxel, int((SHORTEST_LINE + 2.0 * TRIMMED) / SPACING)):
        # The ends of a long stretch can bend away from the line, so the line is fitted to the rest again.
        for _ in range(2):
            stretch = points[np.arange(first, first + length + 1) % count]
            center = stretch.mean(axis=0)
            along, normal = np.linalg.svd(stretch - center)[2]
            on_line = np.flatnonzero(np.abs((stretch - center) @ normal) < STRAIGHTNESS * voxel)
            first, length = first + on_line[0], on_line[-1] - on_line[0]
        first, length = first + trimmed, length - 2 * trimmed
        if length * SPACING < SHORTEST_LINE:
            continue
        along = along * np.sign(along @ (stretch[-1] - stretch[0]))
        ends = [center + (points[place % count] - center) @ along * along for place in (first, first + length)]
        lines.append((first, first + length, along, *ends))
    if not lines:
        chosen = np.linspace(0, count, max(int(count * SPACING / CURVE_SPACING), 6), endpoint=False).astype(int)
        return [cq.Edge.makeSpline([placed(place) for place in points[chosen]], periodic=True)]
    edges = []
    for (_, stop, along, start_place, stop_place), following in zip(lines, lines[1:] + lines[:1]):
        edges.append(cq.Edge.makeLine(placed(start_place), placed(stop_place)))
        gap = (following[0] - stop) % count
        chosen = stop + np.linspace(0, gap, max(int(gap * SPACING / CURVE_SPACING), 1) + 1).round().astype(int)[1:-1]
        curve = np.array([stop_place, *points[chosen % count], following[3]])
        # With lengths as parameters, tangents of length 1 make no loops at the ends.
        lengths = np.cumsum([0.0, *np.linalg.norm(np.diff(curve, axis=0), axis=1)])
        origin = placed(np.zeros(2))
        edges.append(cq.Edge.makeSpline(
            [placed(place) for place in curve], tangents=[placed(along) - origin, placed(following[2]) - origin],
            parameters=lengths.tolist(), scale=False))
    return edges


def _evenly_spaced(points: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.concatenate([points, points[:1]])
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    places = np.linspace(0.0, length[-1], max(int(round(length[-1] / spacing)), 12), endpoint=False)
    return np.stack([np.interp(places, length, closed[:, axis]) for axis in range(2)], axis=1)


def straight_stretches(points: np.ndarray, tolerance: float, shortest: int) -> list[tuple[int, int]]:
    """First point and number of steps of the straight stretches of a closed curve, longest first, in the
    order of the curve. They do not overlap."""
    count = len(points)
    x, y = np.concatenate([points, points]).T - points.mean(axis=0)[:, None]
    sums = np.pad(np.cumsum([x, y, x * x, x * y, y * y], axis=1), ((0, 0), (1, 0)))
    # Longest straight stretch from every point with at most so many steps
    longest = np.zeros((count, count), dtype=np.int32)
    first = np.arange(count)
    for steps in range(shortest, count):
        size = steps + 1
        sx, sy, sxx, sxy, syy = (sums[:, first + size] - sums[:, first]) / size
        xx, xy, yy = sxx - sx * sx, sxy - sx * sy, syy - sy * sy
        square = 0.5 * (xx + yy - np.hypot(xx - yy, 2.0 * xy))
        longest[:, steps] = np.where(square < tolerance**2, steps, longest[:, steps - 1])
    found, free = [], np.ones(count, dtype=bool)
    while True:
        # Steps from every point to the next one that is taken
        taken = np.flatnonzero(~np.concatenate([free, free]))
        room = np.full(count, count - 1) if not taken.size else np.append(taken, 2 * count)[
            np.searchsorted(taken, first)] - first - 1
        best = longest[first, np.clip(room, 0, count - 1)]
        start = int(np.argmax(best))
        if best[start] < shortest:
            return sorted(found)
        found.append((start, int(best[start])))
        free[np.arange(start, start + best[start] + 1) % count] = False


def _distances(points: np.ndarray, wire: cq.Wire, across: list[int], voxel: float) -> np.ndarray:
    """Distance of each point to the curves of the profile."""
    places = []
    for edge in wire.Edges():
        curve = edge._geomAdaptor()
        number = max(int(edge.Length() / (0.1 * voxel)), 2)
        for parameter in np.linspace(curve.FirstParameter(), curve.LastParameter(), number):
            place = curve.Value(float(parameter))
            places.append((place.X(), place.Y(), place.Z()))
    return cKDTree(np.array(places)[:, across]).query(points)[0]
