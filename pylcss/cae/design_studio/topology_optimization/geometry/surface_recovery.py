# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Turn the densities of an optimized part into a closed surface."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from functools import cache
from typing import Any

import numpy as np
from manifold3d import Manifold
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.optimize import brentq, root_scalar
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from ..configuration.length_scale import MIN_FEATURE_ELEMENTS
from .edge_rounding import with_round_edges
from .member_volume import with_least_thickness, with_member_volume, without_waves
from .part_boundary import PartBoundary, mesh_from_solid, solid_from_mesh
from .rolled_edges import RolledEdges
from .surface_smoothing import (
    SMALL_UNION_SIZE, UNION_SIZE, Transition, beside_design, depth_in_layers, distance_to_level, ending_in_layers,
    without_narrow_gaps, without_steps,
)

# Voxels around the grid, and voxels by which the densities are continued past the design space
MARGIN = 3
REACH = 2.0
# The same for the smoothed densities, whose filter is wider
SMOOTH_MARGIN = 6
SMOOTH_REACH = 3.0
# The surface is sampled at half the voxel size, unless the grid would get larger than this.
MAX_FINE_SAMPLES = 40_000_000
# Range in which the level is searched, and accuracy of the level
LEVELS = (0.05, 0.95)
LEVEL_TOLERANCE = 1e-3
# Smallest difference between a sample and the level
CLEARANCE = 1e-4
# Volume of the smallest piece and of the smallest cavity in voxels: a ball with the smallest member size.
# The optimization cannot make a smaller one. It is left where the densities just pass the level, or
# where the cut with the part leaves a corner.
SMALLEST_SHELL = np.pi / 6.0 * MIN_FEATURE_ELEMENTS**3
# A cavity is filled if it is smaller than this share of the material. It could not be cleaned of powder
# or chips, and filling it only makes the part stiffer. A larger one can be the inside of a box beam.
FILLED_CAVITY = 0.01
# The smoothed surface moves by a part of a voxel to get the volume of the recovered one: the first trial,
# the largest move, its accuracy and the largest difference that is left in the volume.
FIRST_MOVE = -0.1
LARGEST_MOVE = 1.0
# Times that the rounded edges are made. They move a little with the surface.
ROUNDINGS = 2
MOVE_TOLERANCE = 0.01
VOLUME_TOLERANCE = 5e-3
# Radius of the outer edges of the part in voxels, about that of the edges of the design
EDGE_RADIUS = 1.0
# Material that was this deep inside, in voxels, and is this far outside now was a thin member, which is lost. Up to
# this many such voxels are only the end of an edge.
MEMBER_DEPTH, LOST_MEMBER, END_OF_EDGE = 0.5, 1.0, 4
# A design is extruded if its densities differ less than this along an axis.
CONSTANT = 0.05
# The surface may move by this share of a voxel when flat areas get fewer triangles.
SIMPLIFICATION = 0.005
# Standard deviation of the filter for the normals, in samples
NORMAL_WIDTH = 1.0


class SurfaceRecovery:
    """The surfaces where the densities *values* of a part reach a level.

    The densities are continued a little past the faces of the design space. The surface is then cut
    with the part and joined with the non-design layers. So their faces stay exact, also where they
    are curved, and no two faces nearly coincide.

    The smoothed surface gets a part with round outer edges, so that they fit to the design. The
    *sharp_faces* keep their edges. If they are None, the whole part stays as it is.
    """

    def __init__(self, values: np.ndarray, design_space: np.ndarray,
                 bounds: tuple[np.ndarray, np.ndarray], part: Any,
                 non_design_shapes: Sequence[Any] = (), sharp_faces: Sequence[Any] | None = None,
                 material: np.ndarray | None = None) -> None:
        """*design_space* marks the voxels of the part outside the non-design layers.

        With the *material* of the voxels, every member of the smoothed surface keeps its volume, and the
        transitions to the non-design layers come on top. Otherwise only the whole design keeps its volume, and
        the members get thinner by what the transitions need.
        """
        lower, upper = (np.asarray(value, dtype=float) for value in bounds)
        self.spacing = (upper - lower) / np.asarray(values.shape)
        self.smallest_shell = SMALLEST_SHELL * float(np.prod(self.spacing))
        self.boundary = PartBoundary(part, non_design_shapes)
        self.sharp_faces = sharp_faces
        self.material = material
        # Whether the samples are distances in voxels to a surface whose members keep their own volume
        self.keeps_members = False
        self.exact_faces = [] if material is None else [face for shape in non_design_shapes for face in shape.Faces()]
        self.lower = lower
        self.values, self.design_space = np.asarray(values, dtype=float), np.asarray(design_space, dtype=bool)
        self.constant_axis = _constant_axis(self.values, self.design_space)
        if self.constant_axis is not None and self._ends_at_non_design_material(self.constant_axis):
            self.constant_axis = None
        self._sample(_continued(self.values, self.design_space, MARGIN, REACH), MARGIN)

    def extent(self, axis: int) -> tuple[float, float]:
        """First and last coordinate of the design space along *axis*."""
        others = tuple(other for other in range(3) if other != axis)
        filled = np.flatnonzero(self.design_space.any(axis=others))
        return tuple(float(self.lower[axis] + place * self.spacing[axis]) for place in (filled[0], filled[-1] + 1))

    def _ends_at_non_design_material(self, axis: int) -> bool:
        """Whether a non-design layer lies before or behind the design space along *axis*.

        The design then changes along the axis, because it gets a transition to the layer.
        """
        if not self.boundary.layers:
            return False
        box, (first, last) = self.boundary.kept().bounding_box(), self.extent(axis)
        reach = 0.5 * self.spacing[axis]
        return box[axis] < first - reach or box[axis + 3] > last + reach

    def _sample(self, values: np.ndarray, margin: int) -> None:
        """Take the samples from the voxels *values*, which have a *margin* around the grid."""
        # Position of the first sample, the center of a voxel in the margin
        self.origin = self.lower + (0.5 - margin) * self.spacing
        self.step = self.spacing
        if 8 * values.size <= MAX_FINE_SAMPLES:
            for axis in range(3):
                values = _with_midpoints(values, axis)
            self.step = 0.5 * self.spacing
        self.samples = np.pad(values, 1).astype(np.float32)
        self.origin = self.origin - self.step

    def smoothed(self, level: float) -> SurfaceRecovery:
        """The design at *level* without the steps of the voxels, as a field that is 0 on its surface.

        The non-design layers are part of the smooth surface: they have rounded edges and transitions to the
        design, and only the faces of the part are exact. The volume stays the same. A design that would lose
        a member, fall apart or get new holes keeps the edges of the part, and its steps if that does not help.
        """
        recovered = self.shells(level)
        volume, (bodies, holes) = sum(shell.volume() for shell in recovered), _bodies_and_holes(recovered)
        round_part = None if self.sharp_faces is None else with_round_edges(
            self.boundary.shape, [*self.sharp_faces, *self.exact_faces], EDGE_RADIUS * float(np.max(self.spacing)),
            self.constant_axis)
        for boundary in (*([] if round_part is None else [self.boundary.with_part(round_part)]), self.boundary):
            smooth = self._smoothed(level, volume, boundary)
            if smooth is not None:
                found = _bodies_and_holes(smooth._shells(0.0))
                # With members of the right size a new hole does no harm; the other surface has thin ones.
                if found[0] == bodies and (found[1] <= holes or self.material is not None):
                    return smooth
        exact = copy(self)
        exact.samples = self.samples - np.float32(level)
        return exact

    def _smoothed(self, level: float, volume: float, boundary: PartBoundary) -> SurfaceRecovery | None:
        smooth = copy(self)
        smooth.keeps_members = self.material is not None
        # Layers that are joined with members of their own volume stay exactly as they are.
        smooth.boundary = boundary.without_layers() if self.material is None else boundary
        voxel = float(np.max(self.spacing))
        smooth._sample(self._extruded(
            _continued(self.values, self.design_space, SMOOTH_MARGIN, SMOOTH_REACH)), SMOOTH_MARGIN)
        centers = [start + step * (np.arange(-SMOOTH_MARGIN, count + SMOOTH_MARGIN) + 0.5)
                   for start, step, count in zip(self.lower, self.spacing, self.values.shape)]
        part = mesh_from_solid(boundary.part)
        vertices, triangles = smooth.contour(level)
        before = distance_to_level(vertices, triangles, centers, voxel)
        inside = np.pad(self.design_space, SMOOTH_MARGIN)
        if self.material is None:
            values = self._extruded(without_steps(before))
            # As many voxels of the design space are above the new level as before.
            level = float(np.quantile(values[inside], np.mean(self.values[self.design_space] < level)))
            smooth._sample(values, SMOOTH_MARGIN)
            vertices, triangles = smooth.contour(level)
        else:
            vertices = without_waves(vertices, triangles, voxel)
        axes = [start + step * np.arange(count)
                for start, step, count in zip(smooth.origin, smooth.step, smooth.samples.shape)]
        design = distance_to_level(vertices, triangles, axes, voxel)
        if self.material is not None:
            if self.constant_axis is not None:
                # The filter rounds the two ends of an extruded design, which lie outside of the part.
                middle = [design.shape[self.constant_axis] // 2]
                design = np.broadcast_to(np.take(design, middle, axis=self.constant_axis), design.shape)
            design = with_member_volume(design, self._extruded(
                _continued(self.material, self.design_space, SMOOTH_MARGIN, SMOOTH_REACH)), inside)
        step = float(np.max(smooth.step)) / voxel
        to_part = whole_part = distance_to_level(*part, axes, voxel)
        if self.constant_axis is not None:
            whole_part = distance_to_level(self._without_ends(part[0]), part[1], axes, voxel)
        kept = layers = None
        if boundary.layers:
            kept = depth_in_layers(mesh_from_solid(boundary.kept()), part, to_part, axes, voxel,
                                   2.0 * boundary.tolerance, self.constant_axis, collar=self.material is None)
        if self.material is not None:
            design = with_least_thickness(design, whole_part, kept, step, extruded=self.constant_axis is not None)
        beside = 1.0 if self.material is None else beside_design(design)
        if boundary.layers:
            if self.material is not None:
                kept = ending_in_layers(kept, design)
            layers = Transition(design, kept, step, self.constant_axis,
                                UNION_SIZE if self.material is None else SMALL_UNION_SIZE)
        to_sharp = None
        if self.sharp_faces:
            to_sharp = np.abs(distance_to_level(*_mesh_of_faces(self.sharp_faces, boundary.tolerance), axes, voxel))
        to_part = without_narrow_gaps(whole_part, step)
        faces, edges = Transition(design, to_part, step, self.constant_axis), RolledEdges(to_part, step)

        def moved(move: float) -> np.ndarray:
            result = faces.on_faces(design + np.float32(move))
            return result if layers is None else layers.union(result)

        move = 0.0
        for _ in range(ROUNDINGS):
            rounding = edges.rounding(moved(move), kept)

            def excess(move: float) -> float:
                whole = moved(move)
                cut = np.minimum(whole, to_part) + rounding
                smooth.samples = faces.sharp_near(cut, whole, to_sharp, 1.0 - beside).astype(np.float32)
                return sum(shell.volume() for shell in smooth._shells(0.0)) - volume

            if self.material is not None:
                excess(move)
                break
            search = root_scalar(excess, method="secant", x0=move, x1=move + FIRST_MOVE, xtol=MOVE_TOLERANCE,
                                 maxiter=10)
            move = search.root
            if abs(move) > LARGEST_MOVE:
                return None
        if self.material is None and abs(excess(move)) > VOLUME_TOLERANCE * volume:
            return None
        at_centers = (slice(1, -1, round(float(np.max(self.spacing / smooth.step)))),) * 3
        lost = smooth.samples[at_centers][inside & (before > MEMBER_DEPTH)] < -LOST_MEMBER
        return None if np.count_nonzero(lost) > END_OF_EDGE else smooth

    def _without_ends(self, vertices: np.ndarray) -> np.ndarray:
        """The vertices of the part, stretched until its two ends are far outside the samples. Only the part
        itself cuts an extruded design there, without a rounded edge."""
        axis = self.constant_axis
        middle, half = np.mean(self.extent(axis)), 0.5 * np.ptp(self.extent(axis))
        result = vertices.copy()
        result[:, axis] = middle + (result[:, axis] - middle) * (1.0 + 4 * SMOOTH_MARGIN * self.spacing[axis] / half)
        return result

    def _extruded(self, values: np.ndarray) -> np.ndarray:
        """The *values* of a constant design with its middle section everywhere along the axis. The filter
        would make the section smaller near the ends."""
        axis = self.constant_axis
        if axis is None:
            return values
        low, high = self.extent(axis)
        middle = SMOOTH_MARGIN + int((0.5 * (low + high) - self.lower[axis]) / self.spacing[axis])
        return np.broadcast_to(np.take(values, [middle], axis=axis), values.shape)

    def contour(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Evenly spaced triangles where the densities reach *level*, past the faces of the design space."""
        # The triangles around a sample that is exactly at the level would not close.
        at_level = np.abs(self.samples - level) < CLEARANCE
        samples = np.where(at_level, np.float32(level - CLEARANCE), self.samples)
        # An extruded design goes on to the last samples. Void there closes its two ends.
        samples = np.pad(samples[1:-1, 1:-1, 1:-1], 1, constant_values=np.float32(level - 1.0))
        vertices, faces, _, _ = marching_cubes(samples, level)
        # The faces of scikit-image turn inward.
        return self.without_small_shells(self.origin + vertices * self.step, faces[:, ::-1])

    def without_small_shells(self, vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mesh without the pieces and cavities that are smaller than *smallest_shell*."""
        following = np.roll(faces, -1, axis=1)
        edges = sparse.coo_matrix((np.ones(faces.size), (faces.ravel(), following.ravel())),
                                  shape=(len(vertices), len(vertices)))
        count, shell = connected_components(edges, directed=False)
        # Six times the volume between each edge, the center of its face and the origin
        corners = vertices[faces]
        cross = np.cross(corners, vertices[following])
        volumes = np.bincount(
            shell[faces[:, 0]], np.einsum("fd,fkd->f", corners.mean(axis=1), cross) / 6.0, minlength=count)
        large = np.abs(volumes) >= self.smallest_shell
        if large.all() or not large.any():
            return vertices, faces
        kept = large[shell]
        number = np.cumsum(kept) - 1
        return vertices[kept], number[faces[kept[faces[:, 0]]]]

    def design_solid(self, level: float) -> Manifold:
        """The material inside the contour, before it is cut with the part."""
        solid = solid_from_mesh(*self.contour(level), "The optimized surface")
        return solid.simplify(SIMPLIFICATION * float(np.min(self.spacing)))

    def shells(self, level: float) -> list[Manifold]:
        """The bodies of the part at this *level*, and their cavities, which have a negative volume."""
        shells = self._shells(level)
        if not shells:
            raise ValueError("No material is left at this threshold.")
        return shells

    def _shells(self, level: float) -> list[Manifold]:
        return self.shells_in_part(self.design_solid(level)) if self.samples.max() > level + CLEARANCE else []

    def shells_in_part(self, design: Manifold) -> list[Manifold]:
        """The shells of a *design* that is cut with the part and joined with the non-design layers.

        Small cavities are filled, but not the ones that the part has itself. Those are kept from the size
        of a voxel.
        """
        shells = self.boundary.restore(design).decompose()
        bodies = [shell for shell in shells if shell.volume() >= self.smallest_shell]
        filled = FILLED_CAVITY * sum(body.volume() for body in bodies)
        return bodies + [
            shell for shell in shells
            if -shell.volume() >= filled
            or -shell.volume() >= np.prod(self.spacing) and not self.boundary.is_material(_turned(shell))]

    def level_with_volume(self, volume: float) -> float:
        """The level whose surface encloses *volume*, or the closest one."""
        @cache
        def excess(level: float) -> float:
            return sum(shell.volume() for shell in self._shells(level)) - volume

        low, high = LEVELS
        if excess(low) <= 0.0:
            return low
        if excess(high) >= 0.0:
            return high
        return float(brentq(excess, low, high, xtol=LEVEL_TOLERANCE))

    def surface(self, level: float) -> dict[str, Any]:
        """The surface at *level* as triangles, with its volume and its bodies."""
        shells = self.shells(level)
        volumes = [shell.volume() for shell in shells]
        vertices, faces = _joined_mesh(shells)
        return {
            "vertices": vertices,
            "faces": faces,
            # Marks the triangles that lie on the CAD faces. The others are shown with these normals.
            "cad_triangles": np.concatenate([self.boundary.cad_triangles(shell) for shell in shells]),
            "normals": self._normals(vertices),
            "volume": sum(volumes),
            "is_watertight": True,
            # The surface is already cut with the exact CAD faces of the part, and contains its non-design layers.
            "has_part_faces": True,
            "surface_quality": {
                "is_watertight": True,
                "positive_outer_shell_count": sum(volume > 0.0 for volume in volumes),
                "negative_cavity_shell_count": sum(volume < 0.0 for volume in volumes),
            },
        }


    def _normals(self, vertices: np.ndarray) -> np.ndarray:
        """Outward unit normals of the surface at the *vertices*, from the slope of the samples.

        The triangles are about as long as the distance of the samples. Normals from them would show each one.
        """
        slopes = np.gradient(gaussian_filter(self.samples, NORMAL_WIDTH), *self.step)
        places = ((vertices - self.origin) / self.step).T
        slope = np.stack([map_coordinates(one, places, order=1, mode="nearest") for one in slopes], axis=1)
        if self.constant_axis is not None:
            slope[:, self.constant_axis] = 0.0
        return -slope / np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), np.finfo(np.float32).tiny)


def _bodies_and_holes(shells: list[Manifold]) -> tuple[int, int]:
    return sum(shell.volume() > 0.0 for shell in shells), sum(shell.genus() for shell in shells)


def _turned(cavity: Manifold) -> Manifold:
    """The inside of a cavity as a solid."""
    vertices, faces = mesh_from_solid(cavity)
    return solid_from_mesh(vertices, faces[:, ::-1], "A cavity")


def _joined_mesh(shells: list[Manifold]) -> tuple[np.ndarray, np.ndarray]:
    meshes = [mesh_from_solid(shell) for shell in shells]
    first = np.cumsum([0] + [len(vertices) for vertices, _ in meshes])
    return (np.concatenate([vertices for vertices, _ in meshes]),
            np.concatenate([faces + start for (_, faces), start in zip(meshes, first)]))


def _mesh_of_faces(faces: Sequence[Any], tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of CAD faces."""
    meshes = [face.tessellate(tolerance) for face in faces]
    first = np.cumsum([0] + [len(points) for points, _ in meshes])
    return (np.array([point.toTuple() for points, _ in meshes for point in points]),
            np.concatenate([np.array(triangles) + start for (_, triangles), start in zip(meshes, first)]))


def _constant_axis(values: np.ndarray, design_space: np.ndarray) -> int | None:
    """The axis along which the design does not change, if there is one."""
    for axis in range(3):
        others = tuple(other for other in range(3) if other != axis)
        filled = design_space.any(axis=others)
        space, densities = np.compress(filled, design_space, axis), np.compress(filled, values, axis)
        if np.array_equal(space.any(axis=axis), space.all(axis=axis)) and np.ptp(densities, axis=axis).max() < CONSTANT:
            return axis
    return None


def _continued(values: np.ndarray, design_space: np.ndarray, margin: int, reach: float) -> np.ndarray:
    """Give the voxels up to *reach* around the design space the density of its nearest voxel."""
    design_space, values = np.pad(design_space, margin), np.pad(values, margin)
    distance, nearest = distance_transform_edt(~design_space, return_indices=True)
    return np.where(distance <= reach, values[tuple(nearest)], 0.0)


def _with_midpoints(values: np.ndarray, axis: int) -> np.ndarray:
    """Add the values halfway between the samples along *axis*, by cubic interpolation."""
    values = np.moveaxis(values, axis, 0)
    around = np.pad(values, [(1, 1), (0, 0), (0, 0)], mode="edge")
    result = np.empty((2 * len(values) - 1, *values.shape[1:]))
    result[::2] = values
    result[1::2] = (9.0 * (around[1:-2] + around[2:-1]) - around[:-3] - around[3:]) / 16.0
    return np.moveaxis(result, 0, axis)
