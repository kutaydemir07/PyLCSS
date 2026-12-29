# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Mirror symmetry, constant section and draw direction of a design."""

from __future__ import annotations

import numpy as np

from .problem import TopologyOptVoxelProblem
from .pymoto_runtime import import_pymoto

pym = import_pymoto()


def draw_sides(direction: str) -> tuple[int, tuple[bool, ...]]:
    """The axis of a draw direction and, for each die, whether it is pulled toward its positive end.

    The die of "+Z" is pulled off along +Z. "\u00b1Z" has one die on each side.
    """
    return "XYZ".index(direction[-1]), {"+": (True,), "-": (False,)}.get(direction[0], (True, False))


def material_behind(solid: np.ndarray, direction: str) -> np.ndarray:
    """The voxels that no die can clear because of *solid* voxels in front of them, and *solid*."""
    axis, sides = draw_sides(direction)
    result = np.ones_like(solid)
    for toward_positive in sides:
        result &= _from_die(np.logical_or.accumulate(_from_die(solid, axis, toward_positive), axis=0),
                            axis, toward_positive, back=True)
    return result


def _from_die(values: np.ndarray, axis: int, toward_positive: bool, back: bool = False) -> np.ndarray:
    """Turn the array so that its first axis runs from the die into the part, or turn it back."""
    if back:
        return np.moveaxis(values[::-1] if toward_positive else values, 0, axis)
    turned = np.moveaxis(values, axis, 0)
    return turned[::-1] if toward_positive else turned


class LinearControls(pym.Module):
    """Mean over mirrored voxels and over the voxels along an extrusion."""

    def __init__(self, elements: np.ndarray, active: np.ndarray, problem: TopologyOptVoxelProblem) -> None:
        super().__init__()
        self.elements, self.active = elements, active[elements]
        self.mirrors = [index for index, axis in enumerate("XYZ") if axis in problem.symmetry_axes]
        self.extrusion = (None if problem.extrusion_axis == "None"
                          else "XYZ".index(problem.extrusion_axis))

    def __call__(self, density: object) -> np.ndarray:
        values = np.asarray(density, dtype=float)
        result, grid = np.empty_like(values), values[self.elements]
        for axis in self.mirrors:
            grid = 0.5 * (grid + np.flip(grid, axis))
        if self.extrusion is not None:
            count = self.active.sum(axis=self.extrusion, keepdims=True)
            total = np.where(self.active, grid, 0.0).sum(axis=self.extrusion, keepdims=True)
            grid = np.where(self.active, total / np.maximum(count, 1), grid)
        result[self.elements] = grid
        return result

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        # Both means are symmetric matrices.
        return [self(derivative)]


class DrawDirection(pym.Module):
    """Fill the voxels that a die cannot clear, so that no undercut is left.

    A voxel is solid if a voxel between it and the die is solid: ``1 - prod(1 - x)`` over the
    voxels from the die to it. With two dies this must hold on both sides. The accumulation along
    the direction follows Langelaar, "Topology optimization for multi-axis machining", Comput.
    Methods Appl. Mech. Eng. 351, 2019. The largest density along the line would do the same, but
    its derivative is arbitrary where densities are equal, as in the uniform start.
    """

    def __init__(self, elements: np.ndarray, direction: str) -> None:
        super().__init__()
        self.elements = elements
        self.axis, self.sides = draw_sides(direction)

    def __call__(self, density: object) -> np.ndarray:
        values = np.asarray(density, dtype=float)
        empty = 1.0 - np.minimum(values[self.elements], 1.0 - 1e-9)
        self._empty, self._clear = [], []
        filled = np.ones_like(empty)
        for side in self.sides:
            self._empty.append(_from_die(empty, self.axis, side))
            self._clear.append(np.cumprod(self._empty[-1], axis=0))
            filled = filled * _from_die(1.0 - self._clear[-1], self.axis, side, back=True)
        result = np.empty_like(values)
        result[self.elements] = filled
        return result

    def _sensitivity(self, derivative: object) -> list[np.ndarray]:
        derivative = np.asarray(derivative, dtype=float)
        weights = derivative[self.elements]
        gradient = np.zeros_like(weights)
        for index, side in enumerate(self.sides):
            other = 1.0
            if len(self.sides) == 2:
                other = _from_die(1.0 - self._clear[1 - index], self.axis, self.sides[1 - index], back=True)
            along = _from_die(weights * other, self.axis, side) * self._clear[index]
            behind = np.cumsum(along[::-1], axis=0)[::-1] / self._empty[index]
            gradient += _from_die(behind, self.axis, side, back=True)
        result = np.empty_like(derivative)
        result[self.elements] = gradient
        return [result]


def check_shape_controls(part: np.ndarray, solid: np.ndarray, problem: TopologyOptVoxelProblem) -> None:
    """Raise an error if the part or its non-design regions do not fit the shape controls."""
    state = np.where(solid, 2, part.astype(int))
    for index, axis in enumerate("XYZ"):
        if axis in problem.symmetry_axes and not np.array_equal(state, np.flip(state, index)):
            raise ValueError("The design space and the non-design regions must be "
                             f"symmetric about the {axis} mid-plane.")
    if problem.extrusion_axis != "None":
        sections = np.moveaxis(state, "XYZ".index(problem.extrusion_axis), 0)
        sections = sections[sections.any(axis=(1, 2))]
        if not np.all(sections == sections[0]):
            raise ValueError("Extrusion needs a constant cross-section of design space "
                             "and non-design regions along its axis.")
    if problem.draw_direction != "None":
        occupied = np.moveaxis(state > 0, draw_sides(problem.draw_direction)[0], 0)
        before = np.logical_or.accumulate(occupied, axis=0)
        after = np.logical_or.accumulate(occupied[::-1], axis=0)[::-1]
        if np.any(before & after & ~occupied):
            raise ValueError("A draw direction needs a design space without gaps along that direction.")
