# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Data classes for the loads and supports of a topology optimization."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _finite_tuple(values: Any, length: int, label: str) -> tuple[float, ...]:
    """Convert to a tuple of finite numbers."""
    try:
        if isinstance(values, (str, bytes)):
            raise ValueError
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {length} finite numbers.") from exc
    if len(result) != length or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} must contain {length} finite numbers.")
    return result


def _integer(value: Any, label: str) -> int:
    """Convert to int; a value with decimals is an error."""
    try:
        result = int(value)
        if isinstance(value, (bool, np.bool_)) or float(value) != result:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be an integer.") from exc
    return result


def _support_dofs(values: Any, label: str, *, allow_empty: bool = False) -> list[int]:
    try:
        result = [_integer(value, label) for value in values]
    except TypeError as exc:
        raise ValueError(f"{label} must be a list of X, Y, and/or Z DOFs.") from exc
    if (not result and not allow_empty) or any(
        value not in (0, 1, 2) for value in result
    ):
        raise ValueError(f"{label} must constrain X, Y, and/or Z.")
    return result


def _box_coordinates(values: Any, label: str) -> tuple[float, ...]:
    result = _finite_tuple(values, 6, label)
    if not all(0.0 <= value <= 1.0 for value in result):
        raise ValueError(f"{label} coordinates must be in [0, 1].")
    if any(result[index] > result[index + 1] for index in (0, 2, 4)):
        raise ValueError(f"{label} intervals must be ordered.")
    return result


@dataclass
class BoundaryMesh:
    """Selected CAD surface/line in fractional coordinates, with no thickness.

    Cells contain one vertex, two edge vertices, or three triangle vertices.
    Forces are integrated resultants per cell; supports constrain sampled
    boundary nodes. The densities are not changed.
    """

    vertices: Any
    cells: Any
    cell_forces: Any = None
    fixed_dofs: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Check the geometry and the conditions."""
        try:
            vertices = np.asarray(self.vertices, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Boundary vertices must contain finite XYZ coordinates."
            ) from exc
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.all(np.isfinite(vertices))
            or np.any(vertices < 0.0)
            or np.any(vertices > 1.0)
        ):
            raise ValueError(
                "Boundary vertices must be a non-empty (N, 3) array in [0, 1]."
            )
        try:
            cells = np.asarray(self.cells, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Boundary cells must contain vertex index rows.") from exc
        if (
            cells.ndim != 2
            or cells.shape[1] not in (1, 2, 3)
            or len(cells) == 0
            or not np.all(np.isfinite(cells))
            or np.any(cells != np.floor(cells))
            or np.any(cells < 0)
            or np.any(cells >= len(vertices))
        ):
            raise ValueError(
                "Boundary cells must contain 1, 2, or 3 valid integer vertex "
                "indices per row."
            )
        forces = None
        if self.cell_forces is not None:
            try:
                forces = np.asarray(self.cell_forces, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "Boundary forces must contain finite XYZ vectors."
                ) from exc
            if forces.shape != (len(cells), 3) or not np.all(np.isfinite(forces)):
                raise ValueError(
                    "Boundary forces must contain one finite XYZ vector per cell."
                )
        dofs = _support_dofs(self.fixed_dofs, "Boundary support", allow_empty=True)
        self.vertices = vertices
        self.cells = cells.astype(np.intp)
        self.cell_forces = forces
        self.fixed_dofs = dofs


@dataclass
class LoadCase:
    """Loads that act at the same time; their compliance is multiplied by the weight in the goal."""

    name: str = "LC1"
    weight: float = 1.0
    # Total force on the nodes of a box: (x0, x1, y0, y1, z0, z1, fx, fy, fz)
    box_forces: list[tuple[float, ...]] = field(default_factory=list)
    boundary_forces: list[BoundaryMesh] = field(default_factory=list)
    # Gravity (mm/s^2). Its load is the weight of the current design, so it changes with the
    # densities.
    accelerations: list[tuple[float, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.name = str(self.name or "Load case")
        self.weight = float(self.weight)
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(f"Load case {self.name!r} weight must be finite and positive.")
        for boundary in self.boundary_forces:
            boundary.validate()
            if boundary.cell_forces is None:
                raise ValueError(f"Load case {self.name!r} has a boundary without forces.")
        boxes = []
        for box in self.box_forces:
            box = _finite_tuple(box, 9, f"Load case {self.name!r} box force")
            _box_coordinates(box[:6], f"Load case {self.name!r} box")
            boxes.append(box)
        self.box_forces = boxes
        self.accelerations = [
            _finite_tuple(value, 3, f"Load case {self.name!r} gravity acceleration")
            for value in self.accelerations
        ]
        if not self.has_load():
            raise ValueError(f"Load case {self.name!r} must contain a non-zero force.")

    def has_load(self) -> bool:
        """Compare with exactly zero, so that the answer does not depend on the unit."""
        return (
            any(np.any(boundary.cell_forces != 0.0) for boundary in self.boundary_forces)
            or any(value != 0.0 for box in self.box_forces for value in box[6:])
            or any(value != 0.0 for vector in self.accelerations for value in vector)
        )


@dataclass
class VoxelBC:
    """Supports and load cases on a voxel grid.

    Positions are fractions of the grid extent in [0, 1]. The directions 0, 1 and 2 are X, Y and Z.
    """

    # Supported nodes of a box: (x0, x1, y0, y1, z0, z1, directions)
    fixed_boxes: list[tuple[Any, ...]] = field(default_factory=list)
    boundary_supports: list[BoundaryMesh] = field(default_factory=list)
    load_cases: list[LoadCase] = field(default_factory=list)

    def __post_init__(self) -> None:
        supports = []
        for box in self.fixed_boxes:
            if len(box) != 7:
                raise ValueError("A support box needs six coordinates and its directions.")
            supports.append((*_box_coordinates(box[:6], "Support box"),
                             _support_dofs(box[6], "Support box")))
        self.fixed_boxes = supports
        for boundary in self.boundary_supports:
            boundary.validate()

    def has_support(self) -> bool:
        return bool(self.fixed_boxes) or any(
            boundary.fixed_dofs for boundary in self.boundary_supports
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoxelBC:
        """Restore the conditions from ``dataclasses.asdict``, the form that a result stores."""
        def surfaces(entries) -> list[BoundaryMesh]:
            return [BoundaryMesh(**entry) for entry in entries]

        cases = [LoadCase(**{**case, "boundary_forces": surfaces(case["boundary_forces"])})
                 for case in data["load_cases"]]
        return cls(fixed_boxes=data["fixed_boxes"], boundary_supports=surfaces(data["boundary_supports"]),
                   load_cases=cases)
