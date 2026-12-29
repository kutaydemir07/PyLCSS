# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Results in the directions 1, 2, 3 of a material, and the plies of a laminate."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import FREQUENCY
from pylcss.cae.solver_backends.calculix_shells import expanded_shell_axes
from pylcss.cae.solver_backends.calculix_study_model import DeckPart, shell_plies
from pylcss.cae.solver_backends.coordinate_axes import material_basis, rotate_symmetric_tensor

# Columns of the stresses in the plane of a ply.
_IN_PLANE = {"11": 0, "22": 1, "12": 3}


def is_composite(part: DeckPart) -> bool:
    return str(part.material.get("failure_criterion") or "").endswith("(Composite)")


def material_axes(result: dict[str, Any], parts: list[DeckPart], owned: list[np.ndarray]) -> np.ndarray | None:
    """The directions 1, 2, 3 as columns at every node, ``(nodes, 3, 3)``; None when no part has its own."""
    points = np.asarray(result["mesh"].p, dtype=float).T
    axes, found = np.broadcast_to(np.eye(3), (len(points), 3, 3)).copy(), False
    for index, (part, rows) in enumerate(zip(parts, owned)):
        orientation = part.material.get("orientation")
        if not (orientation or is_composite(part)):
            continue
        found = True
        if part.shell_axes is not None:
            blocks = [(name, cells[numbers == index + 1]) for name, cells, numbers in _cells(result)]
            axes[rows] = expanded_shell_axes(blocks, *part.shell_axes, len(points))[rows]
        elif orientation:
            axes[rows] = material_basis(orientation, points[rows])
    return axes.astype(np.float32) if found else None


def cell_plies(result: dict[str, Any], parts: list[DeckPart]) -> np.ndarray | None:
    """The ply of every element, counted from the bottom; 0 outside laminates, None without one."""
    counts = [len(shell_plies(part.mesh) or ()) if part.kind == "shell" else 0 for part in parts]
    if not any(counts):
        return None
    plies = []
    for _name, cells, numbers in _cells(result):
        block = np.zeros(len(cells), dtype=int)
        for index, count in enumerate(counts):
            mine = np.flatnonzero(numbers == index + 1)
            if count:  # CalculiX writes the plies of an element one after the other.
                block[mine] = np.tile(np.arange(1, count + 1), len(mine) // count)
        plies.append(block)
    return np.concatenate(plies)


def critical_ply(result: dict[str, Any]) -> int | None:
    """The ply with the smallest safety factor of all increments."""
    fields = [snap["safety_factor"] for snap in result["increments"] if snap.get("safety_factor") is not None]
    if result.get("cell_plies") is None or not fields:
        return None
    lowest = np.fmin.reduce(fields)
    if np.isnan(lowest).all():
        return None
    cells = np.flatnonzero((result["mesh"].t == np.nanargmin(lowest)).any(axis=0))
    return int(result["cell_plies"][cells[0]]) or None


def stress_ranges(result: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Lowest and highest stress 11, 22 and 12 of all increments."""
    stresses = [rotate_symmetric_tensor(snap["stress"], result["material_axes"])[:, list(_IN_PLANE.values())]
                for snap in result["increments"] if snap.get("kind") != FREQUENCY and np.size(snap.get("stress"))]
    if not stresses:
        return {}
    lowest = np.min([np.nanmin(stress, axis=0) for stress in stresses], axis=0)
    highest = np.max([np.nanmax(stress, axis=0) for stress in stresses], axis=0)
    return dict(zip(_IN_PLANE, zip(lowest.tolist(), highest.tolist())))


def _cells(result: dict[str, Any]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Element blocks with the number of the part of each element."""
    return [(name, cells, np.asarray(numbers))
            for (name, cells), numbers in zip(result["mesh"].cell_blocks, result["cell_materials"])]
