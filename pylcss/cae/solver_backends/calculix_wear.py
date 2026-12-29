# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Archard sliding wear: solve, wear the contact surfaces, and solve the worn parts again."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_connections import Connections
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.selection import TET_FACE_CORNERS

# Corner nodes joined by each midside node of a C3D10 element.
_TET10_SIDES = ((4, 0, 1), (5, 1, 2), (6, 2, 0), (7, 0, 3), (8, 1, 3), (9, 2, 3))
# Midside nodes of the tetrahedron faces S1 to S4.
_TET10_FACE_SIDES = np.asarray(((4, 5, 6), (4, 8, 7), (5, 9, 8), (6, 9, 7)))


def _worn_surface(
    points: np.ndarray, blocks: list[np.ndarray], faces: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of tetrahedron faces, and the unit normal into the material at each.

    ``blocks`` are the cells of the model and ``faces`` (element, face) pairs: elements count from 0
    over all blocks, faces are S1 to S4. The normal is the area-weighted one of the listed faces.
    """
    elements, local = np.asarray(faces, dtype=int).T
    inward = np.zeros((points.shape[0], 3))
    worn = np.zeros(points.shape[0], dtype=bool)
    start = 0
    for cells in blocks:
        here = (elements >= start) & (elements < start + cells.shape[0])
        if np.any(here):
            if cells.shape[1] != 10:
                raise SolverBackendError("Sliding wear needs quadratic tetrahedra (Tet10) on the contact surfaces.")
            rows, face = cells[elements[here] - start], local[here] - 1
            nodes = np.take_along_axis(rows, TET_FACE_CORNERS[face], axis=1)
            xyz = points[nodes]
            area = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            into = points[rows[:, :4]].mean(axis=1) - xyz.mean(axis=1)
            area[np.einsum("ij,ij->i", area, into) < 0.0] *= -1.0
            nodes = np.hstack((nodes, np.take_along_axis(rows, _TET10_FACE_SIDES[face], axis=1)))
            for column in nodes.T:
                np.add.at(inward, column, area)
                worn[column] = True
        start += cells.shape[0]
    node_idx = np.flatnonzero(worn)
    normals = inward[node_idx]
    return node_idx, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)


def _friction_path(increments: list[dict[str, Any]], rows: np.ndarray) -> np.ndarray:
    """Contact pressure integrated over the slip path (MPa·mm) at the given result rows.

    Each increment adds its mean pressure times the change of the slip vector
    where the surfaces touch at both ends of it. The first one starts unloaded.
    """
    total = np.zeros(rows.size)
    pressure = np.zeros(rows.size)
    slip = np.zeros((rows.size, 2))
    touching = np.ones(rows.size, dtype=bool)
    for increment in increments:
        fields = increment.get("contact_fields") or {}

        def at_nodes(name: str) -> np.ndarray:
            values = fields.get(name)
            return np.zeros(rows.size) if values is None else np.nan_to_num(values[rows], nan=0.0)

        new_pressure = np.maximum(at_nodes("contact_pressure_mpa"), 0.0)
        new_slip = np.column_stack((at_nodes("contact_slip1_mm"), at_nodes("contact_slip2_mm")))
        closed = new_pressure > 0.0
        path = np.linalg.norm(new_slip - slip, axis=1)
        total += np.where(closed & touching, 0.5 * (pressure + new_pressure) * path, 0.0)
        pressure, slip, touching = new_pressure, new_slip, closed
    return total


def _worn_points(
    points: np.ndarray, blocks: list[np.ndarray], node_idx: np.ndarray, moves: np.ndarray,
) -> np.ndarray:
    """Coordinates with the worn nodes moved and the other midside nodes kept between their corners."""
    offset = np.zeros_like(points)
    offset[node_idx] = moves
    worn = np.zeros(points.shape[0], dtype=bool)
    worn[node_idx] = True
    for cells in blocks:
        if cells.shape[1] == 10:
            for mid, a, b in _TET10_SIDES:
                free = ~worn[cells[:, mid]]
                offset[cells[free, mid]] = 0.5 * (offset[cells[free, a]] + offset[cells[free, b]])
    return points + offset


def _tet_volumes(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[corners[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def _seating_shifts(
    free_axes: list[set[int]], sides: np.ndarray, inward: np.ndarray, depth: np.ndarray, pressure: np.ndarray,
) -> np.ndarray:
    """Translation (mm) of every part that closes the worn gaps, along its *free_axes* only.

    The load pushes a loose part after the wear, but CalculiX rarely
    converges from a part that floats over a gap. Where a part starts makes
    no difference to its equilibrium, so it may start in touch. ``sides`` are
    the (slave part, master part) indices of every worn node; the least
    squares weigh each node by its contact pressure.
    """
    shifts = np.zeros((len(free_axes), 3))
    unknowns = [(index, axis) for index, axes in enumerate(free_axes) for axis in sorted(axes)]
    weight = np.sqrt(np.maximum(pressure, 0.0))
    if not unknowns or not np.any(weight > 0.0):
        return shifts
    matrix = np.column_stack([
        ((sides[:, 0] == index).astype(float) - (sides[:, 1] == index)) * inward[:, axis]
        for index, axis in unknowns
    ])
    # Directions the surfaces hardly resist, such as sliding, stay at zero.
    values = np.linalg.lstsq(matrix * weight[:, None], -depth * weight, rcond=0.05)[0]
    for (index, axis), value in zip(unknowns, values):
        shifts[index, axis] = value
    return shifts


def _free_axes(parts: list[DeckPart], held_axes: list[set[int]], reports: list[dict[str, Any]]) -> list[set[int]]:
    """The global axes in which nothing but the worn contact holds each part."""
    held = {part.name: set(axes) for part, axes in zip(parts, held_axes)}
    for report in reports:
        if report["type"] != "frictional_contact":  # Bonds and other contacts hold the parts they join.
            for name in (report["component_a"], report["component_b"]):
                held[name].update(range(3))
    return [{0, 1, 2} - held[part.name] for part in parts]


def _wear_rate(settings: Any) -> float:
    """Worn depth per contact pressure and sliding distance (mm²/N)."""
    coefficient, hardness, scale = (
        float(settings.get_property(name) or 0.0) for name in ("slip_wear_coeff", "slip_wear_hardness", "slip_wear_scale"))
    rate = coefficient * scale / hardness if hardness > 0.0 else 0.0
    if not (math.isfinite(rate) and rate > 0.0):
        raise SolverBackendError("Sliding wear: the wear coefficient, hardness and scale must be above zero.")
    return rate


def solve_slip_wear(
    run: Callable[[np.ndarray], dict[str, Any]], model: DeckModel, connections: Connections,
    held_axes: list[set[int]], settings: Any,
) -> dict[str, Any]:
    """Archard sliding wear: solve, wear the frictional contact surfaces, and solve the worn parts again.

    ``run(points)`` solves the model with its nodes at *points*. Every cycle removes the wear rate
    times the contact pressure integrated over the slip path of the step.
    """
    rate, cycles = _wear_rate(settings), max(1, int(settings.get_property("slip_wear_cycles") or 1))
    worn = [contact for contact in connections.contacts if contact.friction > 0.0]
    if not worn:
        raise SolverBackendError(
            "Sliding wear needs a frictional contact interface between the parts. "
            "Without friction CalculiX reports no slip."
        )
    parts, points = model.parts, model.points
    free_axes = _free_axes(parts, held_axes, connections.reports)
    blocks = [cells + part.node_start for part in parts for _etype, cells in part.blocks]
    interfaces = [
        ((contact.slave.index, contact.master.index),
         [(contact.slave.element_start + element, face) for element, face in contact.slave_faces])
        for contact in worn]
    node_idx, inward = _worn_surface(points, blocks, [face for _parts, faces in interfaces for face in faces])
    sides = np.zeros((node_idx.size, 2), dtype=int)
    for pair, faces in interfaces:
        sides[np.isin(node_idx, _worn_surface(points, blocks, faces)[0])] = pair
    part_of_node = np.repeat(np.arange(len(parts)), [part.node_count for part in parts])
    is_worn = np.zeros(len(points), dtype=bool)
    is_worn[node_idx] = True
    corners = np.vstack([
        cells[np.any(is_worn[cells[:, :4]], axis=1), :4] for cells in blocks if cells.shape[1] == 10])
    volumes = _tet_volumes(points, corners)

    depth = np.zeros(node_idx.size)
    current = points
    shifts = solved_shifts = np.zeros((len(parts), 3))
    history: list[dict[str, float]] = []
    notes: list[str] = []
    result: dict[str, Any] = {}
    for cycle in range(1, cycles + 1):
        try:
            solved = run(current)
        except SolverBackendError as exc:
            if cycle == 1:
                raise
            raise SolverBackendError(f"Sliding wear cycle {cycle} of {cycles}: {exc}") from exc
        if solved["external_status"] == "deck_written":
            return solved
        if solved["external_status"] != "completed":
            result = result or solved
            notes.append(f"Sliding wear cycle {cycle} of {cycles} did not converge; its wear is not included.")
            break
        result, solved_shifts = solved, shifts
        rows = np.searchsorted(result["node_ids"], node_idx + 1)
        increments = result["increments"]
        fields = (increments[-1].get("contact_fields") or {}) if increments else {}
        pressure = np.zeros(node_idx.size)
        if "contact_pressure_mpa" in fields:
            pressure = np.nan_to_num(fields["contact_pressure_mpa"][rows], nan=0.0)
        # Wear evens the pressure out. When it peaks instead, the last cycle removed
        # more than the parts deform, and the error grows with every further cycle.
        if history and np.max(pressure) > 1.25 * history[-1]["max_contact_pressure_mpa"] > 0.0:
            notes.append(
                f"Sliding wear stopped at cycle {cycle} of {cycles}; the wear depth is that of {cycle - 1}. "
                f"The maximum contact pressure rose from {history[-1]['max_contact_pressure_mpa']:.3g} to "
                f"{np.max(pressure):.3g} MPa, so one cycle removes too much material. Lower the "
                "load cycles per wear cycle and use more wear cycles."
            )
            break
        removed = rate * _friction_path(increments, rows)
        depth += removed
        history.append({
            "cycle": cycle,
            "max_contact_pressure_mpa": float(np.max(pressure)),
            "cycle_max_wear_mm": float(np.max(removed)),
            "total_max_wear_mm": float(np.max(depth)),
        })
        shifts = _seating_shifts(free_axes, sides, inward, depth, pressure)
        current = _worn_points(points, blocks, node_idx, depth[:, None] * inward) + shifts[part_of_node]
        if cycle < cycles and np.any(_tet_volumes(current, corners) / volumes < 0.2):
            notes.append(
                f"Sliding wear stopped after cycle {cycle} of {cycles}: a wear depth of {np.max(depth):.3g} mm "
                "uses up the elements at the contact surface. Lower the wear per cycle or use larger elements."
            )
            break
    if not np.any(depth > 0.0):
        notes.append("The contact surfaces did not wear: no slip under pressure was found.")
    for part, shift in zip(parts, solved_shifts):
        distance = float(np.linalg.norm(shift))
        if distance > 0.0:
            notes.append(
                f"{part.name} follows the wear: it started the last cycle {distance:.3g} mm closer to the "
                "worn surface. The displacements do not include this."
            )
    wear = np.zeros(len(points))
    wear[node_idx] = depth
    result.update(wear_depth=wear, max_wear_depth=float(np.max(depth)), wear_history=history)
    result["warnings"].extend(notes)
    return result
