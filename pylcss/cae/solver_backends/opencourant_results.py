# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Build the result of a crash study from the output of OpenCourant."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pylcss.cae.crash.evaluation import measure_crash_result
from pylcss.cae.solver_backends.mesh import (
    crash_part_of_nodes,
    element_density_thickness,
    is_shell_mesh,
    mesh_to_tet4,
    shell_deck_elements,
    shell_quad_triangles,
)
from pylcss.cae.solver_backends.opencourant_animation import Frame, nominal_thickness
from pylcss.input_values import as_bool
from pylcss.process_utils import windows_io_path

_CYCLE_LINE = re.compile(r"^\s*\d+\s+([-+0-9.Ee]+)\s+[-+0-9.Ee]+\s+[A-Z]")
_SPRING_RUPTURE = re.compile(r"RUPTURE OF SPRING ELEMENT NUMBER\s+(\d+)")


# -- mass ----------------------------------------------------------------------

def _solver_elements(mesh: Any) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Points, corners, area or volume, and the share of each corner in the mass of its element."""
    if is_shell_mesh(mesh):
        points, corners, _, _ = shell_deck_elements(mesh, [])
        xyz = points[corners]
        # A triangle repeats its third node, so its second half has no area.
        size = 0.5 * (np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
                      + np.linalg.norm(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 0]), axis=1))
        triangle = corners[:, 2] == corners[:, 3]
        return points, corners, size, np.where(triangle[:, None], [1 / 3, 1 / 3, 1 / 3, 0.0], 0.25)
    points, corners = mesh_to_tet4(mesh, [])
    xyz = points[corners]
    return points, corners, np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) / 6.0, np.full(corners.shape, 0.25)


def node_masses(mesh: Any, material: dict[str, Any]) -> NDArray[Any]:
    """Mass in tonne that the elements of the solver give to each node."""
    points, corners, size, share = _solver_elements(mesh)
    density, thickness = element_density_thickness(mesh, material, corners[:, 0])
    mass = density * size * (thickness if is_shell_mesh(mesh) else 1.0)
    return np.bincount(corners.reshape(-1), (share * mass[:, None]).reshape(-1), points.shape[0])


def part_added_mass_percent(mesh: Any, node_mass: NDArray[Any], frames: list[Frame]) -> dict[str, float]:
    """Largest mass that mass scaling adds to each part of an assembly, in % of its own mass."""
    parts = getattr(mesh, "crash_parts", None)
    ratios = [frame["added_mass_ratio"] for frame in frames if frame.get("added_mass_ratio") is not None]
    if not parts or not ratios:
        return {}
    owner = crash_part_of_nodes(mesh, np.arange(node_mass.size))
    own = np.bincount(owner, node_mass, len(parts))
    added = np.max([np.bincount(owner, node_mass * ratio, len(parts)) for ratio in ratios], axis=0)
    return {part.name: float(100.0 * more / mass) for part, more, mass in zip(parts, added, own)}


# -- deformation and damage ----------------------------------------------------

def _solver_element_mask(mesh: Any) -> NDArray[np.bool_]:
    """Mark one cell per element of the solver: a quadrilateral shell is drawn as two triangles."""
    mask = np.ones(np.asarray(mesh.t).shape[1], dtype=bool)
    mask[shell_quad_triangles(mesh)[:, 1]] = False
    return mask


def failed_element_count(mesh: Any, failed_cell: Any) -> int:
    """Number of elements that the solver deleted."""
    return int(np.count_nonzero((np.asarray(failed_cell) >= 0.5) & _solver_element_mask(mesh)))


def failure_strain_use(mesh: Any, material: dict[str, Any], frames: list[Frame]) -> list[dict[str, Any]]:
    """Largest plastic strain against the failure strain, for parts that do not delete elements."""
    peak = np.max([frame["eps_p_cell"] for frame in frames], axis=0)
    counted = _solver_element_mask(mesh)
    parts = getattr(mesh, "crash_parts", None)
    owner = crash_part_of_nodes(mesh, np.asarray(mesh.t, dtype=int)[0])
    records = []
    for index, (name, card) in enumerate([(part.name, part.material) for part in parts] if parts else [("Part", material)]):
        limit = float(card.get("failure_strain") or 0.0)
        if limit <= 0.0 or as_bool(card.get("enable_fracture", True)):
            continue
        strain = peak[counted & (owner == index)]
        records.append({"part": name, "failure_strain": limit, "peak_plastic_strain": float(np.max(strain)),
                        "elements_above": int(np.count_nonzero(strain > limit)), "elements": int(strain.size)})
    return records


def _shell_thickness_summary(mesh: Any, frames: list[Frame]) -> dict[str, float]:
    """Smallest thickness and largest thinning of the shells that are not deleted."""
    nominal = nominal_thickness(mesh)
    if nominal is None:
        return {}
    thickness = np.stack([frame["shell_thickness_cell"] for frame in frames])
    thickness = np.where(thickness > 0.0, thickness, np.inf)  # a deleted shell has none
    return {"min_shell_thickness_mm": float(np.min(thickness)),
            "peak_thinning_percent": max(0.0, float(100.0 * (1.0 - np.min(thickness / nominal))))}


def _spring_ruptures(engine_listing: Path) -> dict[int, float]:
    """Spot welds that the solver broke, by element number, with the time of the cycle before."""
    ruptured: dict[int, float] = {}
    time = 0.0
    for line in windows_io_path(engine_listing).read_text(encoding="utf-8", errors="replace").splitlines():
        if cycle := _CYCLE_LINE.match(line):
            time = float(cycle[1])
        elif rupture := _SPRING_RUPTURE.search(line):
            ruptured.setdefault(int(rupture[1]), time)
    return ruptured


def _part_rows(mesh: Any, node_mass: NDArray[Any], last: Frame, history: dict[str, Any]) -> list[dict[str, Any]]:
    """Mass, absorbed energy and damage of each part of an assembly."""
    parts = getattr(mesh, "crash_parts", None) or []
    mass = np.bincount(crash_part_of_nodes(mesh, np.arange(node_mass.size)), node_mass, max(len(parts), 1))
    owner = crash_part_of_nodes(mesh, np.asarray(mesh.t, dtype=int)[0])
    deleted = (np.asarray(last["failed_cell"]) >= 0.5) & _solver_element_mask(mesh)
    # The solver lists the parts in the order of the input file, the spot welds behind them.
    return [{
        "name": part.name,
        "mass_kg": 1000.0 * float(mass[index]),
        "absorbed_energy_kj": float(channels["internal_energy_kj"][-1]),
        "peak_plastic_strain": float(np.max(last["eps_p_cell"][owner == index])),
        "failed_elements": int(np.count_nonzero(deleted & (owner == index))),
    } for index, (part, channels) in enumerate(zip(parts, history["parts"]))]


def _spot_weld_rows(records: list[dict[str, Any]], engine_listing: Path,
                    forces: dict[int, tuple[float, float]]) -> list[dict[str, Any]]:
    """Place, largest forces and state of every spot weld."""
    broken = _spring_ruptures(engine_listing) if records else {}
    return [{
        "parts": list(record["parts"]), "position": [float(value) for value in position], "node": node,
        "normal_force_kn": forces[element][0], "shear_force_kn": forces[element][1],
        "failed": element in broken, "failure_time_ms": broken.get(element),
    } for record in records for element, position, node in zip(record["element_ids"], record["positions"], record["nodes"])]


# -- result ----------------------------------------------------------------------

def build_crash_result(
    *,
    mesh: Any,
    material: dict[str, Any],
    frames: list[Frame],
    solver_history: dict[str, Any],
    measurement: dict[str, Any],
    engine_listing: Path,
    end_time: float,
    acceleration_cfc: int,
    force_cfc: int,
    warnings: list[str],
) -> dict[str, Any]:
    """Return the result of a crash study that has finished."""
    last = frames[-1]
    node_mass = node_masses(mesh, material)
    welds = _spot_weld_rows(measurement.pop("spot_welds", []), engine_listing, solver_history.pop("spring_forces", {}))
    measurement = {
        **measurement,
        "structural_mass_kg": 1000.0 * float(np.sum(node_mass)),
        "part_added_mass_pct": part_added_mass_percent(mesh, node_mass, frames),
        "failure_strain_use": failure_strain_use(mesh, material, frames),
    }
    result: dict[str, Any] = {
        "type": "crash",
        "external_status": "engine_completed",
        "mesh": mesh,
        "frames": frames,
        "displacement": last["displacement"],
        "stress": last["stress_vm"],
        "element_stress": last["stress_vm_cell"],
        "plastic_strain": last["eps_p_cell"],
        "failed_elements": last["failed_cell"],
        "n_failed": failed_element_count(mesh, last["failed_cell"]),
        # Largest values of the whole crash, not of its end
        "peak_displacement": max(
            float(np.max(np.linalg.norm(np.reshape(frame["displacement"], (-1, 3)), axis=1))) for frame in frames),
        "peak_stress": max(float(np.max(frame["stress_vm_cell"])) for frame in frames),
        **_shell_thickness_summary(mesh, frames),
        "end_time": end_time,
        # Stays with the result, so that another filter needs no new run
        "solver_history": solver_history,
        "warnings": warnings,
    }
    if getattr(mesh, "crash_parts", None):
        result["part_results"] = _part_rows(mesh, node_mass, last, solver_history)
    if welds:
        result.update(spot_welds=welds, spot_weld_count=len(welds),
                      failed_spot_welds=sum(weld["failed"] for weld in welds))
    measure_crash_result(result, measurement, acceleration_cfc=acceleration_cfc, force_cfc=force_cfc)
    return result
