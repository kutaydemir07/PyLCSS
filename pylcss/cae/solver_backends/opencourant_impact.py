# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Supports, impact, contact and added mass of a crash study as cards of a keyword file."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import is_shell_mesh
from pylcss.cae.solver_backends.opencourant_cards import node_set_cards, part_set_cards
from pylcss.cae.solver_backends.opencourant_wall import Impact, held_against_wall, wall_cards
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    normalize_geometries,
)
from pylcss.cae.solver_backends.validation import nonnegative_float, positive_float
from pylcss.input_values import as_bool

_FIRST_SUPPORT_SET = 100
_CONTACT_PART_SET = 9003
_POLE_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _scenario(value: Any) -> str:
    """Name of a stored option; older files hold other spellings."""
    text = str(value or "").strip().lower().replace("_", " ")
    if text.startswith("moving body") or text == "moving":
        return "moving_body_fixed_wall"
    return "prescribed_moving_wall" if text.startswith("prescribed") else "fixed_specimen_moving_impactor"


def read_impact(settings: dict[str, Any]) -> Impact:
    """The impact of a study from its settings."""
    velocity = np.asarray(settings["velocity"], dtype=float).reshape(-1)
    if velocity.size != 3 or not np.all(np.isfinite(velocity)) or not np.any(velocity):
        raise SolverBackendError("The impact needs a velocity with three components that are not all zero.")
    radius, axis = 0.0, None
    if str(settings.get("impactor_shape") or "").lower().startswith("rigid pole"):
        radius = 0.5 * positive_float(settings["pole_diameter_mm"], label="Pole diameter")
        axis = np.array(_POLE_AXES[str(settings["pole_axis"]).upper()])
    impact = Impact(
        velocity=velocity,
        scenario=_scenario(settings.get("application_scope")),
        mass_kg=nonnegative_float(settings.get("impactor_mass_kg", 0.0), label="Impactor mass"),
        friction=nonnegative_float(settings.get("wall_friction", 0.0), label="Wall friction"),
        gap=nonnegative_float(settings.get("wall_gap_mm", 0.0), label="Wall gap"),
        pole_radius=radius,
        pole_axis=axis,
    )
    if impact.pole and abs(float(axis @ impact.direction)) > 0.9:
        raise SolverBackendError("The pole axis is nearly parallel to the impact velocity. Choose another pole axis.")
    if impact.pole and impact.scenario == "fixed_specimen_moving_impactor" and impact.mass_kg > 0.0:
        raise SolverBackendError("A pole moves at a constant speed and has no mass. Set the impactor mass to 0, or "
                                 "choose Moving body.")
    return impact


# -- supports --------------------------------------------------------------------

def _held_rotations(support_type: str, fixed: set[int]) -> set[int]:
    """Rotations that a support of shells holds: a clamp all, a pin none, and a symmetry plane those
    about the axes in the plane, because the shell would kink there."""
    if support_type == "Pinned":
        return set()
    if fixed == {0, 1, 2}:
        return fixed
    return {0, 1, 2} - fixed if support_type.startswith("Symmetry") and len(fixed) == 1 else set()


def _support_cards(mesh: Any, supports: list[dict[str, Any]], warnings: list[str]) -> tuple[list[str], dict[int, set[int]]]:
    """The supports, and the axes along which each node is held."""
    lines: list[str] = []
    held: dict[int, set[int]] = {}
    for number, support in enumerate(supports, start=1):
        kind = str(support.get("support_type") or support.get("type") or "")
        if kind.lower() == "displacement" or support.get("displacement") is not None:
            raise SolverBackendError(f"Support {number} prescribes a displacement, which crash studies do not have. "
                                     "Use a fixed support or a wall with a prescribed speed.")
        geometries, condition = dict_geometries(support), str(support.get("condition") or "").strip()
        if geometries:
            nodes = nodes_matching_geometries(mesh, geometries) + 1
        elif condition:
            nodes = nodes_matching_condition(mesh, condition, warnings=warnings, label=f"Support {number}") + 1
        else:
            raise SolverBackendError(f"Support {number} has no selected geometry or condition.")
        if not len(nodes):
            raise SolverBackendError(f"Support {number} did not match any mesh nodes.")
        fixed = {int(axis) for axis in support.get("fixed_dofs", (0, 1, 2))}
        rotations = _held_rotations(kind, fixed) if is_shell_mesh(mesh) else set()
        for node in nodes:
            held.setdefault(int(node), set()).update(fixed)
        set_id = _FIRST_SUPPORT_SET + number - 1
        lines += [
            *node_set_cards(set_id, nodes),
            "*BOUNDARY_SPC_SET",
            "$#     nsid       cid      dofx      dofy      dofz     dofrx     dofry     dofrz",
            ", ".join(map(str, (set_id, 0, *(int(axis in fixed) for axis in range(3)),
                                *(int(axis in rotations) for axis in range(3))))),
        ]
    return lines, held


# -- impact ------------------------------------------------------------------------

def _velocity_cards(node_count: int, impact: Impact) -> list[str]:
    velocity = ", ".join(f"{value:.12g}" for value in impact.velocity)
    return ["*INITIAL_VELOCITY_NODE", "$#     nid        vx        vy        vz       vxr       vyr       vzr",
            *(f"{node}, {velocity}, 0, 0, 0" for node in range(1, node_count + 1))]


def _rear_nodes(points: np.ndarray, impact: Impact) -> np.ndarray:
    """Nodes (from 1) of the rear 5 mm of a moving body, or less for a short part."""
    along = points @ impact.direction
    return np.flatnonzero(along <= along.min() + min(5.0, max(0.05 * float(np.ptp(along)), 1.0e-3))) + 1


def _added_mass_cards(nodes: np.ndarray, node_count: int, mass_kg: float) -> list[str]:
    """The mass behind a moving body, on its rear end, so that it does not reach the impact."""
    first = 10 * node_count + 1_000_000
    share = 1.0e-3 * mass_kg / len(nodes)
    return ["*ELEMENT_MASS", "$    EID      ID            MASS     PID",
            *(f"{first + offset:8d}{node:8d}{share:16.9g}" for offset, node in enumerate(nodes))]


def _self_contact_cards(friction: float, part_count: int) -> list[str]:
    """Contact of the structure with itself. An assembly lists its parts, because the beams of the spot
    welds lie between the sheets and must stay out of the contact."""
    return [
        *(part_set_cards(_CONTACT_PART_SET, range(1, part_count + 1)) if part_count else []),
        "*CONTACT_AUTOMATIC_SINGLE_SURFACE",
        "$#    ssid      msid     sstyp     mstyp    sboxid    mboxid       spr       mpr",
        f"{_CONTACT_PART_SET}, 0, 2" if part_count else "0",
        "$#      fs        fd        dc        vc       vdc    penchk        bt        dt",
        f"{friction:.12g}, {friction:.12g}",
        "$#     sfs       sfm       sst       mst      sfst      sfmt       fsf       vsf",
        "1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0",
    ]


def _setup_warnings(mesh: Any, points: np.ndarray, impact: Impact, held: np.ndarray, end_time: float) -> list[str]:
    warnings = []
    if impact.keeps_speed and held.size:
        along = points @ impact.direction
        room = float(np.min(along[held - 1]) - along.min())
        travel = impact.speed * end_time
        if travel > 0.85 * room > 0.0:
            warnings.append(f"The wall travels {travel:.0f} mm, but the support is {room:.0f} mm away. Reduce the end "
                            "time or the speed.")
    if impact.pole:
        corners = np.asarray(mesh.t, dtype=int)[:3]
        size = float(np.median([np.linalg.norm(points[corners[k]] - points[corners[k - 1]], axis=1) for k in range(3)]))
        if impact.pole_radius < 2.0 * size:
            warnings.append(f"The pole radius of {impact.pole_radius:.3g} mm is less than two elements of {size:.3g} mm, so "
                            "the pole can pass between the nodes. Refine the mesh.")
    return warnings


def event_cards(mesh: Any, points: np.ndarray, node_count: int, supports: list[dict[str, Any]],
                settings: dict[str, Any], end_time: float, warnings: list[str]) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """Cards of the crash event, the wall for the 3D view, and what the crash measures need.

    *points* are the nodes of the parts. *node_count* includes the ends of the spot welds behind them,
    which move with the parts but do not touch the wall.
    """
    impact = read_impact(settings)
    if impact.moving_body and supports:
        raise SolverBackendError("A moving body must be free. Remove the supports or choose Moving impactor.")
    lines, held_axes = _support_cards(mesh, supports, warnings)
    held = held_against_wall(held_axes, impact)
    face = np.arange(len(points))
    if faces := normalize_geometries(settings.get("face_list") or []):
        face = nodes_matching_geometries(mesh, faces)
    elif impact.pole and (condition := str(settings.get("condition") or "").strip()):
        face = nodes_matching_condition(mesh, condition, warnings=warnings, label="Impact")
    if not len(face):
        raise SolverBackendError("Impact: the selection did not match any mesh nodes.")
    through = np.mean(points[face], axis=0)
    if impact.moving_body:
        lines += _velocity_cards(node_count, impact)
    if as_bool(settings.get("self_contact_enabled")):
        friction = nonnegative_float(settings.get("self_contact_friction", 0.0), label="Self-contact friction")
        lines += _self_contact_cards(friction, len(getattr(mesh, "crash_parts", None) or ()))
    cards, wall = wall_cards(points, impact, through, held)
    lines += cards
    rear = _rear_nodes(points, impact) if impact.moving_body else np.empty(0, dtype=int)
    if impact.moving_body and impact.mass_kg > 0.0:
        lines += _added_mass_cards(rear, node_count, impact.mass_kg)
    warnings += _setup_warnings(mesh, points, impact, held, end_time)
    return lines, wall, {
        "scenario": impact.scenario,
        "effective_prescribed_wall": impact.keeps_speed,
        "impact_axis": impact.direction.tolist(),
        "initial_speed_m_s": impact.speed,
        "impactor_mass_kg": impact.mass_kg,
        "rear_node_ids": rear.tolist(),
    }
