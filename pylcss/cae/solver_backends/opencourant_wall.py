# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The rigid wall of a crash study: a plane or a pole, fixed or moving."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.opencourant_cards import card, node_set_cards

_NODE_SET = 9100
_PATH_CURVE = 9101


@dataclass(frozen=True)
class Impact:
    """Motion and shape of a crash. Lengths in mm, speed in mm/ms, mass in kg."""

    velocity: np.ndarray
    scenario: str  # "moving_body_fixed_wall", "fixed_specimen_moving_impactor" or "prescribed_moving_wall"
    mass_kg: float = 0.0  # of the impactor, or added to a moving body
    friction: float = 0.0
    gap: float = 0.0  # between wall and part at the start; 0 sets it from the size of the part
    pole_radius: float = 0.0  # 0 for a flat wall
    pole_axis: np.ndarray | None = None

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def direction(self) -> np.ndarray:
        return self.velocity / self.speed

    @property
    def moving_body(self) -> bool:
        return self.scenario == "moving_body_fixed_wall"

    @property
    def pole(self) -> bool:
        return self.pole_radius > 0.0

    @property
    def keeps_speed(self) -> bool:
        """The wall moves at a constant speed: as set, without a mass, or as a pole, which has none."""
        return not self.moving_body and (
            self.scenario == "prescribed_moving_wall" or self.pole or not self.mass_kg > 0.0)

    @property
    def wall_normal(self) -> np.ndarray:
        """From the wall to the part."""
        return -self.direction if self.moving_body else self.direction


def _first_contact(points: np.ndarray, through: np.ndarray, impact: Impact) -> float:
    """Position along the normal at which the wall, or the axis of a pole, meets the first of *points*.

    A rigid wall acts on nodes. A node beside the axis of a pole at a distance e meets the surface
    sqrt(r² - e²) in front of the axis; nodes farther out than r pass by.
    """
    depth = points @ impact.wall_normal
    if impact.pole:
        across = np.cross(impact.pole_axis, impact.wall_normal)
        aside = (points - through) @ (across / np.linalg.norm(across))
        hit = np.abs(aside) < impact.pole_radius
        depth = depth[hit] - np.sqrt(impact.pole_radius**2 - aside[hit] ** 2)
    return float(np.min(depth, initial=np.inf))


def _pole_cards(center: np.ndarray, impact: Impact) -> list[str]:
    moves = not impact.moving_body
    cards = [
        "*RIGIDWALL_GEOMETRIC_CYLINDER" + ("_MOTION" if moves else ""),
        "$#    nsid    nsidex     boxid     birth     death",
        f"{_NODE_SET}, 0, 0, 0.0, 0.0",
        "$#      xt        yt        zt        xh        yh        zh      fric",
        card(*center, *(center + impact.pole_axis), impact.friction),
        "$#  radcyl    lencyl     nsegs",
        card(impact.pole_radius, 0.0, 0),  # length 0: without end
    ]
    if moves:
        cards = ["*DEFINE_CURVE", f"{_PATH_CURVE}, 0, 1.0, 1.0", f"0.0, {impact.speed:.12g}", f"1.0e6, {impact.speed:.12g}",
                 *cards, "$#    lcid       opt        vx        vy        vz", card(_PATH_CURVE, 0, *impact.direction)]
    return cards


def _plane_cards(point: np.ndarray, impact: Impact) -> list[str]:
    moves = not impact.moving_body
    cards = [
        "*RIGIDWALL_PLANAR" + ("_MOVING" if moves else ""),
        "$#    nsid     nsedx   dsearch",
        f"{_NODE_SET}, 0, 0.0",
        "$#      xt        yt        zt        xh        yh        zh      fric",
        card(*point, *(point + impact.wall_normal), impact.friction),
    ]
    if moves:
        mass = 0.0 if impact.keeps_speed else 1.0e-3 * impact.mass_kg
        cards += ["$#    mass        v0", f"{mass:.12g}, {impact.speed:.12g}"]
    return cards


def wall_cards(points: np.ndarray, impact: Impact, through: np.ndarray,
               held_nodes: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """The wall in front of the part, and how the 3D view draws it.

    A wall has no end, so it touches the foremost node first. *through* is the point that its middle,
    or the axis of a pole, passes. *held_nodes* are the nodes whose
    support acts against the wall: the solver allows only one of the two for a node.
    """
    nodes = np.setdiff1d(np.arange(1, len(points) + 1), held_nodes)
    if not nodes.size:
        raise SolverBackendError("The supports hold every node in the impact direction, so the wall meets nothing. "
                                 "Select a smaller support.")
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
    first = _first_contact(points[nodes - 1], through, impact)
    if not np.isfinite(first):
        raise SolverBackendError("The pole misses the part. Check the pole axis and the impact face.")
    if first > _first_contact(points, through, impact) + 1.0e-3 * diagonal:
        raise SolverBackendError("The wall hits the support first. Reverse the velocity or move the support.")
    gap = impact.gap or max(0.003 * diagonal, 0.05)
    normal = impact.wall_normal
    point = through + normal * (first - gap - float(through @ normal))
    drawing = {
        "type": "stationary" if impact.moving_body else "prescribed" if impact.keeps_speed else "moving",
        "normal": normal.tolist(),
        "half_extent": 0.6 * diagonal,
        "v0_mm_per_ms": 0.0 if impact.moving_body else impact.speed,
        "velocity_dir": [0.0, 0.0, 0.0] if impact.moving_body else impact.direction.tolist(),
    }
    if impact.pole:
        # A pole has no end; for the display it stands in the middle of the part.
        axis, along = impact.pole_axis, points @ impact.pole_axis
        point = point + axis * (0.5 * (along.min() + along.max()) - point @ axis)
        cards = _pole_cards(point, impact)
        drawing |= {"shape": "pole", "radius": impact.pole_radius, "axis": impact.pole_axis.tolist(),
                    "half_length": 0.6 * float(np.ptp(points @ impact.pole_axis)) + impact.pole_radius}
    else:
        cards = _plane_cards(point, impact)
    return [*node_set_cards(_NODE_SET, nodes), *cards], {**drawing, "pt": point.tolist()}


def held_against_wall(held_axes: dict[int, set[int]], impact: Impact) -> np.ndarray:
    """Nodes whose support acts along the normal of the wall.

    A node held only across the impact, as on a symmetry plane, still moves with the wall. The
    normal of a pole turns around its axis, so there only a support along the axis leaves it free.
    """
    normals = [impact.direction] + ([np.cross(impact.pole_axis, impact.direction)] if impact.pole else [])
    axes = set(np.flatnonzero(np.max(np.abs(normals), axis=0) > 1.0e-3).tolist())
    return np.array([node for node, held in held_axes.items() if held & axes], dtype=int)
