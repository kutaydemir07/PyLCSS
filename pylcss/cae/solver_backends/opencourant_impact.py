# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Crash-event cards for PyLCSS-generated OpenCourant keyword decks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import id_lines, is_shell_mesh
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    normalize_geometries,
)
from pylcss.cae.solver_backends.validation import (
    integer,
    nonnegative_float,
    positive_float,
)


logger = logging.getLogger(__name__)


def _keyword_field(value: object) -> str:
    """Format one keyword field without exceeding 10 columns."""

    if value is None:
        return " " * 10
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
    else:
        number = float(value)
        text = f"{number:.6g}"
        if len(text) > 10:
            text = f"{number:.3e}"
    if len(text) > 10:
        raise ValueError(
            f"Keyword value does not fit a 10-column field: {value!r}"
        )
    return text.rjust(10)


def _keyword_card(*values: object) -> str:
    """Build one conventional 8-by-10-column keyword card."""

    if len(values) > 8:
        raise ValueError("A keyword card can contain at most 8 fields.")
    return "".join(_keyword_field(value) for value in values)


@dataclass(frozen=True, slots=True)
class _ImpactState:
    velocity: np.ndarray
    speed: float
    direction: np.ndarray
    scenario: str
    scenario_label: str
    moving_body: bool
    prescribed_wall: bool
    wall_friction: float
    wall_gap: float
    # A rigid pole (geometric cylinder wall); radius 0 means a flat wall.
    pole_radius: float = 0.0
    pole_axis: np.ndarray | None = None

    @property
    def pole(self) -> bool:
        return self.pole_radius > 0.0


def _node_set(lines: list[str], set_id: int, nodes_1based: np.ndarray) -> None:
    lines.extend(["*SET_NODE_LIST", "$#     sid"])
    lines.append(f"{set_id}")
    lines.extend(id_lines(nodes_1based, per_line=8))


def _normalise_crash_scenario(value: Any) -> str:
    """Map current GUI labels and legacy saved values to backend scenario IDs."""
    text = str(value or "").strip().lower().replace("_", " ")
    if text.startswith("moving body") or text == "moving":
        return "moving_body_fixed_wall"
    if text.startswith("prescribed"):
        return "prescribed_moving_wall"
    return "fixed_specimen_moving_impactor"


def _scenario_label(scenario: str) -> str:
    if scenario == "moving_body_fixed_wall":
        return "Moving body"
    if scenario == "prescribed_moving_wall":
        return "Prescribed wall motion"
    return "Moving impactor"


_POLE_AXES = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


def _pole_settings(impact: dict[str, Any], direction: np.ndarray, speed: float) -> tuple[float, np.ndarray | None]:
    shape = str(impact.get("impactor_shape") or "").strip().lower()
    if not shape.startswith(("rigid pole", "pole", "cylinder")):
        return 0.0, None
    diameter = positive_float(impact.get("pole_diameter_mm", 254.0), label="Pole diameter")
    axis = _POLE_AXES.get(str(impact.get("pole_axis") or "Z").strip().upper())
    if axis is None:
        raise SolverBackendError("Pole axis must be X, Y or Z.")
    if speed > 0.0 and abs(float(axis @ direction)) > 0.9:
        raise SolverBackendError(
            "The pole axis is nearly parallel to the impact velocity. "
            "Choose a pole axis across the direction of travel."
        )
    return 0.5 * diameter, axis


def _impact_state(impact: dict[str, Any]) -> _ImpactState:
    try:
        velocity = np.asarray(
            impact.get("velocity", [0.0, 0.0, 0.0]),
            dtype=float,
        ).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(
            "Impact velocity must contain three finite numbers."
        ) from exc
    if velocity.size != 3 or not np.all(np.isfinite(velocity)):
        raise SolverBackendError("Impact velocity must contain three finite numbers.")

    speed = float(np.linalg.norm(velocity))
    direction = velocity / speed if speed > 0.0 else np.array([1.0, 0.0, 0.0])
    scenario = _normalise_crash_scenario(impact.get("application_scope"))
    moving_body = scenario == "moving_body_fixed_wall"
    wall_gap = nonnegative_float(
        impact.get("wall_gap_mm", 0.0) or 0.0,
        label="Wall gap",
    )
    pole_radius, pole_axis = _pole_settings(impact, direction, speed)

    return _ImpactState(
        velocity=velocity,
        speed=speed,
        direction=direction,
        scenario=scenario,
        scenario_label=_scenario_label(scenario),
        moving_body=moving_body,
        prescribed_wall=scenario == "prescribed_moving_wall",
        wall_friction=nonnegative_float(impact.get("wall_friction", 0.0), label="Wall friction"),
        wall_gap=wall_gap,
        pole_radius=pole_radius,
        pole_axis=pole_axis,
    )


def _append_constraints(
    lines: list[str],
    *,
    mesh: Any,
    constraints: list[dict[str, Any]],
    moving_body: bool,
    next_set_id: int,
    warnings: list[str],
) -> tuple[int, list[int]]:
    constrained_node_ids: list[int] = []
    if moving_body:
        if constraints:
            raise SolverBackendError(
                "Moving body requires a free body. Remove the "
                "support constraints or choose Moving impactor."
            )
        return next_set_id, constrained_node_ids

    shell_mesh = is_shell_mesh(mesh)
    for idx, constraint in enumerate(constraints, start=1):
        support_kind = str(
            constraint.get("support_type") or constraint.get("type") or ""
        ).strip().lower()
        disp_spec = constraint.get("displacement")
        if support_kind == "displacement" or disp_spec is not None:
            raise SolverBackendError(
                f"Crash constraint {idx} uses a prescribed Displacement support, "
                "which is not supported in OpenCourant crash studies. Use a "
                "Fixed/axis-blocking support or a moving rigid wall instead."
            )
        geometries = dict_geometries(constraint)
        condition = str(constraint.get("condition") or "").strip()
        if geometries:
            node_ids = nodes_matching_geometries(mesh, geometries) + 1
        elif condition:
            node_ids = (
                nodes_matching_condition(
                    mesh,
                    condition,
                    warnings=warnings,
                    label=f"Crash constraint {idx}",
                )
                + 1
            )
        else:
            raise SolverBackendError(f"Crash constraint {idx} has no selected geometry or condition.")
        if len(node_ids) == 0:
            raise SolverBackendError(f"Crash constraint {idx} did not match any mesh nodes.")

        constrained_node_ids.extend(int(value) for value in node_ids)
        set_id = next_set_id
        next_set_id += 1
        _node_set(lines, set_id, node_ids)
        try:
            fixed_dofs = {
                integer(value, label=f"Crash constraint {idx} DOF")
                for value in constraint.get("fixed_dofs", [0, 1, 2])
            }
        except TypeError as exc:
            raise SolverBackendError(
                f"Crash constraint {idx} fixed_dofs must be a sequence."
            ) from exc
        if not fixed_dofs.issubset({0, 1, 2}):
            raise SolverBackendError(
                f"Crash constraint {idx} fixed_dofs may only contain 0, 1, or 2."
            )
        fixed_rotations = _shell_rotations(
            str(constraint.get("support_type") or ""), fixed_dofs
        ) if shell_mesh else set()
        lines.extend(
            [
                "*BOUNDARY_SPC_SET",
                "$#     nsid       cid      dofx      dofy      dofz     dofrx     dofry     dofrz",
                (
                    f"{set_id}, 0, {int(0 in fixed_dofs)}, "
                    f"{int(1 in fixed_dofs)}, {int(2 in fixed_dofs)}, "
                    f"{int(0 in fixed_rotations)}, {int(1 in fixed_rotations)}, "
                    f"{int(2 in fixed_rotations)}"
                ),
            ]
        )

    return next_set_id, constrained_node_ids


def _shell_rotations(support_type: str, fixed_dofs: set[int]) -> set[int]:
    """Rotational shell DOFs a support holds, by the usual SPC conventions.

    A clamp holds all three rotations and a pin none.  A symmetry plane with
    normal i holds the translation along i and the rotations about the two
    in-plane axes; leaving those free would let the shell kink at the plane.
    """
    if support_type == "Pinned":
        return set()
    if fixed_dofs == {0, 1, 2}:
        return {0, 1, 2}
    if support_type.startswith("Symmetry") and len(fixed_dofs) == 1:
        return {0, 1, 2} - fixed_dofs
    return set()


def _impact_nodes(
    mesh: Any,
    points: np.ndarray,
    impact: dict[str, Any],
    state: _ImpactState,
) -> tuple[list[Any], np.ndarray]:
    impact_faces = normalize_geometries(impact.get("face_list", []))
    node_ids: np.ndarray
    if state.moving_body:
        node_ids = np.arange(1, points.shape[0] + 1, dtype=int)
    elif impact_faces:
        node_ids = (
            nodes_matching_geometries(
                mesh,
                impact_faces,
                tolerance=nonnegative_float(
                    impact.get("node_tolerance", 2.0),
                    label="Impact surface search tolerance",
                ),
                cap_to_mesh_tolerance=False,
            )
            + 1
        )
    else:
        raise SolverBackendError("Select an impact face for fixed-specimen or prescribed-wall crash.")
    if not state.moving_body and len(node_ids) == 0:
        raise SolverBackendError("The selected impact face did not match any mesh nodes.")
    return impact_faces, node_ids


def _validate_wall_approach(body_projection: np.ndarray, face_projection: np.ndarray) -> None:
    span = float(np.ptp(body_projection))
    if span <= 1.0e-6 or face_projection.size >= body_projection.size:
        return
    tolerance = max(1.0e-4 * span, 1.0e-6)
    fraction_behind = float(np.mean(body_projection < float(np.min(face_projection)) - tolerance))
    if float(np.mean(body_projection) - np.mean(face_projection)) < -tolerance and fraction_behind > 0.5:
        raise SolverBackendError(
            "Impact velocity points away from the specimen for the selected impact face. "
            "Reverse the velocity or select the opposite face."
        )


def validate_crash_impact(mesh: Any, impact: dict[str, Any]) -> None:
    """Check whether a scoped moving wall starts on the approach side of the mesh."""
    state = _impact_state(impact)
    if state.moving_body or state.speed <= 0.0:
        return
    points = np.asarray(mesh.p, dtype=float).T
    _faces, nodes = _impact_nodes(mesh, points, impact, state)
    projections = points @ state.direction
    _validate_wall_approach(projections, projections[nodes - 1])


def _warn_about_requested_travel(
    points: np.ndarray,
    impact_nodes: np.ndarray,
    constrained_node_ids: list[int],
    *,
    direction: np.ndarray,
    travel: float,
    warnings: list[str],
) -> None:
    if constrained_node_ids:
        impact_projection = points[np.asarray(impact_nodes, dtype=int) - 1] @ direction
        constrained_idx = np.asarray(constrained_node_ids, dtype=int) - 1
        constrained_idx = constrained_idx[
            (constrained_idx >= 0) & (constrained_idx < points.shape[0])
        ]
        if constrained_idx.size:
            support_projection = points[constrained_idx] @ direction
            downstream = (
                support_projection[:, None] - impact_projection[None, :]
            ).reshape(-1)
            downstream = downstream[downstream > 0.0]
            if downstream.size:
                available = float(np.min(downstream))
                if travel > 0.85 * available:
                    warnings.append(
                        "Moving impactor: |velocity| * end_time is "
                        f"{travel:.1f} mm, but the nearest constrained "
                        f"support is only {available:.1f} mm along the "
                        "impact direction.  The moving wall can overrun "
                        "the supported end in the animation.  "
                        "Reduce end_time, velocity, or sled mass, or use "
                        "Moving body for a free-body barrier impact."
                    )
        return

    bbox_span = float(np.ptp(points @ direction))
    if bbox_span > 0.0 and travel > 0.85 * bbox_span:
        warnings.append(
            "Moving impactor has no active constraints and the "
            f"requested stroke ({travel:.1f} mm) is close to or "
            "larger than the part length in the impact direction.  "
            "For a wall/barrier event, use Moving body."
        )


def _append_velocity(
    lines: list[str],
    *,
    points: np.ndarray,
    impact_nodes: np.ndarray,
    constrained_node_ids: list[int],
    state: _ImpactState,
    end_time: float,
    moving_rigid_wall: bool,
    impactor_mass: float,
    warnings: list[str],
) -> None:
    if len(impact_nodes) == 0:
        warnings.append(
            "Impact condition did not match any nodes; no initial velocity exported."
        )
        return
    if state.speed <= 0.0:
        return

    # ``speed * end_time`` is the prescribed travel only for a massless wall.
    # A finite-mass wall decelerates from contact force and can legitimately
    # use a long post-impact window to measure unloading and permanent set.
    # Treating its free-flight distance as commanded travel produced a false
    # overrun warning for exactly the long-duration crush studies that need
    # the extra output time.
    finite_mass_wall = bool(
        moving_rigid_wall
        and not state.prescribed_wall
        and float(impactor_mass) > 0.0
    )
    if not state.moving_body and not finite_mass_wall:
        travel = state.speed * end_time
        if travel > 0.0:
            _warn_about_requested_travel(
                points,
                impact_nodes,
                constrained_node_ids,
                direction=state.direction,
                travel=travel,
                warnings=warnings,
            )
    if moving_rigid_wall:
        logger.info(
            "OpenCourant deck: %s uses a moving rigid wall; mesh starts at rest",
            state.scenario_label,
        )
        return

    logger.info(
        "OpenCourant deck: applying initial velocity to %d node(s), scenario=%s",
        len(impact_nodes),
        state.scenario_label,
    )
    lines.extend(
        [
            "*INITIAL_VELOCITY_NODE",
            "$#     nid        vx        vy        vz       vxr       vyr       vzr",
        ]
    )
    for node_id in impact_nodes:
        lines.append(
            f"{int(node_id)}, "
            f"{state.velocity[0]:.12g}, {state.velocity[1]:.12g}, "
            f"{state.velocity[2]:.12g}, 0, 0, 0"
        )


def _append_self_contact(lines: list[str], friction: float, part_count: int = 0) -> None:
    """Single-surface contact of the structure.

    An assembly lists its parts, so that spot-weld beams, which sit between
    the sheets, stay out of the contact.
    """
    surface = "0"
    if part_count > 1:
        lines.extend(["*SET_PART_LIST", "9003",
                      ", ".join(str(pid) for pid in range(1, part_count + 1))])
        surface = "9003, 0, 2"
    lines.extend(
        [
            "*CONTACT_AUTOMATIC_SINGLE_SURFACE",
            "$#    ssid      msid     sstyp     mstyp    sboxid    mboxid       spr       mpr",
            surface,
            "$#      fs        fd        dc        vc       vdc    penchk        bt        dt",
            f"{friction:.12g}, {friction:.12g}",
            "$#     sfs       sfm       sst       mst      sfst      sfmt       fsf       vsf",
            "1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0",
        ]
    )


def _pole_center(
    nodes_xyz: np.ndarray,
    through: np.ndarray,
    state: _ImpactState,
    gap: float,
    *,
    ahead: bool,
) -> np.ndarray:
    """Axis point of a pole that first touches a node after exactly ``gap`` of travel.

    Rigid walls act on nodes, so the first contact is found from the nodes:
    a node at lateral offset e from the axis plane meets the pole surface
    sqrt(r^2 - e^2) ahead of the axis; nodes farther out than r pass by.
    """
    direction = state.direction
    across = np.cross(state.pole_axis, direction)
    across /= float(np.linalg.norm(across))
    lateral = (nodes_xyz - through) @ across
    inside = np.abs(lateral) < state.pole_radius
    if not np.any(inside):
        raise SolverBackendError(
            "The pole misses the part: no node lies within the pole radius of its axis. "
            "Select an impact face in line with the pole, or check the pole axis."
        )
    reach = np.sqrt(state.pole_radius**2 - lateral[inside] ** 2)
    along = nodes_xyz[inside] @ direction
    if ahead:
        target = float(np.max(along + reach)) + gap
    else:
        target = float(np.min(along - reach)) - gap
    center = through + direction * (target - float(through @ direction))
    # Centre the (infinite) pole on the part along its axis for display.
    body_mid = 0.5 * (np.min(nodes_xyz @ state.pole_axis) + np.max(nodes_xyz @ state.pole_axis))
    return center + state.pole_axis * (body_mid - float(center @ state.pole_axis))


def _warn_coarse_pole_mesh(mesh: Any, points: np.ndarray, state: _ImpactState, warnings: list[str]) -> None:
    elements = np.asarray(getattr(mesh, "t", np.empty((0, 0))), dtype=int)
    if elements.ndim != 2 or elements.shape[1] == 0:
        return
    corners = elements[:3]
    edges = np.concatenate([
        np.linalg.norm(points[corners[i]] - points[corners[(i + 1) % 3]], axis=1) for i in range(3)
    ])
    size = float(np.median(edges)) if edges.size else 0.0
    if size > 0.0 and state.pole_radius < 2.0 * size:
        warnings.append(
            f"The pole radius ({state.pole_radius:.3g} mm) is under twice the typical element size "
            f"({size:.3g} mm). A rigid wall acts on nodes, so a thin pole can pass between them; "
            "refine the mesh where the pole strikes."
        )


def _append_pole_wall(
    lines: list[str],
    *,
    node_set_id: int,
    center: np.ndarray,
    state: _ImpactState,
    curve_id: int | None,
) -> None:
    """A rigid pole: an infinite cylinder wall, fixed or on a constant-velocity path."""
    head = center + state.pole_axis
    keyword = "*RIGIDWALL_GEOMETRIC_CYLINDER" + ("_MOTION" if curve_id is not None else "")
    lines.extend(
        [
            keyword,
            "$#    nsid    nsidex     boxid     birth     death",
            f"{node_set_id}, 0, 0, 0.0, 0.0",
            "$#      xt        yt        zt        xh        yh        zh      fric",
            _keyword_card(
                center[0], center[1], center[2],
                head[0], head[1], head[2],
                state.wall_friction,
            ),
            "$#  radcyl    lencyl     nsegs",
            # LENCYL = 0: a pole of unlimited length.
            _keyword_card(state.pole_radius, 0.0, 0),
        ]
    )
    if curve_id is not None:
        lines.extend(
            [
                "$#    lcid       opt        vx        vy        vz",
                _keyword_card(curve_id, 0, *state.direction),
            ]
        )


def _pole_meta(center: np.ndarray, points: np.ndarray, state: _ImpactState) -> dict[str, Any]:
    return {
        "shape": "pole",
        "radius": float(state.pole_radius),
        "axis": [float(value) for value in state.pole_axis],
        "half_length": float(0.6 * np.ptp(points @ state.pole_axis)) + float(state.pole_radius),
    }


def _append_stationary_wall(
    lines: list[str],
    *,
    mesh: Any,
    points: np.ndarray,
    impact_faces: list[Any],
    impact_nodes: np.ndarray,
    state: _ImpactState,
    next_set_id: int,
    out_meta: dict[str, Any] | None,
    warnings: list[str],
) -> int:
    if not state.moving_body or len(impact_nodes) == 0 or state.speed <= 0.0:
        return next_set_id

    projections = points @ state.direction
    leading_projection = float(np.max(projections))
    bbox_diagonal = float(
        np.linalg.norm(np.max(points, axis=0) - np.min(points, axis=0))
    )
    automatic_gap = max(bbox_diagonal * 0.005, 0.1)
    gap = state.wall_gap if state.wall_gap > 0.0 else automatic_gap
    centroid = np.mean(points, axis=0)
    wall_point = centroid + state.direction * (
        leading_projection + gap - float(centroid @ state.direction)
    )
    wall_normal = -state.direction
    wall_head = wall_point + wall_normal
    wall_slave_set_id = next_set_id
    next_set_id += 1
    _node_set(
        lines,
        wall_slave_set_id,
        np.arange(1, points.shape[0] + 1, dtype=int),
    )
    if state.pole:
        face_nodes = nodes_matching_geometries(mesh, impact_faces) if impact_faces else []
        through = np.mean(points[face_nodes], axis=0) if len(face_nodes) else centroid
        pole_center = _pole_center(points, through, state, gap, ahead=True)
        _append_pole_wall(lines, node_set_id=wall_slave_set_id, center=pole_center, state=state, curve_id=None)
        if out_meta is not None:
            out_meta["wall"] = {
                "type": "stationary",
                "pt": [float(value) for value in pole_center],
                "normal": [float(value) for value in wall_normal],
                "half_extent": float(0.6 * bbox_diagonal),
                "v0_mm_per_ms": 0.0,
                "velocity_dir": [0.0, 0.0, 0.0],
                **_pole_meta(pole_center, points, state),
            }
        return next_set_id
    lines.extend(
        [
            "*RIGIDWALL_PLANAR",
            "$#    nsid     nsedx   dsearch",
            f"{wall_slave_set_id}, 0, 0.0",
            "$#      xt        yt        zt        xh        yh        zh      fric",
            _keyword_card(
                wall_point[0], wall_point[1], wall_point[2],
                wall_head[0], wall_head[1], wall_head[2],
                state.wall_friction,
            ),
        ]
    )
    logger.info(
        "OpenCourant deck: fixed planar wall point=%s normal=%s "
        "gap=%.3f mm friction=%.3g",
        wall_point.tolist(),
        wall_normal.tolist(),
        gap,
        state.wall_friction,
    )
    if out_meta is not None:
        out_meta["wall"] = {
            "type": "stationary",
            "pt": [float(value) for value in wall_point],
            "normal": [float(value) for value in wall_normal],
            "half_extent": float(0.6 * bbox_diagonal),
            "v0_mm_per_ms": 0.0,
            "velocity_dir": [0.0, 0.0, 0.0],
        }

    if impact_faces:
        face_node_indices = nodes_matching_geometries(mesh, impact_faces)
        if len(face_node_indices) > 0:
            face_projection = float(np.max(points[face_node_indices] @ state.direction))
            if leading_projection - face_projection > bbox_diagonal * 0.2:
                warnings.append(
                    "Moving body: the named impact face is at the TRAILING "
                    "edge in the velocity direction - the rear of the body will hit "
                    "the wall first, not the intended impact face.  For a frontal "
                    "crash where the +X face hits the barrier first, set "
                    "velocity_x to a POSITIVE value (e.g. +20 mm/ms)."
                )
    return next_set_id


def _append_moving_wall(
    lines: list[str],
    *,
    points: np.ndarray,
    impact_nodes: np.ndarray,
    state: _ImpactState,
    moving_rigid_wall: bool,
    constrained_node_ids: list[int],
    impactor_mass: float,
    next_set_id: int,
    out_meta: dict[str, Any] | None,
    warnings: list[str],
) -> int:
    if not moving_rigid_wall:
        return next_set_id

    face_node_indices = np.asarray(impact_nodes, dtype=int) - 1
    face_node_indices = face_node_indices[
        (face_node_indices >= 0) & (face_node_indices < points.shape[0])
    ]
    face_positions = points[face_node_indices] if face_node_indices.size else points
    bbox_diagonal = float(
        np.linalg.norm(np.max(points, axis=0) - np.min(points, axis=0))
    )
    automatic_gap = max(bbox_diagonal * 0.003, 0.05)
    gap = state.wall_gap if state.wall_gap > 0.0 else automatic_gap
    face_centroid = np.mean(face_positions, axis=0)
    body_projections = points @ state.direction
    face_projections = face_positions @ state.direction
    _validate_wall_approach(body_projections, face_projections)
    face_min = float(np.min(face_projections))
    face_centroid_proj = float(face_centroid @ state.direction)
    wall_projection = face_min - gap
    wall_point = face_centroid + state.direction * (
        wall_projection - float(face_centroid @ state.direction)
    )
    wall_normal = state.direction
    wall_head = wall_point + wall_normal
    wall_mass = 0.0 if state.prescribed_wall else max(float(impactor_mass), 0.0) * 1e-3
    wall_slave_set_id = next_set_id
    next_set_id += 1
    wall_candidate_ids = np.arange(1, points.shape[0] + 1, dtype=int)
    if constrained_node_ids:
        # A node must not be both a fixed boundary-condition node and a rigid
        # wall secondary node. OpenCourant flags that overlap as incompatible
        # kinematics even when the support is geometrically far from the wall.
        # The impact face remains eligible while the fixed fixture is excluded.
        wall_candidate_ids = np.setdiff1d(
            wall_candidate_ids,
            np.asarray(constrained_node_ids, dtype=int),
            assume_unique=False,
        )
    if wall_candidate_ids.size == 0:
        raise SolverBackendError(
            "Every mesh node is constrained, so no nodes remain eligible for "
            "the moving rigid wall. Restrict the support to the fixture region."
        )
    _node_set(
        lines,
        wall_slave_set_id,
        wall_candidate_ids,
    )
    if state.pole:
        # A geometric wall has no mass in keyword input: the pole always moves
        # on a prescribed path (append_crash_event_cards refuses a mass).
        curve_id = next_set_id
        next_set_id += 1
        lines.extend(
            [
                "*DEFINE_CURVE",
                f"{curve_id}, 0, 1.0, 1.0",
                f"0.0, {state.speed:.12g}",
                # Constant velocity well past the end of the run.
                f"{1.0e6:.6g}, {state.speed:.12g}",
            ]
        )
        pole_center = _pole_center(
            points[wall_candidate_ids - 1], face_centroid, state, gap, ahead=False
        )
        _append_pole_wall(
            lines, node_set_id=wall_slave_set_id, center=pole_center, state=state, curve_id=curve_id
        )
        if out_meta is not None:
            out_meta["wall"] = {
                "type": "prescribed",
                "pt": [float(value) for value in pole_center],
                "normal": [float(value) for value in wall_normal],
                "half_extent": float(0.6 * bbox_diagonal),
                "v0_mm_per_ms": state.speed,
                "velocity_dir": [float(value) for value in state.direction],
                **_pole_meta(pole_center, points, state),
            }
        return next_set_id
    lines.extend(
        [
            "*RIGIDWALL_PLANAR_MOVING",
            "$#    nsid     nsedx   dsearch",
            f"{wall_slave_set_id}, 0, 0.0",
            "$#      xt        yt        zt        xh        yh        zh      fric",
            _keyword_card(
                wall_point[0], wall_point[1], wall_point[2],
                wall_head[0], wall_head[1], wall_head[2],
                state.wall_friction,
            ),
            "$#    mass        v0",
            f"{wall_mass:.12g}, {state.speed:.12g}",
        ]
    )
    if state.prescribed_wall and float(impactor_mass) > 0.0:
        warnings.append(
            "Prescribed wall motion scenario ignores impactor_mass_kg. "
            "OpenCourant uses Mass=0 so V0 is an imposed velocity."
        )
    if not constrained_node_ids and not state.prescribed_wall:
        warnings.append(
            "Moving impactor has no active supports. "
            "The specimen can translate after contact; add a Support "
            "for a fixed-rear crush test or use Moving body."
        )
    effective_prescribed = state.prescribed_wall or wall_mass <= 0.0
    if wall_mass <= 0.0 and not state.prescribed_wall:
        warnings.append(
            "Moving impactor has Impactor mass = 0 kg. "
            "OpenCourant treats V0 as an imposed constant velocity (prescribed wall), "
            "not a decelerating finite-mass impactor. Set Impactor mass > 0 kg "
            "in Impact for an inertial sled impact."
        )
    logger.info(
        "OpenCourant deck: moving planar wall point=%s normal=%s "
        "velocity=%.3g mm/ms mass=%.3g tonne gap=%.3f mm friction=%.3g scenario=%s",
        wall_point.tolist(),
        wall_normal.tolist(),
        state.speed,
        wall_mass,
        gap,
        state.wall_friction,
        state.scenario_label,
    )
    if out_meta is not None:
        out_meta["wall"] = {
            "type": "prescribed" if effective_prescribed else "moving",
            "pt": [float(value) for value in wall_point],
            "normal": [float(value) for value in wall_normal],
            "half_extent": float(0.6 * bbox_diagonal),
            "v0_mm_per_ms": state.speed,
            "velocity_dir": [float(value) for value in state.direction],
        }
    return next_set_id


def _append_gravity(
    lines: list[str],
    *,
    gravity: dict[str, Any] | None,
    end_time: float,
    next_set_id: int,
) -> int:
    acceleration = (
        nonnegative_float(
            gravity.get("accel", 0.0),
            label="Gravity acceleration",
        )
        if gravity
        else 0.0
    )
    if not gravity or acceleration == 0.0:
        return next_set_id

    # Convert gravity acceleration from mm/s^2 (study convention: 9810) to
    # deck units mm/ms^2 (1 s^2 = 1e6 ms^2).
    acceleration_mm_ms2 = acceleration * 1.0e-6
    direction = str(gravity.get("direction", "-Y") or "-Y").strip().upper()
    direction_map = {
        "-X": ("X", +acceleration_mm_ms2),
        "+X": ("X", -acceleration_mm_ms2),
        "-Y": ("Y", +acceleration_mm_ms2),
        "+Y": ("Y", -acceleration_mm_ms2),
        "-Z": ("Z", +acceleration_mm_ms2),
        "+Z": ("Z", -acceleration_mm_ms2),
    }
    if direction not in direction_map:
        raise SolverBackendError(f"Unsupported gravity direction: {direction!r}.")
    axis, signed_acceleration = direction_map[direction]
    curve_id = next_set_id
    lines.extend(
        [
            "*DEFINE_CURVE",
            f"{curve_id}, 0, 1.0, 1.0",
            "0.0, 1.0",
            f"{end_time * 10.0:.6g}, 1.0",
            f"*LOAD_BODY_{axis}",
            f"{curve_id}, {signed_acceleration:.12g}",
        ]
    )
    return next_set_id + 1


def _append_impactor_mass(
    lines: list[str],
    *,
    points: np.ndarray,
    state: _ImpactState,
    impactor_mass: float,
) -> None:
    if not state.moving_body or float(impactor_mass) <= 0.0:
        return

    added_mass_tonnes = float(impactor_mass) * 1e-3
    if state.speed > 0.0:
        projections = points @ state.direction
        minimum_projection = float(np.min(projections))
        span = float(np.max(projections) - minimum_projection)
        # Scale rear sled-mass band with part length (capped at 5 mm) so small
        # parts do not receive ballast across their entire length / impact face.
        band = min(5.0, max(0.05 * span, 1.0e-3)) if span > 0.0 else 1.0e-3
        mass_nodes = np.where(projections <= minimum_projection + band)[0] + 1
        mass_label = "trailing node(s)"
    else:
        mass_nodes = np.arange(1, points.shape[0] + 1, dtype=int)
        mass_label = "node(s)"
    if len(mass_nodes) == 0:
        return

    mass_per_node = added_mass_tonnes / len(mass_nodes)
    # Match the Starter's Keyword971 card widths for this keyword.
    lines.extend(["*ELEMENT_MASS", "$    EID      ID            MASS     PID"])
    start_element_id = points.shape[0] * 10 + 1000000
    for offset, node_id in enumerate(mass_nodes):
        lines.append(f"{start_element_id + offset:8d}{node_id:8d}{mass_per_node:16.9g}")
    logger.info(
        "OpenCourant deck: distributed %.1f kg sled mass over %d %s",
        float(impactor_mass),
        len(mass_nodes),
        mass_label,
    )


def append_crash_event_cards(
    lines: list[str],
    *,
    mesh: Any,
    points: np.ndarray,
    constraints: list[dict[str, Any]],
    impact: dict[str, Any],
    end_time: float,
    gravity: dict[str, Any] | None,
    warnings: list[str],
    impactor_mass: float,
    out_meta: dict[str, Any] | None,
) -> None:
    """Append boundary, contact, wall, gravity, and sled-mass cards."""
    state = _impact_state(impact)
    if state.pole and not state.moving_body and not state.prescribed_wall and float(impactor_mass) > 0.0:
        raise SolverBackendError(
            "A rigid pole moves on a prescribed path and cannot carry impactor mass. "
            "Set Impactor mass to 0 to press the pole at constant speed, or choose "
            "Moving body to drive the part into a fixed pole."
        )
    if state.pole:
        _warn_coarse_pole_mesh(mesh, points, state, warnings)
    logger.info(
        "OpenCourant deck: velocity=%r mm/ms, magnitude=%.3f m/s, scenario=%s",
        state.velocity.tolist(),
        state.speed,
        state.scenario_label,
    )
    next_set_id, constrained_node_ids = _append_constraints(
        lines,
        mesh=mesh,
        constraints=constraints,
        moving_body=state.moving_body,
        next_set_id=100,
        warnings=warnings,
    )
    impact_faces, impact_nodes = _impact_nodes(mesh, points, impact, state)
    moving_rigid_wall = (
        not state.moving_body
        and bool(impact_faces)
        and len(impact_nodes) > 0
        and state.speed > 0.0
    )
    _append_velocity(
        lines,
        points=points,
        impact_nodes=impact_nodes,
        constrained_node_ids=constrained_node_ids,
        state=state,
        end_time=end_time,
        moving_rigid_wall=moving_rigid_wall,
        impactor_mass=impactor_mass,
        warnings=warnings,
    )
    from pylcss.input_values import as_bool
    if as_bool(impact.get("self_contact_enabled")):
        friction = nonnegative_float(
            impact.get("self_contact_friction", 0.0), label="Self-contact friction",
        )
        _append_self_contact(lines, friction, len(getattr(mesh, "crash_parts", None) or ()))
    # Walls and ballast act on structure nodes, never on spot-weld beam ends.
    structure_nodes = int(np.asarray(mesh.p).shape[1]) if hasattr(mesh, "p") else points.shape[0]
    next_set_id = _append_stationary_wall(
        lines,
        mesh=mesh,
        points=points[:structure_nodes],
        impact_faces=impact_faces,
        impact_nodes=impact_nodes,
        state=state,
        next_set_id=next_set_id,
        out_meta=out_meta,
        warnings=warnings,
    )
    next_set_id = _append_moving_wall(
        lines,
        points=points[:structure_nodes],
        impact_nodes=impact_nodes,
        state=state,
        moving_rigid_wall=moving_rigid_wall,
        constrained_node_ids=constrained_node_ids,
        impactor_mass=impactor_mass,
        next_set_id=next_set_id,
        out_meta=out_meta,
        warnings=warnings,
    )
    _append_gravity(
        lines,
        gravity=gravity,
        end_time=end_time,
        next_set_id=next_set_id,
    )
    _append_impactor_mass(
        lines,
        points=points[:structure_nodes],
        state=state,
        impactor_mass=impactor_mass,
    )
    if out_meta is not None:
        effective_prescribed = state.prescribed_wall or (
            moving_rigid_wall and (float(impactor_mass) <= 0.0 or state.pole)
        )
        reference_nodes = (
            constrained_node_ids if effective_prescribed else impact_nodes
        )
        out_meta["measurement"] = {
            "scenario": state.scenario,
            "scenario_label": state.scenario_label,
            "effective_prescribed_wall": bool(effective_prescribed),
            "impact_axis": [float(value) for value in state.direction],
            "initial_speed_m_s": float(state.speed),
            "impactor_mass_kg": float(impactor_mass),
            "self_contact_enabled": as_bool(impact.get("self_contact_enabled")),
            "self_contact_friction": float(impact.get("self_contact_friction") or 0.0),
            "reference_name": (
                "constrained support" if effective_prescribed else "impact face"
            ),
            "reference_node_ids": [int(value) for value in reference_nodes],
            "support_node_ids": [int(value) for value in constrained_node_ids],
            "coordinate_system": "global Cartesian",
            "impactor_shape": "pole" if state.pole else "flat",
            "pole_diameter_mm": 2.0 * state.pole_radius if state.pole else None,
        }
