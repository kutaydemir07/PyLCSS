# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX constraints: coordinate systems, reference points, rigid bodies, couplings, joints, 3-axis springs, compression-only, cyclic symmetry, and equations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_deck import _orthonormal_basis_from_normal
from pylcss.cae.solver_backends.calculix_elements import emit_gap_elements, emit_point_mass_cards
from pylcss.cae.solver_backends.mesh import id_lines


JOINT_TYPES = ("Hinge", "Ball", "Cylindrical", "Slider", "Weld")
COUPLING_TYPES = ("Kinematic", "Distributing")
CSYS_TYPES = ("Rectangular", "Cylindrical")


# ---------------------------------------------------------------------------
# Reusable Coordinate Systems
# ---------------------------------------------------------------------------

def csys_basis(csys: dict[str, Any], points: np.ndarray | None = None) -> np.ndarray:
    """Compute orthonormal basis matrix ``Q`` (columns = e1, e2, e3) for a CoordinateSystem.

    For ``Rectangular`` returns ``(3, 3)``. For ``Cylindrical`` with ``points``
    of shape ``(N, 3)``, returns ``(N, 3, 3)`` with columns ``(e_r, e_theta, e_z)``.
    """
    ctype = str(csys.get("type") or "Rectangular").strip()
    origin = np.asarray(csys.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    if ctype == "Cylindrical":
        axis = np.asarray(csys.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
        ez = axis / max(float(np.linalg.norm(axis)), 1e-30)
        if points is None:
            e1, e2 = _orthonormal_basis_from_normal(ez)
            return np.column_stack((e2, np.cross(ez, e2), ez))
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        rel = pts - origin[None, :]
        radial = rel - (rel @ ez)[:, None] * ez[None, :]
        rn = np.linalg.norm(radial, axis=1)
        _, fallback = _orthonormal_basis_from_normal(ez)
        er = np.where(rn[:, None] > 1e-12, radial / np.maximum(rn[:, None], 1e-30), fallback[None, :])
        et = np.cross(ez[None, :], er)
        et = et / np.maximum(np.linalg.norm(et, axis=1, keepdims=True), 1e-30)
        ez_arr = np.broadcast_to(ez[None, :], (len(pts), 3))
        return np.stack((er, et, ez_arr), axis=2)

    e1 = np.asarray(csys.get("axis_x", (1.0, 0.0, 0.0)), dtype=float).reshape(3)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-30)
    e2_raw = np.asarray(csys.get("axis_y", (0.0, 1.0, 0.0)), dtype=float).reshape(3)
    e2 = e2_raw - float(np.dot(e2_raw, e1)) * e1
    if float(np.linalg.norm(e2)) <= 1e-12:
        _, e2 = _orthonormal_basis_from_normal(e1)
    else:
        e2 = e2 / float(np.linalg.norm(e2))
    e3 = np.cross(e1, e2)
    return np.column_stack((e1, e2, e3))


def csys_to_orientation_card(csys: dict[str, Any], name: str) -> list[str]:
    """Emit CalculiX ``*ORIENTATION`` for a Rectangular or Cylindrical coordinate system."""
    ctype = str(csys.get("type") or "Rectangular").strip()
    origin = np.asarray(csys.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    if ctype == "Cylindrical":
        axis = np.asarray(csys.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-30)
        p2 = origin + 100.0 * axis
        vals = ", ".join(f"{float(v):.12g}" for v in np.concatenate([origin, p2]))
        return [f"*ORIENTATION, NAME={name}, SYSTEM=CYLINDRICAL", vals]
    q = csys_basis(csys)
    vals = ", ".join(f"{float(v):.12g}" for v in np.concatenate([q[:, 0], q[:, 1]]))
    return [f"*ORIENTATION, NAME={name}, SYSTEM=RECTANGULAR", vals]


def rotate_symmetric_tensor_to_csys(
    tensor_voigt: np.ndarray,
    csys: dict[str, Any],
    coords: np.ndarray | None = None,
) -> np.ndarray:
    """Transform ``(N, 6)`` symmetric tensors ``[xx, yy, zz, xy, yz, zx]`` into ``csys``.

    Computes ``T_local = Q^T T_global Q`` per node (works for both Rectangular
    and Cylindrical coordinate systems -> radial, hoop, axial components!).
    """
    t = np.asarray(tensor_voigt, dtype=float)
    n = t.shape[0]
    mats = np.zeros((n, 3, 3), dtype=float)
    mats[:, 0, 0], mats[:, 1, 1], mats[:, 2, 2] = t[:, 0], t[:, 1], t[:, 2]
    mats[:, 0, 1] = mats[:, 1, 0] = t[:, 3]
    mats[:, 1, 2] = mats[:, 2, 1] = t[:, 4]
    mats[:, 2, 0] = mats[:, 0, 2] = t[:, 5]

    q = csys_basis(csys, coords)
    if q.ndim == 2:
        local = np.einsum("ai,nab,bj->nij", q, mats, q)
    else:
        local = np.einsum("nai,nab,nbj->nij", q, mats, q)

    out = np.empty((n, 6), dtype=float)
    out[:, 0] = local[:, 0, 0]
    out[:, 1] = local[:, 1, 1]
    out[:, 2] = local[:, 2, 2]
    out[:, 3] = local[:, 0, 1]
    out[:, 4] = local[:, 1, 2]
    out[:, 5] = local[:, 2, 0]
    return out


# ---------------------------------------------------------------------------
# Reference Points, Rigid Body & Kinematic / Distributing Couplings
# ---------------------------------------------------------------------------

def emit_reference_point_nodes(
    coords: tuple[float, float, float],
    next_node_id: int,
    *,
    with_rot_node: bool = True,
) -> tuple[list[str], int, int | None, int]:
    """Allocate 1 (or 2 with ROT NODE) CalculiX reference point node(s).

    Returns ``(node_lines, ref_node_id, rot_node_id, next_node_id)``.
    """
    x, y, z = (float(v) for v in coords[:3])
    ref_id = int(next_node_id)
    lines = ["*NODE", f"{ref_id}, {x:.12g}, {y:.12g}, {z:.12g}"]
    if with_rot_node:
        rot_id = ref_id + 1
        lines.append(f"{rot_id}, {x:.12g}, {y:.12g}, {z:.12g}")
        return lines, ref_id, rot_id, rot_id + 1
    return lines, ref_id, None, ref_id + 1


def emit_rigid_body_constraint(
    node_ids_1based: np.ndarray,
    ref_node: int,
    rot_node: int,
    *,
    set_name: str,
) -> list[str]:
    """Emit CalculiX ``*NSET`` + ``*RIGID BODY``."""
    lines = [f"*NSET, NSET={set_name}"]
    lines.extend(id_lines(np.asarray(node_ids_1based, dtype=int)))
    lines.append(f"*RIGID BODY, NSET={set_name}, REF NODE={int(ref_node)}, ROT NODE={int(rot_node)}")
    return lines


def emit_coupling_constraint(
    surface_name: str,
    ref_node: int,
    *,
    constraint_name: str,
    coupling_type: str = "Distributing",
    dofs: list[int] | None = None,
    orientation: str | None = None,
) -> list[str]:
    """Emit CalculiX ``*COUPLING`` + ``*KINEMATIC`` or ``*DISTRIBUTING``."""
    ctype = str(coupling_type or "Distributing").strip().upper()
    if ctype not in {"KINEMATIC", "DISTRIBUTING"}:
        raise SolverBackendError(f"Unsupported coupling type: {coupling_type!r}.")
    hdr = f"*COUPLING, CONSTRAINT NAME={constraint_name}, REF NODE={int(ref_node)}, SURFACE={surface_name}"
    if orientation:
        hdr += f", ORIENTATION={orientation}"
    lines = [hdr, f"*{ctype}"]
    # CalculiX *KINEMATIC accepts only translational DOFs 1..3; *DISTRIBUTING accepts 1..6.
    max_dof = 3 if ctype == "KINEMATIC" else 6
    default_dofs = [1, 2, 3] if ctype == "KINEMATIC" else [1, 2, 3, 4, 5, 6]
    active = sorted({int(d) for d in (dofs if dofs else default_dofs) if 1 <= int(d) <= max_dof})
    if not active:
        active = [1, 2, 3]
    if active == [1, 2, 3, 4, 5, 6]:
        lines.append("1, 6")
    elif active == [1, 2, 3]:
        lines.append("1, 3")
    else:
        for d in active:
            lines.append(f"{d}, {d}")
    return lines


# ---------------------------------------------------------------------------
# Mechanical Joints (Hinge, Ball, Cylindrical, Slider, Weld — Rigid or Spring)
# ---------------------------------------------------------------------------

def emit_mechanical_joint(
    *,
    joint_name: str,
    joint_type: str,
    surf_a_nodes_1based: np.ndarray,
    surf_b_nodes_1based: np.ndarray,
    center: tuple[float, float, float],
    axis: tuple[float, float, float],
    next_node_id: int,
    next_element_id: int,
    formulation: str = "Rigid",
    stiffness_trans: float = 1e6,
    stiffness_rot: float = 1e6,
) -> tuple[list[str], int, int]:
    """Create a mechanical joint between two part node groups via paired rigid bodies.

    Local joint frame has local axis 1 along ``axis`` (hinge/cylinder/slider axis):
    - ``Weld``: locks U1, U2, U3, UR1, UR2, UR3
    - ``Ball``: locks U1, U2, U3 (all 3 rotations free)
    - ``Hinge``: locks U1, U2, U3, UR2, UR3 (rotation UR1 about ``axis`` free)
    - ``Cylindrical``: locks U2, U3, UR2, UR3 (sliding U1 & rotation UR1 about ``axis`` free)
    - ``Slider``: locks U2, U3, UR1, UR2, UR3 (sliding U1 along ``axis`` free)

    In ``Rigid`` formulation, locked DOFs are coupled via ``*TRANSFORM`` + ``*EQUATION``.
    In ``Spring`` formulation, locked DOFs are connected with ``SPRING2`` elements.
    """
    jtype = str(joint_type or "Hinge").strip()
    if jtype not in JOINT_TYPES:
        raise SolverBackendError(f"Unsupported joint type: {joint_type!r}.")

    e1, e2 = _orthonormal_basis_from_normal(np.asarray(axis, dtype=float))
    lines: list[str] = []

    # Allocate ref/rot pairs for Side A and Side B at the joint center
    lines_a, ref_a, rot_a, next_node_id = emit_reference_point_nodes(center, next_node_id, with_rot_node=True)
    lines_b, ref_b, rot_b, next_node_id = emit_reference_point_nodes(center, next_node_id, with_rot_node=True)
    lines.extend(lines_a)
    lines.extend(lines_b)

    # Attach Side A and Side B surfaces to their respective reference/rotation nodes
    set_a = f"JNT_A_{joint_name}"[:72]
    set_b = f"JNT_B_{joint_name}"[:72]
    lines.extend(emit_rigid_body_constraint(surf_a_nodes_1based, ref_a, rot_a, set_name=set_a))
    lines.extend(emit_rigid_body_constraint(surf_b_nodes_1based, ref_b, rot_b, set_name=set_b))

    # Local rectangular coordinate system on the 4 joint reference/rotation nodes
    jnt_nset = f"JNT_N_{joint_name}"[:72]
    lines.append(f"*NSET, NSET={jnt_nset}")
    lines.append(f"{ref_a}, {rot_a}, {ref_b}, {rot_b}")
    t_vals = ", ".join(f"{float(v):.12g}" for v in np.concatenate([e1, e2]))
    lines.extend([f"*TRANSFORM, NSET={jnt_nset}, TYPE=R", t_vals])

    locked_trans = {
        "Weld": (1, 2, 3),
        "Ball": (1, 2, 3),
        "Hinge": (1, 2, 3),
        "Cylindrical": (2, 3),
        "Slider": (2, 3),
    }[jtype]
    locked_rot = {
        "Weld": (1, 2, 3),
        "Ball": (),
        "Hinge": (2, 3),
        "Cylindrical": (2, 3),
        "Slider": (1, 2, 3),
    }[jtype]

    if str(formulation or "Rigid").strip().lower() == "spring":
        # Connect locked DOFs via SPRING2 elements in local orientation
        orient_name = f"OR_JNT_{joint_name}"[:72]
        lines.extend([f"*ORIENTATION, NAME={orient_name}, SYSTEM=RECTANGULAR", t_vals])
        for dof in locked_trans:
            elset = f"JSPR_T{dof}_{joint_name}"[:72]
            lines.extend([
                f"*ELEMENT, TYPE=SPRING2, ELSET={elset}",
                f"{next_element_id}, {ref_a}, {ref_b}",
                f"*SPRING, ELSET={elset}, ORIENTATION={orient_name}",
                f"{dof}, {dof}",
                f"{float(stiffness_trans):.12g}",
            ])
            next_element_id += 1
        for dof in locked_rot:
            elset = f"JSPR_R{dof}_{joint_name}"[:72]
            lines.extend([
                f"*ELEMENT, TYPE=SPRING2, ELSET={elset}",
                f"{next_element_id}, {rot_a}, {rot_b}",
                f"*SPRING, ELSET={elset}, ORIENTATION={orient_name}",
                f"{dof}, {dof}",
                f"{float(stiffness_rot):.12g}",
            ])
            next_element_id += 1
    else:
        # Rigid joint via *EQUATION in the transformed joint local coordinates
        lines.append("*EQUATION")
        for dof in locked_trans:
            lines.extend(["2", f"{ref_a}, {dof}, 1.0, {ref_b}, {dof}, -1.0"])
        for dof in locked_rot:
            lines.extend(["2", f"{rot_a}, {dof}, 1.0, {rot_b}, {dof}, -1.0"])

    return lines, next_node_id, next_element_id


# ---------------------------------------------------------------------------
# 3-Axis Surface & Point Springs (SPRING1 / SPRING2 / SPRINGA)
# ---------------------------------------------------------------------------

def emit_three_axis_springs(
    node_ids_1based: np.ndarray,
    stiffness_xyz: tuple[float, float, float],
    *,
    elset_prefix: str,
    element_start: int,
    area_weights: np.ndarray | None = None,
    stiffness_per_area: bool = True,
    csys: dict[str, Any] | None = None,
) -> tuple[list[str], int]:
    """Emit ``SPRING1`` elements along up to 3 independent axes (K1, K2, K3).

    Supports both stiffness-per-area (Winkler) and total surface stiffness,
    in global coordinates or any Rectangular/Cylindrical ``csys``.
    """
    nodes = np.asarray(node_ids_1based, dtype=int).reshape(-1)
    if nodes.size == 0:
        raise SolverBackendError(f"Spring {elset_prefix!r} matched no nodes.")
    ks = [float(v or 0.0) for v in stiffness_xyz[:3]]
    if not any(k > 0.0 for k in ks):
        raise SolverBackendError(f"Spring {elset_prefix!r} requires at least one positive stiffness.")

    if area_weights is not None and len(area_weights) == len(nodes):
        w = np.maximum(np.asarray(area_weights, dtype=float), 0.0)
        w_sum = float(w.sum())
        if w_sum <= 1e-16:
            scales = np.ones(len(nodes), dtype=float) / len(nodes)
        else:
            scales = w if stiffness_per_area else (w / w_sum)
    else:
        scales = np.ones(len(nodes), dtype=float) if stiffness_per_area else (np.ones(len(nodes)) / len(nodes))

    lines: list[str] = []
    orient_suffix = ""
    if csys is not None:
        orient_name = f"OR_{elset_prefix}"[:72]
        lines.extend(csys_to_orientation_card(csys, orient_name))
        orient_suffix = f", ORIENTATION={orient_name}"

    elem_id = int(element_start)
    for dof_idx, k_base in enumerate(ks, start=1):
        if k_base <= 0.0:
            continue
        groups: dict[str, list[int]] = {}
        for nid, sc in zip(nodes.tolist(), scales.tolist()):
            k_node = k_base * sc
            if k_node <= 1e-16:
                continue
            groups.setdefault(f"{k_node:.6g}", []).append(nid)
        for g_idx, (k_txt, nids) in enumerate(groups.items(), start=1):
            elset = f"{elset_prefix}_D{dof_idx}_{g_idx}"[:72]
            lines.append(f"*ELEMENT, TYPE=SPRING1, ELSET={elset}")
            for nid in nids:
                lines.append(f"{elem_id}, {nid}")
                elem_id += 1
            lines.extend([f"*SPRING, ELSET={elset}{orient_suffix}", f"{dof_idx}", k_txt])
    return lines, elem_id


def emit_two_point_spring(
    node_a_1based: int,
    node_b_1based: int,
    stiffness: float,
    *,
    elset: str,
    element_id: int,
    axial: bool = True,
    dof_a: int = 1,
    dof_b: int = 1,
) -> tuple[list[str], int]:
    """Emit a ``SPRINGA`` (axial line-of-action) or ``SPRING2`` (DOF-to-DOF) spring."""
    k = float(stiffness)
    if k <= 0.0:
        raise SolverBackendError("Spring stiffness must be positive.")
    if axial:
        lines = [
            f"*ELEMENT, TYPE=SPRINGA, ELSET={elset}",
            f"{element_id}, {int(node_a_1based)}, {int(node_b_1based)}",
            f"*SPRING, ELSET={elset}",
            "",
            f"{k:.12e}",
        ]
    else:
        lines = [
            f"*ELEMENT, TYPE=SPRING2, ELSET={elset}",
            f"{element_id}, {int(node_a_1based)}, {int(node_b_1based)}",
            f"*SPRING, ELSET={elset}",
            f"{int(dof_a)}, {int(dof_b)}",
            f"{k:.12e}",
        ]
    return lines, element_id + 1


# ---------------------------------------------------------------------------
# Cyclic Symmetry & Custom Linear Equations
# ---------------------------------------------------------------------------

def emit_cyclic_symmetry(
    *,
    name: str,
    slave_surface: str,
    master_surface: str,
    num_sectors: int,
    axis_point_a: tuple[float, float, float],
    axis_point_b: tuple[float, float, float],
    position_tolerance: float | None = None,
    harmonic_n: int | None = None,
) -> list[str]:
    """Emit CalculiX ``*TIE, CYCLIC SYMMETRY`` + ``*CYCLIC SYMMETRY MODEL``."""
    n_sec = int(num_sectors)
    if n_sec < 2:
        raise SolverBackendError("Cyclic symmetry requires at least 2 sectors (N >= 2).")
    tie_name = f"CYC_{name}"[:72]
    tol_str = f", POSITION TOLERANCE={float(position_tolerance):.12g}" if position_tolerance else ""
    pts = ", ".join(f"{float(v):.12g}" for v in (*axis_point_a[:3], *axis_point_b[:3]))
    lines = [
        f"*TIE, NAME={tie_name}, CYCLIC SYMMETRY{tol_str}",
        f"{slave_surface}, {master_surface}",
        f"*CYCLIC SYMMETRY MODEL, N={n_sec}, TIE={tie_name}",
        pts,
    ]
    if harmonic_n is not None:
        lines.extend(["*SELECT CYCLIC SYMMETRY MODES, NMIN=" + str(int(harmonic_n)) + ", NMAX=" + str(int(harmonic_n))])
    return lines


def emit_linear_equations(equations: list[list[tuple[int, int, float]]]) -> list[str]:
    """Emit CalculiX ``*EQUATION`` cards from lists of ``[(node_1based, dof_1based, coeff), ...]``."""
    if not equations:
        return []
    lines = ["*EQUATION"]
    for terms in equations:
        if len(terms) < 2:
            raise SolverBackendError("Each *EQUATION requires at least 2 terms.")
        lines.append(str(len(terms)))
        flat: list[str] = []
        for nid, dof, coeff in terms:
            flat.append(f"{int(nid)}, {int(dof)}, {float(coeff):.12g}")
        # Max 4 terms (12 entries) per line per CalculiX card formatting
        for idx in range(0, len(flat), 4):
            lines.append(", ".join(flat[idx : idx + 4]))
    return lines


__all__ = [
    "COUPLING_TYPES",
    "CSYS_TYPES",
    "JOINT_TYPES",
    "csys_basis",
    "csys_to_orientation_card",
    "emit_coupling_constraint",
    "emit_cyclic_symmetry",
    "emit_gap_elements",
    "emit_linear_equations",
    "emit_mechanical_joint",
    "emit_point_mass_cards",
    "emit_reference_point_nodes",
    "emit_rigid_body_constraint",
    "emit_three_axis_springs",
    "emit_two_point_spring",
    "rotate_symmetric_tensor_to_csys",
]
