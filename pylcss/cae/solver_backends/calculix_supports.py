# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Nodes and directions that a support holds, its local axes, and the springs of an elastic support."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.coordinate_axes import basis_from_normal
from pylcss.cae.solver_backends.element_faces import surface_node_normals, surface_weights
from pylcss.cae.solver_backends.validation import integer, positive_float


def _planar_face_normal(geoms: list[Any], label: str, support: str = "Roller / Frictionless") -> np.ndarray:
    """Return shared unit normal of planar CAD face(s)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    normals: list[np.ndarray] = []
    for geom in geoms:
        wrapped = getattr(geom, "wrapped", None)
        if wrapped is None or getattr(geom, "ShapeType", lambda: None)() != "Face":
            raise SolverBackendError(
                f"{label}: {support} support needs planar CAD faces."
            )
        surf = BRepAdaptor_Surface(wrapped)
        if surf.GetType() != GeomAbs_Plane:
            hint = (
                "Use Cylindrical support for cylindrical bores or pins."
                if support.startswith("Roller")
                else "On a solid mesh it follows curved faces; on a shell mesh select flat faces."
            )
            raise SolverBackendError(f"{label}: {support} support requires planar faces here. {hint}")
        d = surf.Plane().Axis().Direction()
        vec = np.array([float(d.X()), float(d.Y()), float(d.Z())], dtype=float)
        vec /= max(float(np.linalg.norm(vec)), 1e-30)
        normals.append(vec)
    if not normals:
        raise SolverBackendError(f"{label}: select at least one planar CAD face.")
    ref = normals[0]
    for other in normals[1:]:
        if abs(float(np.dot(ref, other))) < 1.0 - 1e-4:
            raise SolverBackendError(
                f"{label}: selected faces are not parallel. Create one roller / frictionless "
                "support per direction."
            )
    return ref


def _fitted_cylinder_axis(geoms: list[Any], label: str) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares cylinder axis through faces that are cylindrical in shape only.

    Exported or morphed CAD stores bores as B-spline or triangulated faces. The axis is the
    direction most nearly perpendicular to every surface normal (area weighted); its
    position is the circle fitted to the face points projected along it. Raises when the
    faces deviate from one common cylinder by more than 2 % of its radius.
    """
    corners = []
    for geom in geoms:
        try:
            vertices, triangles = geom.tessellate(0.01, 0.1)
        except Exception as exc:
            raise SolverBackendError(f"{label}: could not sample the selected faces ({exc}).") from exc
        if triangles:
            verts = np.array([(v.x, v.y, v.z) for v in vertices], dtype=float)
            corners.append(verts[np.asarray(triangles, dtype=int)])
    if not corners:
        raise SolverBackendError(f"{label}: Cylindrical support requires cylindrical faces (e.g. bores or shafts).")
    tri = np.concatenate(corners)
    area_normals = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    values, vectors = np.linalg.eigh(area_normals.T @ (area_normals / np.maximum(
        np.linalg.norm(area_normals, axis=1, keepdims=True), 1e-30)))
    direction = vectors[:, 0]
    if values[1] < 0.02 * values[2]:
        # All normals point the same way: a flat face, not part of a cylinder.
        raise SolverBackendError(f"{label}: Cylindrical support requires cylindrical faces (e.g. bores or shafts).")
    points = tri.reshape(-1, 3)
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(direction, e1)
    xy = np.column_stack((points @ e1, points @ e2))
    # Algebraic circle fit: x² + y² = 2 a x + 2 b y + c.
    lhs = np.column_stack((2.0 * xy, np.ones(len(xy))))
    (a, b, c), *_ = np.linalg.lstsq(lhs, (xy**2).sum(axis=1), rcond=None)
    radius = float(np.sqrt(max(c + a * a + b * b, 0.0)))
    spread = np.abs(np.linalg.norm(xy - (a, b), axis=1) - radius)
    if radius <= 0.0 or float(spread.max()) > 0.02 * radius + 1e-3:
        raise SolverBackendError(
            f"{label}: Cylindrical support requires cylindrical faces (e.g. bores or shafts); "
            f"the selection deviates from a cylinder by up to {float(spread.max()):.3g} mm."
        )
    origin = a * e1 + b * e2 + float(np.mean(points @ direction)) * direction
    return origin, direction / np.linalg.norm(direction)


def _cylindrical_face_axis(geoms: list[Any], label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return shared ``(origin, unit_axis)`` of coaxial cylindrical CAD face(s)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    axes: list[tuple[np.ndarray, np.ndarray]] = []
    for geom in geoms:
        wrapped = getattr(geom, "wrapped", None)
        if wrapped is None or getattr(geom, "ShapeType", lambda: None)() != "Face":
            raise SolverBackendError(
                f"{label}: Cylindrical support needs cylindrical CAD faces."
            )
    for geom in geoms:
        surf = BRepAdaptor_Surface(geom.wrapped)
        if surf.GetType() != GeomAbs_Cylinder:
            # A bore exported as B-spline or triangles: fit the axis to the faces' shape.
            return _fitted_cylinder_axis(geoms, label)
        ax = surf.Cylinder().Axis()
        loc = ax.Location()
        d = ax.Direction()
        origin = np.array([float(loc.X()), float(loc.Y()), float(loc.Z())], dtype=float)
        direction = np.array([float(d.X()), float(d.Y()), float(d.Z())], dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-30)
        axes.append((origin, direction))
    if not axes:
        raise SolverBackendError(f"{label}: select at least one cylindrical CAD face.")
    ref_origin, ref_dir = axes[0]
    for origin, direction in axes[1:]:
        if abs(float(np.dot(ref_dir, direction))) < 1.0 - 1e-4:
            raise SolverBackendError(
                f"{label}: the selected cylindrical faces are not coaxial. Create one cylindrical "
                "support per hole or shaft."
            )
        perp = float(np.linalg.norm(np.cross(origin - ref_origin, ref_dir)))
        if perp > 1e-2:
            raise SolverBackendError(
                f"{label}: the selected cylindrical faces have different axes. Create one "
                "cylindrical support per hole or shaft."
            )
    return ref_origin, ref_dir


def constraint_transform_spec(
    constraint: dict[str, Any],
    geoms: list[Any],
    label: str,
) -> tuple[list[int], tuple[str, np.ndarray] | None]:
    """Return ``(local_dofs_0based, transform_spec)`` for a support constraint.

    ``transform_spec`` is ``None`` when the constraint uses global Cartesian
    axes, ``('R', [e1x, e1y, e1z, e2x, e2y, e2z])`` for a rectangular local
    ``*TRANSFORM``, or ``('C', [p1x, p1y, p1z, p2x, p2y, p2z])`` for a
    cylindrical local ``*TRANSFORM``.
    """
    raw_kind = str(
        constraint.get("support_type") or constraint.get("type") or ""
    ).strip().lower()
    if raw_kind in {"roller / frictionless", "roller_/_frictionless", "frictionless", "roller"}:
        normal = _planar_face_normal(geoms, label)
        abs_n = np.abs(normal)
        major = int(np.argmax(abs_n))
        if abs_n[major] >= 1.0 - 1e-7:
            return [major], None
        e1, e2 = basis_from_normal(normal)
        return [0], ("R", np.concatenate([e1, e2]))
    if raw_kind in {"cylindrical", "cylindrical_support", "pin"}:
        origin, direction = _cylindrical_face_axis(geoms, label)
        p2 = origin + direction * 100.0
        # In CalculiX cylindrical *TRANSFORM: DOF 1 = radial, DOF 2 = tangential, DOF 3 = axial.
        dofs = [
            dof for dof, (key, default) in enumerate((
                ("cylindrical_radial_fixed", True),
                ("cylindrical_tangential_fixed", False),
                ("cylindrical_axial_fixed", False),
            ))
            if bool(constraint.get(key, default))
        ]
        if not dofs:
            raise SolverBackendError(f"{label}: fix at least one cylindrical direction.")
        return dofs, ("C", np.concatenate([origin, p2]))
    try:
        fixed_dofs = [
            integer(value, label=f"{label} DOF")
            for value in constraint.get("fixed_dofs", [0, 1, 2])
        ]
    except TypeError as exc:
        raise SolverBackendError(f"{label} fixed_dofs must be a sequence.") from exc
    if not set(fixed_dofs).issubset({0, 1, 2, 3, 4, 5}):
        raise SolverBackendError(f"{label} fixed_dofs may only contain 0..5.")
    if constraint.get("cartesian_axes") is not None:
        axes = np.asarray(constraint["cartesian_axes"], dtype=float)
        if axes.shape != (2, 3) or not np.allclose(axes @ axes.T, np.eye(2), rtol=0.0, atol=1e-8):
            raise SolverBackendError(f"{label} needs two Cartesian directions that are "
                                     "perpendicular unit vectors.")
        return fixed_dofs, ("R", axes.reshape(-1))
    if constraint.get("cylindrical_axes") is not None:
        # Two points on the axis; the directions are radial, tangential and axial.
        return fixed_dofs, ("C", np.asarray(constraint["cylindrical_axes"], dtype=float).reshape(6))
    return fixed_dofs, None


def node_local_basis_matrices(
    transform_spec: tuple[str, np.ndarray],
    coords: np.ndarray,
) -> np.ndarray:
    """Return ``(n, 3, 3)`` orthonormal local basis matrices ``Q`` (columns = e1, e2, e3)
    matching CalculiX ``*TRANSFORM`` at ``coords`` (shape ``(n, 3)``).
    """
    pts = np.asarray(coords, dtype=float).reshape(-1, 3)
    n = pts.shape[0]
    kind, data = transform_spec
    if kind == "R":
        e1 = np.asarray(data[:3], dtype=float)
        e1 = e1 / max(float(np.linalg.norm(e1)), 1e-30)
        e2 = np.asarray(data[3:6], dtype=float)
        e2 = e2 - float(np.dot(e2, e1)) * e1
        e2 = e2 / max(float(np.linalg.norm(e2)), 1e-30)
        e3 = np.cross(e1, e2)
        e3 = e3 / max(float(np.linalg.norm(e3)), 1e-30)
        q = np.column_stack((e1, e2, e3))
        return np.broadcast_to(q[None, :, :], (n, 3, 3)).copy()
    if kind == "C":
        p1 = np.asarray(data[:3], dtype=float)
        p2 = np.asarray(data[3:6], dtype=float)
        ez = p2 - p1
        ez = ez / max(float(np.linalg.norm(ez)), 1e-30)
        rel = pts - p1[None, :]
        radial = rel - (rel @ ez)[:, None] * ez[None, :]
        rnorm = np.linalg.norm(radial, axis=1)
        fallback_e1, _ = basis_from_normal(ez)
        fallback_r = np.cross(ez, fallback_e1)
        fallback_r = fallback_r / max(float(np.linalg.norm(fallback_r)), 1e-30)
        er = np.where(
            rnorm[:, None] > 1e-12,
            radial / np.maximum(rnorm[:, None], 1e-30),
            fallback_r[None, :],
        )
        et = np.cross(ez[None, :], er)
        et = et / np.maximum(np.linalg.norm(et, axis=1, keepdims=True), 1e-30)
        ez_arr = np.broadcast_to(ez[None, :], (n, 3))
        return np.stack((er, et, ez_arr), axis=2)
    raise SolverBackendError(f"Unsupported *TRANSFORM type: {kind!r}.")


def hold_in_local_axes(
    node_transforms: dict[int, np.ndarray],
    node_ids: np.ndarray,
    bases: np.ndarray,
    label: str,
) -> None:
    """Record the ``*TRANSFORM`` axes of a support; refuse nodes held in other local axes."""
    shared = sum(
        int(nid) in node_transforms
        and not np.allclose(node_transforms[int(nid)], basis, rtol=0.0, atol=1e-8)
        for nid, basis in zip(node_ids, bases)
    )
    if shared:
        raise SolverBackendError(
            f"{label} shares {shared} node(s) with another local-coordinate support "
            "(Roller / Frictionless, Cylindrical or a named coordinate system). CalculiX "
            "allows only one local coordinate system (*TRANSFORM) per node."
        )
    node_transforms.update((int(nid), basis) for nid, basis in zip(node_ids, bases))


def boundaries_for_transforms(
    boundary_lines: list[str],
    global_sets: dict[str, tuple[str, np.ndarray]],
    node_transforms: dict[int, np.ndarray],
) -> list[str]:
    """Convert global ``*BOUNDARY`` lines on ``*TRANSFORM`` nodes into their local frames.

    A node that one support holds in local axes reads the lines of every support in those
    axes. ``global_sets`` maps the node set of each support in global axes to its label and
    nodes. Sets that read the same in both axes keep their lines.
    """
    by_set: dict[str, list[list[str]]] = {}
    for line in boundary_lines:
        fields = [field.strip() for field in line.split(",")]
        if fields[0] in global_sets and int(fields[1]) <= 3:
            by_set.setdefault(fields[0], []).append(fields)
    replaced: dict[str, list[str]] = {}
    for set_name, rows in by_set.items():
        label, node_ids = global_sets[set_name]
        held = {int(fields[1]) - 1: float(fields[3]) for fields in rows}
        local = {
            int(nid): _held_in_local_axes(held, node_transforms[int(nid)], label)
            for nid in node_ids if int(nid) in node_transforms
        }
        if any(axes.keys() != held.keys() or any(abs(axes[a] - held[a]) > 1e-12 for a in held)
               for axes in local.values()):
            replaced[set_name] = [
                f"{int(nid)}, {axis + 1}, {axis + 1}, {value:.12g}"
                for nid in node_ids for axis, value in sorted(local.get(int(nid), held).items())
            ]
    if not replaced:
        return boundary_lines
    kept = [
        line for line in boundary_lines
        if line.split(",")[0] not in replaced or int(line.split(",")[1]) > 3
    ]
    return kept + [line for lines in replaced.values() for line in lines]


def _held_in_local_axes(held: dict[int, float], basis: np.ndarray, label: str) -> dict[int, float]:
    """``{global axis: displacement}`` as ``{local axis: displacement}``."""
    if len(held) == 3:
        return dict(enumerate(np.array([held[axis] for axis in range(3)]) @ basis))
    local = {}
    for axis, value in held.items():
        along = int(np.argmax(np.abs(basis[axis])))
        if abs(basis[axis, along]) < 1.0 - 1e-6:
            raise SolverBackendError(
                f"{label} touches a support in other local axes that are not parallel to the "
                "directions it holds, and CalculiX reads one set of axes (*TRANSFORM) per node. "
                "Give both supports the same coordinate system, hold all three directions, or "
                "select faces that do not touch."
            )
        local[along] = value if basis[axis, along] > 0.0 or value == 0.0 else -value
    return local


def rotate_cloads_for_transforms(
    cload_totals: dict[tuple[int, int], float],
    node_transforms: dict[int, np.ndarray],
) -> None:
    """Convert global ``*CLOAD`` vectors on ``*TRANSFORM`` nodes into their local frames.

    CalculiX interprets both ``*BOUNDARY`` and ``*CLOAD`` in the node's local
    ``*TRANSFORM`` system whenever one is attached to that node.
    """
    if not node_transforms or not cload_totals:
        return
    affected = {nid for (nid, _dof) in cload_totals if nid in node_transforms}
    for nid in affected:
        q = node_transforms[nid]
        # Translational DOFs 1, 2, 3
        f_glob = np.array(
            [cload_totals.pop((nid, d), 0.0) for d in (1, 2, 3)],
            dtype=float,
        )
        if np.any(np.abs(f_glob) > 1e-16):
            f_loc = q.T @ f_glob
            for dof, val in enumerate(f_loc, start=1):
                if abs(float(val)) > 1e-16:
                    cload_totals[(nid, dof)] = float(val)
        # Rotational DOFs 4, 5, 6 (if present on shells/beams/reference nodes)
        m_glob = np.array(
            [cload_totals.pop((nid, d), 0.0) for d in (4, 5, 6)],
            dtype=float,
        )
        if np.any(np.abs(m_glob) > 1e-16):
            m_loc = q.T @ m_glob
            for dof, val in enumerate(m_loc, start=4):
                if abs(float(val)) > 1e-16:
                    cload_totals[(nid, dof)] = float(val)


def is_elastic_support(constraint: dict[str, Any]) -> bool:
    raw = str(constraint.get("support_type") or constraint.get("type") or "").strip().lower()
    return raw in {"elastic support", "elastic_support"}


def _face_frame(geoms: list[Any], label: str) -> tuple[str, np.ndarray, np.ndarray]:
    """``("plane", normal, 0)`` or ``("cylinder", origin, axis)`` of the selected CAD faces."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

    kinds = set()
    for geom in geoms:
        wrapped = getattr(geom, "wrapped", None)
        if wrapped is None or getattr(geom, "ShapeType", lambda: None)() != "Face":
            raise SolverBackendError(f"{label}: An elastic support needs CAD faces.")
        kinds.add(BRepAdaptor_Surface(wrapped).GetType())
    if kinds == {GeomAbs_Plane}:
        return "plane", _planar_face_normal(geoms, label), np.zeros(3)
    if kinds == {GeomAbs_Cylinder}:
        origin, axis = _cylindrical_face_axis(geoms, label)
        return "cylinder", origin, axis
    raise SolverBackendError(
        f"{label}: An elastic support needs flat faces that face the same way, or coaxial "
        "cylindrical faces. Split other faces into separate supports."
    )


def support_node_areas(
    mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any], label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-based nodes of the selected faces and the area each one supports.

    Quadratic faces give corner nodes no (or a slightly negative) share.
    Clipping keeps every spring positive and the rescale keeps the area.
    """
    weights = surface_weights(mesh, node_ids_1based, geoms)
    total = sum(weights.values())
    positive = {node: area for node, area in weights.items() if area > 0.0}
    if total <= 1e-16 or not positive:
        raise SolverBackendError(
            f"{label}: no element face of the mesh lies wholly on the selected faces. "
            "Use a smaller element size there, or select the faces again.")
    nodes = np.array(sorted(positive), dtype=int)
    areas = np.array([positive[node] for node in nodes])
    return nodes, areas * (total / areas.sum())


def compression_only_normals(
    mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any], label: str, warnings: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """One-based nodes of a compression-only support and the outward unit normal at each.

    Every node is held along its own surface normal, so a bore or a dome is
    supported as well as a flat face.
    """
    normals = surface_node_normals(mesh, node_ids_1based, geoms)
    if not normals:
        raise SolverBackendError(
            f"{label}: a compression-only support needs whole element faces, and none lies on the "
            "selection. Use a smaller element size there, or select the faces again.")
    nodes = np.array(sorted(normals), dtype=int)
    left_out = np.setdiff1d(np.asarray(node_ids_1based, dtype=int) - 1, nodes).size
    if left_out:
        warnings.append(f"{label}: {left_out} selected node(s) lie on no whole selected element face "
                        "and get no compression-only gap.")
    return nodes + 1, np.array([normals[node] for node in nodes])


def elastic_support_springs(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    constraint: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    """Nodal springs of an elastic (Winkler) support.

    Each node gets the foundation stiffness times its consistent share of the
    face area, acting normal to a flat face or radially on a cylinder.
    """
    stiffness = positive_float(constraint.get("foundation_stiffness"), label=f"{label} foundation stiffness")
    kind, first, second = _face_frame(geoms, label)
    nodes0, areas = support_node_areas(mesh, node_ids_1based, geoms, label)
    node_stiffness = stiffness * _spring_shares(constraint, areas)
    coords = np.asarray(mesh.p, dtype=float).T[nodes0]
    if kind == "plane":
        normals = np.repeat(first[None, :], nodes0.size, axis=0)
        e1, e2 = basis_from_normal(first)
        transform = ("R", np.concatenate([e1, e2]))
    else:
        origin, axis = first, second
        radial = coords - origin
        radial -= (radial @ axis)[:, None] * axis[None, :]
        lengths = np.linalg.norm(radial, axis=1)
        if np.any(lengths <= 1e-9):
            raise SolverBackendError(f"{label}: a node lies on the cylinder axis.")
        normals = radial / lengths[:, None]
        transform = ("C", np.concatenate([origin, origin + 100.0 * axis]))
    return {"nodes0": nodes0, "stiffness": node_stiffness, "normals": normals,
            "transform": transform, "area": float(areas.sum())}


def elastic_support_cards(
    mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any], support: dict[str, Any], label: str, *,
    name: str, node_start: int, element_start: int,
) -> tuple[list[str], int]:
    """The springs of an elastic support, and the next free element number."""
    lines: list[str] = []
    along_axes = support.get("foundation_stiffness_axes")
    if along_axes is not None:
        nodes, areas = support_node_areas(mesh, node_ids_1based, geoms, label)
        shares = _spring_shares(support, areas)
        for axis, stiffness in enumerate(along_axes, start=1):
            if stiffness > 0.0:
                cards, element_start = _spring_cards(
                    f"{name}_D{axis}", axis, nodes + node_start + 1, stiffness * shares, element_start)
                lines.extend(cards)
        return lines, element_start
    springs = elastic_support_springs(mesh, node_ids_1based, geoms, support, label)
    system, data = springs["transform"]
    # A SPRING1 element ignores *TRANSFORM: its *SPRING card names the axes of its direction.
    lines.extend([
        f"*ORIENTATION, NAME=OR_{name}, SYSTEM={'RECTANGULAR' if system == 'R' else 'CYLINDRICAL'}",
        ", ".join(f"{v:.12g}" for v in data)])
    # Local direction 1 is the face normal, or the radius of a cylinder.
    cards, element_start = _spring_cards(
        name, 1, springs["nodes0"] + node_start + 1, springs["stiffness"], element_start, f", ORIENTATION=OR_{name}")
    return lines + cards, element_start


def _spring_cards(
    name: str, direction: int, nodes: np.ndarray, stiffness: np.ndarray, element_start: int, orientation: str = "",
) -> tuple[list[str], int]:
    """``SPRING1`` elements to the ground. Springs of equal stiffness share a set."""
    groups: dict[str, list[int]] = {}
    for node, value in zip(nodes.tolist(), stiffness.tolist()):
        # CalculiX rejects a spring stiffness without a decimal point ("125").
        groups.setdefault(f"{value:.6e}", []).append(node)
    lines: list[str] = []
    for number, (value, members) in enumerate(groups.items(), start=1):
        elset = f"{name}_{number}"
        lines.append(f"*ELEMENT, TYPE=SPRING1, ELSET={elset}")
        lines.extend(f"{element}, {node}" for element, node in enumerate(members, start=element_start))
        element_start += len(members)
        lines.extend([f"*SPRING, ELSET={elset}{orientation}", str(direction), value])
    return lines, element_start


def _spring_shares(support: dict[str, Any], areas: np.ndarray) -> np.ndarray:
    """What the stiffness is multiplied by at each node: it is per area, or that of the whole support ("Total")."""
    return areas / areas.sum() if support.get("stiffness_mode") == "Total" else areas


def elastic_support_forces(
    mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any], support: dict[str, Any], label: str,
    displacement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(n_points, 3)`` forces the springs of an elastic support put on the part, and their nodes (from 0)."""
    displacement = np.asarray(displacement)
    forces = np.zeros_like(displacement)
    along_axes = support.get("foundation_stiffness_axes")
    if along_axes is not None:
        nodes, areas = support_node_areas(mesh, node_ids_1based, geoms, label)
        forces[nodes] = -displacement[nodes] * _spring_shares(support, areas)[:, None] * along_axes
        return forces, nodes
    springs = elastic_support_springs(mesh, node_ids_1based, geoms, support, label)
    nodes, normals = springs["nodes0"], springs["normals"]
    stretch = np.einsum("ij,ij->i", displacement[nodes], normals)
    forces[nodes] = -(springs["stiffness"] * stretch)[:, None] * normals
    return forces, nodes
