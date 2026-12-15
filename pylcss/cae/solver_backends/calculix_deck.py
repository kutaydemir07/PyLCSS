# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX input-deck generation."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import (
    id_lines,
    load_vector,
    mesh_to_tet4,
    mesh_to_tet10,
    tet10_connectivity,
)
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    tet_face_sets_for_geometries,
)
from pylcss.cae.solver_backends.validation import (
    finite_float,
    integer,
    nonnegative_float,
    positive_float,
    validate_isotropic_material,
)


def _surface_area_weights_from_mesh_selection(
    geometries: list[Any],
) -> dict[int, float]:
    """Return tributary nodal areas from mesh-selection surface triangles."""
    weights: dict[int, float] = {}
    for geom in geometries or []:
        if not isinstance(geom, dict):
            continue
        node_ids = geom.get("surface_node_ids")
        vertices = geom.get("surface_vertices")
        triangles = geom.get("surface_triangles")
        if node_ids is None or vertices is None or triangles is None:
            continue
        try:
            node_ids_arr = np.asarray(node_ids, dtype=int).reshape(-1)
            verts = np.asarray(vertices, dtype=float)
            tris = np.asarray(triangles, dtype=int)
        except (TypeError, ValueError):
            continue
        if (
            verts.ndim != 2
            or verts.shape[1] < 3
            or tris.ndim != 2
            or tris.shape[1] < 3
            or node_ids_arr.size != verts.shape[0]
        ):
            continue
        for tri in tris[:, :3]:
            if np.any(tri < 0) or np.any(tri >= len(verts)):
                continue
            a, b, c = (int(v) for v in tri)
            pa, pb, pc = verts[a, :3], verts[b, :3], verts[c, :3]
            area = 0.5 * float(np.linalg.norm(np.cross(pb - pa, pc - pa)))
            if area <= 1e-16:
                continue
            share = area / 3.0
            for local_idx in (a, b, c):
                weights[int(node_ids_arr[local_idx])] = (
                    weights.get(int(node_ids_arr[local_idx]), 0.0) + share
                )
    return weights


def _consistent_surface_force_weights(mesh, node_ids, geometries=None):
    """Integrate constant traction over selected material boundary triangles.

    Integrate the six shape functions on the actual curved surface. Flat
    quadratic triangles recover zero corner weights and A/3 at the midpoints.
    """
    if not callable(getattr(mesh, 'boundary_facets', None)):
        return {}
    facets = mesh.boundary_facets()
    from .selection import cad_facets_matching_geometries
    owned=cad_facets_matching_geometries(mesh,geometries)
    if owned is not None:
        facets=np.intersect1d(facets,owned)
    selected = np.zeros(mesh.p.shape[1], dtype=bool)
    selected[np.asarray(node_ids, dtype=int)-1] = True
    corners = mesh.facets[:, facets]
    mask = np.all(selected[corners], axis=0)
    quadratic = tet10_connectivity(mesh) is not None
    if quadratic:
        try:
            mids = mesh.dofs.edge_dofs[0, mesh.f2e[:, facets]]
        except (AttributeError, IndexError):
            return {}
        mask &= np.all(selected[mids], axis=0)
    if not np.any(mask):
        return {}
    corners = corners[:, mask]
    from .tet10_geometry import triangle_quadrature

    nodes = np.vstack((corners, mids[:, mask])) if quadratic else corners
    shape_values, vectors = triangle_quadrature(mesh.p.T[nodes.T])
    areas = np.linalg.norm(vectors, axis=2)
    local = areas @ shape_values
    local[np.abs(local) < 1e-14 * areas.sum(axis=1, keepdims=True)] = 0.
    values = np.zeros(mesh.p.shape[1])
    np.add.at(values, nodes.T, local)
    return {int(node): float(values[node]) for node in np.flatnonzero(values)}


def surface_node_normals(mesh, node_ids, geometries=None) -> dict[int, np.ndarray]:
    """Outward unit normal at each selected node of a solid's boundary.

    Every boundary facet whose nodes are all selected adds its area vector,
    turned away from its element, to its corner (and midside) nodes; the sum
    at a node is the area-weighted normal there. This follows a curved face,
    where one plane normal would not. Keys are 0-based node indices.
    """
    if not callable(getattr(mesh, "boundary_facets", None)):
        return {}
    facets = np.asarray(mesh.boundary_facets(), dtype=int)
    from .selection import cad_facets_matching_geometries

    owned = cad_facets_matching_geometries(mesh, geometries)
    if owned is not None:
        facets = np.intersect1d(facets, owned)
    if facets.size == 0:
        return {}
    points = np.asarray(mesh.p, dtype=float)
    selected = np.zeros(points.shape[1], dtype=bool)
    selected[np.asarray(node_ids, dtype=int) - 1] = True
    corners = np.asarray(mesh.facets, dtype=int)[:, facets]
    mask = np.all(selected[corners], axis=0)
    mids = None
    if tet10_connectivity(mesh) is not None:
        try:
            mids = np.asarray(mesh.dofs.edge_dofs[0, mesh.f2e[:, facets]], dtype=int)
        except (AttributeError, IndexError):
            mids = None
        if mids is not None:
            mask &= np.all(selected[mids], axis=0)
    if not np.any(mask):
        return {}
    facets, corners = facets[mask], corners[:, mask]
    xyz = points.T[corners.T]  # (facets, corners, 3)
    if corners.shape[0] == 3:
        area = 0.5 * np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    else:  # a quadrilateral: half the cross product of its diagonals
        area = 0.5 * np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1])
    elements = np.asarray(mesh.f2t, dtype=int)[0, facets]
    n_corner = {3: 4, 4: 8}.get(corners.shape[0], np.asarray(mesh.t).shape[0])
    cells = np.asarray(mesh.t, dtype=int)[:n_corner, elements]
    away = xyz.mean(axis=1) - points.T[cells.T].mean(axis=1)
    area[np.einsum("ij,ij->i", area, away) < 0.0] *= -1.0
    nodes = np.vstack((corners, mids[:, mask])) if mids is not None else corners
    sums = np.zeros((points.shape[1], 3))
    for row in nodes:
        np.add.at(sums, row, area)
    lengths = np.linalg.norm(sums, axis=1)
    return {int(node): sums[node] / lengths[node] for node in np.flatnonzero(lengths > 1e-30)}


_GRAVITY_DIR_MAP: dict[str, tuple[float, float, float]] = {
    "-X": (-1.0, 0.0, 0.0),
    "+X": (1.0, 0.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Z": (0.0, 0.0, -1.0),
    "+Z": (0.0, 0.0, 1.0),
}


def _orthonormal_basis_from_normal(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit vectors ``(e1, e2)`` with ``e1`` parallel to ``normal``."""
    e1 = np.asarray(normal, dtype=float).reshape(3)
    norm = float(np.linalg.norm(e1))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise SolverBackendError("Cannot build a local frame from a zero normal vector.")
    e1 = e1 / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e2 = ref - float(np.dot(ref, e1)) * e1
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def _planar_face_normal(geoms: list[Any], label: str, support: str = "Roller / Frictionless") -> np.ndarray:
    """Return shared unit normal of planar CAD face(s)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    normals: list[np.ndarray] = []
    for geom in geoms:
        wrapped = getattr(geom, "wrapped", None)
        if wrapped is None or getattr(geom, "ShapeType", lambda: None)() != "Face":
            raise SolverBackendError(
                f"{label}: {support} support requires planar CAD face selection(s)."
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
                f"{label}: selected faces are not parallel. Create separate "
                "Roller / Frictionless supports for faces with different orientations."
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
                f"{label}: Cylindrical support requires cylindrical CAD face selection(s)."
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
                f"{label}: selected cylindrical faces are not coaxial. Create separate "
                "Cylindrical supports for each hole or shaft."
            )
        perp = float(np.linalg.norm(np.cross(origin - ref_origin, ref_dir)))
        if perp > 1e-2:
            raise SolverBackendError(
                f"{label}: selected cylindrical faces do not share the same axis. "
                "Create separate Cylindrical supports for each hole or shaft."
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
        e1, e2 = _orthonormal_basis_from_normal(normal)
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
    if is_elastic_support(constraint):
        raise SolverBackendError(f"{label}: Elastic Support works in single-part studies.")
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
            raise SolverBackendError(f"{label} needs two orthonormal Cartesian directions.")
        return fixed_dofs, ("R", axes.reshape(-1))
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
        fallback_e1, _ = _orthonormal_basis_from_normal(ez)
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


def _resolve_constraint_dofs_and_transform(
    constraint: dict[str, Any],
    geoms: list[Any],
    set_name: str,
    label: str,
) -> tuple[list[int], list[str], bool]:
    """Return ``(local_dofs_0based, transform_lines, uses_transform)``."""
    fixed_dofs, spec = constraint_transform_spec(constraint, geoms, label)
    if spec is None:
        return fixed_dofs, [], False
    kind, data = spec
    values = ", ".join(f"{float(v):.12g}" for v in data)
    return fixed_dofs, [f"*TRANSFORM, NSET={set_name}, TYPE={kind}", values], True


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
            raise SolverBackendError(f"{label}: Elastic Support needs CAD faces.")
        kinds.add(BRepAdaptor_Surface(wrapped).GetType())
    if kinds == {GeomAbs_Plane}:
        return "plane", _planar_face_normal(geoms, label), np.zeros(3)
    if kinds == {GeomAbs_Cylinder}:
        origin, axis = _cylindrical_face_axis(geoms, label)
        return "cylinder", origin, axis
    raise SolverBackendError(
        f"{label}: Elastic Support needs flat faces that face the same way, or coaxial "
        "cylindrical faces. Split other faces into separate supports."
    )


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
    weights = (
        _consistent_surface_force_weights(mesh, node_ids_1based, geoms)
        or _surface_area_weights_from_mesh_selection(geoms)
    )
    valid = set(int(v) for v in (np.asarray(node_ids_1based) - 1).tolist())
    weights = {int(n): float(a) for n, a in weights.items() if int(n) in valid}
    total_area = float(sum(weights.values()))
    positive = {n: max(a, 0.0) for n, a in weights.items()}
    positive_sum = float(sum(positive.values()))
    if total_area <= 1e-16 or positive_sum <= 1e-16:
        raise SolverBackendError(f"{label}: the selected faces have no area on the mesh.")
    nodes0 = np.array(sorted(n for n, a in positive.items() if a > 0.0), dtype=int)
    # Quadratic faces give corner nodes no (or a slightly negative) share;
    # clipping keeps every spring positive and the rescale keeps the area.
    node_stiffness = np.array([positive[n] for n in nodes0]) * (stiffness * total_area / positive_sum)
    coords = np.asarray(mesh.p, dtype=float).T[nodes0]
    if kind == "plane":
        normals = np.repeat(first[None, :], nodes0.size, axis=0)
        e1, e2 = _orthonormal_basis_from_normal(first)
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
            "transform": transform, "area": total_area}


def elastic_support_deck_lines(
    springs: dict[str, Any],
    set_name: str,
    idx: int,
    element_start: int,
) -> list[str]:
    """``*ORIENTATION`` and SPRING1 records of one elastic support.

    A SPRING1 element ignores ``*TRANSFORM``; its DOF is read in the system
    its ``*SPRING`` card names with ORIENTATION. Springs of equal stiffness
    share an element set, so a regular face mesh needs only a few cards.
    """
    kind, data = springs["transform"]
    orientation = f"OR_SPR_{idx}"
    system = "RECTANGULAR" if kind == "R" else "CYLINDRICAL"
    lines = [
        f"*ORIENTATION, NAME={orientation}, SYSTEM={system}",
        ", ".join(f"{v:.12g}" for v in data),
    ]
    groups: dict[str, list[int]] = {}
    for node0, k in zip(springs["nodes0"], springs["stiffness"]):
        groups.setdefault(f"{k:.6g}", []).append(int(node0) + 1)
    element = int(element_start)
    for group_index, (k_text, nodes) in enumerate(groups.items(), start=1):
        elset = f"SPR_{idx}_{group_index}"
        lines.append(f"*ELEMENT, TYPE=SPRING1, ELSET={elset}")
        for node in nodes:
            lines.append(f"{element}, {node}")
            element += 1
        # Local DOF 1 is the face normal, or the radius of a cylinder.
        lines.extend([f"*SPRING, ELSET={elset}, ORIENTATION={orientation}", "1", k_text])
    return lines


def elastic_support_reaction(
    springs: dict[str, Any],
    displacement: np.ndarray,
    coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(n_points, 3)`` forces the springs put on the part, and their nodes."""
    nodes0 = springs["nodes0"]
    normals = springs["normals"]
    stretch = np.einsum("ij,ij->i", np.asarray(displacement)[nodes0], normals)
    forces = np.zeros((coords.shape[0], 3), dtype=float)
    forces[nodes0] = -(springs["stiffness"] * stretch)[:, None] * normals
    return forces, nodes0


def rotational_nodal_loads(
    mesh: Any,
    load: dict[str, Any],
    rho: float,
    coords: np.ndarray | None = None,
) -> np.ndarray:
    """Centrifugal nodal forces ``m_i * omega^2 * r_perp`` of a spinning part."""
    omega = nonnegative_float(load.get("omega", 0.0), label="Rotational speed")
    axis = np.asarray(load.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-30)
    origin = np.asarray(load.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    quadratic = tet10_connectivity(mesh) is not None
    points, cells = mesh_to_tet10(mesh, []) if quadratic else mesh_to_tet4(mesh, [])
    from .tet10_geometry import tet_nodal_volume_weights

    nodal_mass = tet_nodal_volume_weights(points, cells) * float(rho)
    xyz = np.asarray(mesh.p, dtype=float).T if coords is None else np.asarray(coords, dtype=float)
    radial = xyz - origin[None, :]
    radial -= (radial @ axis)[:, None] * axis[None, :]
    return nodal_mass[:, None] * omega**2 * radial


def centrif_dload_line(elset: str, load: dict[str, Any]) -> str:
    omega = nonnegative_float(load.get("omega", 0.0), label="Rotational speed")
    axis = np.asarray(load.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-30)
    origin = np.asarray(load.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    values = [omega**2, *origin, *axis]
    return f"{elset}, CENTRIF, " + ", ".join(f"{v:.12g}" for v in values)


def _moment_load_nodal_vectors(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    moment: np.ndarray,
    idx: int,
    warnings: list[str] | None = None,
) -> dict[int, np.ndarray]:
    """Distribute a static moment ``M`` (N*mm) over selected nodes with zero net force.

    Uses area-weighted linear traction ``f_i = w_i * (omega x r_i)`` around the
    area centroid ``r_c`` with ``J @ omega = M``, where ``J`` is the geometric
    inertia tensor of the tributary nodal area weights. This yields exact net
    force ``sum(f_i) = 0`` and exact net moment ``sum(r_i x f_i) = M`` without
    artificial rigid stiffening.
    """
    m_vec = np.asarray(moment, dtype=float).reshape(3)
    m_mag = float(np.linalg.norm(m_vec))
    if m_mag <= 1e-12:
        raise SolverBackendError(f"Moment load {idx} magnitude is zero.")
    area_weights = (
        _consistent_surface_force_weights(mesh, node_ids_1based, geoms)
        or _surface_area_weights_from_mesh_selection(geoms)
    )
    valid_nodes = set(int(v) for v in (node_ids_1based - 1).tolist())
    # Use positive magnitude weights so centroid and inertia matrix remain SPD on curved Tri6.
    pos_weights = {
        node: abs(float(area))
        for node, area in area_weights.items()
        if node in valid_nodes and abs(float(area)) > 1e-16
    }
    if not pos_weights:
        pos_weights = {int(nid) - 1: 1.0 for nid in node_ids_1based}
    nodes0 = np.array(sorted(pos_weights.keys()), dtype=int)
    weights = np.array([pos_weights[n] for n in nodes0], dtype=float)
    w_sum = float(weights.sum())
    if nodes0.size < 3 or w_sum <= 1e-16:
        raise SolverBackendError(
            f"Moment load {idx} requires at least three non-collinear mesh nodes (select a CAD face)."
        )
    coords = np.asarray(mesh.p, dtype=float).T[nodes0]
    centroid = (weights[:, None] * coords).sum(axis=0) / w_sum
    r = coords - centroid[None, :]
    r_sq = np.einsum("ij,ij->i", r, r)
    inertia = np.eye(3) * float(np.sum(weights * r_sq)) - (r * weights[:, None]).T @ r
    eigvals = np.linalg.eigvalsh(inertia)
    max_eig = float(np.max(eigvals))
    if max_eig <= 1e-16 or float(np.min(eigvals)) <= 1e-10 * max_eig:
        raise SolverBackendError(
            f"Moment load {idx}: selected nodes are degenerate or collinear; "
            "apply moments to a planar or cylindrical face."
        )
    omega = np.linalg.solve(inertia, m_vec)
    nodal_f = weights[:, None] * np.cross(omega[None, :], r)
    tol = 1e-14 * float(np.max(np.abs(nodal_f)))
    nodal_f[np.abs(nodal_f) < tol] = 0.0
    if warnings is not None:
        warnings.append(
            f"Moment load {idx} distributed statically over {len(nodes0)} nodes "
            f"about centroid ({centroid[0]:.3g}, {centroid[1]:.3g}, {centroid[2]:.3g}) mm."
        )
    return {
        int(nid0): nodal_f[k].copy()
        for k, nid0 in enumerate(nodes0)
        if np.any(nodal_f[k] != 0.0)
    }


def _area_centroid(mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any]) -> np.ndarray:
    """Area-weighted centroid of the selected surface nodes."""
    weights = (
        _consistent_surface_force_weights(mesh, node_ids_1based, geoms)
        or _surface_area_weights_from_mesh_selection(geoms)
    )
    valid = set(int(v) for v in (np.asarray(node_ids_1based) - 1).tolist())
    pairs = [(int(n), abs(float(a))) for n, a in weights.items() if int(n) in valid and abs(float(a)) > 1e-16]
    coords = np.asarray(mesh.p, dtype=float).T
    if not pairs:
        return coords[np.asarray(node_ids_1based, dtype=int) - 1].mean(axis=0)
    nodes = np.array([n for n, _ in pairs], dtype=int)
    w = np.array([a for _, a in pairs], dtype=float)
    return (w[:, None] * coords[nodes]).sum(axis=0) / float(w.sum())


def _aggregate_cload_lines(cload_totals: dict[tuple[int, int], float]) -> list[str]:
    """Emit sorted, deduplicated ``*CLOAD`` records."""
    lines: list[str] = []
    for (node_id_1based, dof_1based), value in sorted(cload_totals.items()):
        if abs(value) > 1e-16:
            lines.append(f"{node_id_1based}, {dof_1based}, {value:.12g}")
    return lines


def _add_cload_map(
    cload_totals: dict[tuple[int, int], float],
    nodal_map: dict[int, np.ndarray],
    node_offset: int = 0,
) -> None:
    for nid0, vec in nodal_map.items():
        node_1based = int(nid0) + int(node_offset) + 1
        for dof_1based, val in enumerate(vec, start=1):
            fval = float(val)
            if abs(fval) > 1e-16:
                key = (node_1based, dof_1based)
                cload_totals[key] = cload_totals.get(key, 0.0) + fval


def _force_load_nodal_vectors(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    force: np.ndarray,
) -> tuple[dict[int, np.ndarray], bool]:
    """Return 0-based ``{node: [fx, fy, fz]}`` and whether tributary areas were used.

    A face selection is integrated with the element shape functions (the
    consistent load vector). Only when that is not possible does the force
    fall back to tributary nodal areas, which the flag reports.
    """
    consistent = _consistent_surface_force_weights(mesh, node_ids_1based, geoms)
    area_weights = consistent or _surface_area_weights_from_mesh_selection(geoms)
    valid_nodes = set(int(v) for v in (node_ids_1based - 1).tolist())
    area_weights = {node: area for node, area in area_weights.items() if node in valid_nodes}
    if area_weights:
        total_area = float(sum(area_weights.values()))
        if total_area > 1e-16:
            return (
                {
                    node_idx0: force * (float(area) / total_area)
                    for node_idx0, area in sorted(area_weights.items())
                },
                not consistent,
            )
    share = force / max(len(node_ids_1based), 1)
    return {int(nid) - 1: share.copy() for nid in node_ids_1based}, False


def _bearing_load_nodal_vectors(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    force: np.ndarray,
    idx: int,
    warnings: list[str] | None = None,
) -> dict[int, np.ndarray]:
    """Consistent radial cosine bearing traction ``p(theta) = p_max cos(theta) n_in``.

    On a cylindrical bore the normal pressure transmits the target resultant
    along ``force`` while preserving the radial transverse splitting forces
    (``+/- F / pi`` on the two loaded quadrants) that tension a lug.
    """
    force_mag = float(np.linalg.norm(force))
    if force_mag <= 1e-12:
        raise SolverBackendError(f"Bearing load {idx} force vector magnitude is zero.")
    force_hat = force / force_mag
    faces = tet_face_sets_for_geometries(mesh, geoms) if geoms else []
    if not faces:
        if geoms:
            raise SolverBackendError(
                f"Bearing load {idx}: no external mesh faces matched the selected geometry."
            )
        share = force / max(len(node_ids_1based), 1)
        if warnings is not None:
            warnings.append(
                f"Bearing load {idx} has no oriented boundary face geometry; "
                f"distributed uniformly across {len(node_ids_1based)} selected mesh nodes."
            )
        return {int(nid) - 1: share.copy() for nid in node_ids_1based}

    from .tet10_geometry import inward_face_quadrature

    nodes, shape_values, vectors = inward_face_quadrature(mesh, faces)
    areas = np.linalg.norm(vectors, axis=2)
    normals_in = np.divide(
        vectors,
        np.maximum(areas[..., None], 1e-30),
    )
    cos_theta = np.maximum(normals_in @ force_hat, 0.0)
    cos_theta = np.where(cos_theta > 1e-6, cos_theta, 0.0)
    # Normal traction vector weighted by quadrature area: cos(theta) * (n_in * dA).
    traction_vec = cos_theta[..., None] * vectors
    total_area = float(np.sum(areas))
    proj_total = float(np.sum(traction_vec @ force_hat))
    if proj_total <= max(1e-16, 1e-4 * total_area):
        raise SolverBackendError(
            f"Bearing load {idx}: force vector has no compressive component against "
            "the selected boundary face(s). Reverse the force direction or select the "
            "loaded bore surface."
        )
    scale = force_mag / proj_total
    local_f = np.einsum("eqd,qa->ead", traction_vec, shape_values) * scale
    n_points = int(mesh.p.shape[1])
    nodal_f = np.zeros((n_points, 3), dtype=float)
    np.add.at(nodal_f, nodes, local_f)

    # Scalar weight for eliminating tiny mesh-asymmetry transverse resultant drift.
    local_w = (cos_theta * areas) @ shape_values
    nodal_w = np.zeros(n_points, dtype=float)
    np.add.at(nodal_w, nodes, local_w)
    active = np.flatnonzero(np.abs(nodal_w) > 1e-14 * max(float(np.abs(nodal_w).max()), 1e-30))
    residual_perp = nodal_f.sum(axis=0) - force
    residual_mag = float(np.linalg.norm(residual_perp))
    if active.size and residual_mag > 1e-14 * force_mag:
        total_w = float(nodal_w[active].sum())
        if abs(total_w) > 1e-16:
            nodal_f[active] -= residual_perp[None, :] * (nodal_w[active, None] / total_w)
        if warnings is not None and residual_mag > 0.05 * force_mag:
            warnings.append(
                f"Bearing load {idx}: selected surface is asymmetric relative to the "
                f"load direction ({residual_mag / force_mag * 100:.1f}% transverse normal "
                "imbalance); applied a balancing correction to match the target resultant."
            )

    tol = 1e-14 * force_mag
    nodal_f[np.abs(nodal_f) < tol] = 0.0
    loaded = np.flatnonzero(np.any(nodal_f != 0.0, axis=1))
    if warnings is not None:
        warnings.append(
            f"Bearing load {idx} applied as radial cosine compressive contact "
            f"distribution over {len(loaded)} loaded nodes "
            "(zero tension on back half)."
        )
    return {int(nid0): nodal_f[nid0].copy() for nid0 in loaded}


def _equivalent_nodal_loads(
    mesh: Any,
    loads: list[dict] | None,
    material: dict | None,
    *,
    deformed_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the consistent ``(n_points, 3)`` external nodal force array.

    When ``deformed_coords`` (shape ``(n_points, 3)``) is supplied for a
    geometric-nonlinear (``NLGEOM``) solve, follower-load pressures are
    integrated on the deformed surface geometry to match CalculiX.
    """
    n_points = int(np.asarray(mesh.p).shape[1])
    total = np.zeros((n_points, 3), dtype=float)
    if not loads:
        return total
    quadratic = tet10_connectivity(mesh) is not None
    points_cells: tuple[np.ndarray, np.ndarray] | None = None
    for idx, load in enumerate(loads, start=1):
        if not isinstance(load, dict):
            raise SolverBackendError(f"Load {idx} must be a dictionary.")
        ltype = str(load.get("type", "force") or "force").strip().lower()
        if ltype == "force":
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = nodes_matching_condition(mesh, condition, None, label=f"Force load {idx}") + 1
            else:
                continue
            if node_ids.size == 0:
                continue
            vector = load.get("vector")
            if vector is None:
                vector = [load.get(f"force_{axis}", 0.0) for axis in "xyz"]
            force = load_vector({"vector": vector})
            nodal_map, _ = _force_load_nodal_vectors(mesh, node_ids, geoms, force)
            for nid0, vec in nodal_map.items():
                total[nid0] += vec
        elif ltype in ("bearing_load", "bearing"):
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = nodes_matching_condition(mesh, condition, None, label=f"Bearing load {idx}") + 1
            else:
                continue
            if node_ids.size == 0:
                continue
            vector = load.get("vector")
            if vector is None:
                vector = [load.get(f"force_{axis}", 0.0) for axis in "xyz"]
            force = load_vector({"vector": vector})
            nodal_map = _bearing_load_nodal_vectors(mesh, node_ids, geoms, force, idx, warnings=None)
            for nid0, vec in nodal_map.items():
                total[nid0] += vec
        elif ltype == "moment":
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = nodes_matching_condition(mesh, condition, None, label=f"Moment load {idx}") + 1
            else:
                continue
            if node_ids.size == 0:
                continue
            vector = load.get("vector")
            if vector is None:
                vector = [load.get(f"moment_{axis}", 0.0) for axis in "xyz"]
            moment = load_vector({"vector": vector})
            nodal_map = _moment_load_nodal_vectors(mesh, node_ids, geoms, moment, idx, warnings=None)
            for nid0, vec in nodal_map.items():
                total[nid0] += vec
        elif ltype == "gravity":
            mat = material or {}
            rho = positive_float(mat.get("rho", mat.get("density", 7.85e-9)), label="Material density")
            accel = nonnegative_float(load.get("accel", 9810.0), label="Gravity acceleration")
            direction = str(load.get("direction", "-Y") or "-Y").strip().upper()
            if direction not in _GRAVITY_DIR_MAP:
                raise SolverBackendError(f"Unsupported gravity direction: {direction!r}.")
            if points_cells is None:
                points_cells = mesh_to_tet10(mesh, []) if quadratic else mesh_to_tet4(mesh, [])
            from .tet10_geometry import tet_nodal_volume_weights

            nodal_vol = tet_nodal_volume_weights(*points_cells)
            accel_vec = accel * np.asarray(_GRAVITY_DIR_MAP[direction], dtype=float)
            total += (nodal_vol * rho)[:, None] * accel_vec[None, :]
        elif ltype == "rotational_velocity":
            mat = material or {}
            rho = positive_float(mat.get("rho", mat.get("density", 7.85e-9)), label="Material density")
            total += rotational_nodal_loads(mesh, load, rho, coords=deformed_coords)
        elif ltype == "pressure":
            pressure_val = finite_float(
                load.get("pressure", load.get("magnitude", 0.0)),
                label=f"Pressure load {idx} magnitude",
            )
            if abs(pressure_val) <= 1e-12:
                continue
            geoms = dict_geometries(load)
            faces = tet_face_sets_for_geometries(mesh, geoms) if geoms else []
            if not faces:
                raise SolverBackendError(
                    f"Pressure load {idx} has no matched external mesh faces."
                )
            if getattr(mesh, "cell_blocks", None):
                from .selection import external_solid_face_data

                pts = (
                    np.asarray(deformed_coords, dtype=float)
                    if deformed_coords is not None
                    else np.asarray(mesh.p, dtype=float).T
                )
                face_lookup = {
                    (eid, fid): nodes
                    for nodes, eid, fid in external_solid_face_data(mesh.cell_blocks)
                }
                # Compute inward normal via element centroid for consistent sign
                elem_centroids: dict[int, np.ndarray] = {}
                eid_cur = 1
                for _ct, blk in mesh.cell_blocks:
                    blk_arr = np.asarray(blk, dtype=int)
                    for row in blk_arr:
                        elem_centroids[eid_cur] = pts[row].mean(axis=0)
                        eid_cur += 1
                for eid, fid in faces:
                    fnodes = face_lookup.get((eid, fid))
                    if not fnodes or len(fnodes) < 3:
                        continue
                    fpts = pts[list(fnodes)]
                    fc = fpts.mean(axis=0)
                    ec = elem_centroids.get(eid, fc)
                    tris = [(0, 1, 2)] if len(fnodes) == 3 else [(0, 1, 2), (0, 2, 3)]
                    for a, b, c in tris:
                        cross = np.cross(fpts[b] - fpts[a], fpts[c] - fpts[a])
                        area_vec = 0.5 * cross
                        if float(np.dot(area_vec, ec - fc)) < 0.0:
                            area_vec = -area_vec
                        f_tri = (pressure_val / 3.0) * area_vec
                        total[fnodes[a]] += f_tri
                        total[fnodes[b]] += f_tri
                        total[fnodes[c]] += f_tri
            else:
                from .tet10_geometry import inward_face_quadrature

                nodes, shape_values, vectors = inward_face_quadrature(
                    mesh, faces, points_override=deformed_coords
                )
                local = np.einsum("eqd,qa->ead", vectors, shape_values) * pressure_val
                np.add.at(total, nodes, local)
        elif ltype in ("hydrostatic_pressure", "variable_pressure", "mapped_pressure"):
            from .calculix_loads import (
                evaluate_spatial_expression,
                hydrostatic_face_pressures,
                load_mapped_csv,
                map_csv_field_to_points,
            )

            geoms = dict_geometries(load)
            faces = tet_face_sets_for_geometries(mesh, geoms) if geoms else []
            if not faces:
                continue
            centroids = _face_centroids_for_pairs(mesh, faces)
            sign = float(load.get("sign", 1.0) or 1.0)
            if ltype == "hydrostatic_pressure":
                gvec = np.asarray(load.get("gravity_dir", (0.0, -1.0, 0.0)), dtype=float)
                g_acc = float(load.get("gravity_accel", 9810.0))
                p_vals = hydrostatic_face_pressures(
                    centroids,
                    fluid_density=float(load.get("fluid_density", 1e-9)),
                    gravity_vector=tuple((gvec * g_acc).tolist()),
                    free_surface_point=tuple(load.get("zero_level", (0.0, 0.0, 0.0))),
                ) * sign
            elif ltype == "variable_pressure":
                p_vals = evaluate_spatial_expression(str(load.get("expression", "0.0")), centroids) * sign
            else:
                src_pts = load.get("source_points")
                src_vals = load.get("source_values")
                if src_pts is None or src_vals is None:
                    src_pts, src_vals = load_mapped_csv(str(load.get("csv_path") or ""))
                p_vals = map_csv_field_to_points(
                    np.asarray(src_pts, dtype=float),
                    np.asarray(src_vals, dtype=float),
                    centroids,
                    power=float(load.get("power", 2.0)),
                ) * sign
            if not getattr(mesh, "cell_blocks", None):
                from .tet10_geometry import inward_face_quadrature

                nodes, shape_values, vectors = inward_face_quadrature(
                    mesh, faces, points_override=deformed_coords
                )
                local = np.einsum("eqd,qa->ead", vectors, shape_values) * p_vals[:, None, None]
                np.add.at(total, nodes, local)
        elif ltype == "body_force":
            vec = np.asarray(load.get("vector") or [0.0, 0.0, 0.0], dtype=float).reshape(3)
            if not getattr(mesh, "cell_blocks", None):
                if points_cells is None:
                    points_cells = mesh_to_tet10(mesh, []) if quadratic else mesh_to_tet4(mesh, [])
                from .tet10_geometry import tet_nodal_volume_weights

                nodal_vol = tet_nodal_volume_weights(*points_cells)
                total += nodal_vol[:, None] * vec[None, :]
    return total


def _check_mesh_connectivity(
    mesh: Any,
    supported_nodes_1based: set[int],
    warnings: list[str],
) -> None:
    """Reject static single-part meshes that leave a disconnected body unsupported."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n_points = int(np.asarray(mesh.p).shape[1])
    if n_points == 0:
        return

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    active_roots: list[np.ndarray] = []

    cell_blocks = getattr(mesh, "cell_blocks", None)
    if cell_blocks:
        for _ctype, block_conn in cell_blocks:
            arr = np.asarray(block_conn, dtype=int)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
                continue
            k = arr.shape[1]
            r = np.repeat(arr[:, 0], k - 1)
            c = arr[:, 1:].reshape(-1)
            row_parts.append(r)
            col_parts.append(c)
            active_roots.append(arr[:, 0])
    else:
        conn = tet10_connectivity(mesh)
        if conn is None:
            raw_t = getattr(mesh, "t", None)
            if raw_t is None:
                return
            conn = np.asarray(raw_t, dtype=int)
        else:
            conn = np.asarray(conn, dtype=int)
        if conn.ndim != 2 or conn.shape[0] < 3 or conn.shape[1] == 0:
            return
        k = conn.shape[0]
        row_parts.append(np.tile(conn[0], k - 1))
        col_parts.append(conn[1:].reshape(-1))
        active_roots.append(conn[0])

    if not row_parts:
        return
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    edge_rows = np.concatenate((rows, cols))
    edge_cols = np.concatenate((cols, rows))
    adj = csr_matrix(
        (np.ones(edge_rows.size, dtype=np.int8), (edge_rows, edge_cols)),
        shape=(n_points, n_points),
    )
    _n_comp, labels = connected_components(adj, directed=False)
    body_labels = np.unique(labels[np.concatenate(active_roots)])
    if body_labels.size <= 1:
        return
    supported_0 = np.fromiter(
        (node_id - 1 for node_id in supported_nodes_1based if 1 <= node_id <= n_points),
        dtype=int,
    )
    supported_bodies = set(labels[supported_0].tolist()) if supported_0.size else set()
    unsupported = sum(1 for cid in body_labels.tolist() if cid not in supported_bodies)
    if unsupported > 0:
        raise SolverBackendError(
            f"The part mesh contains {int(body_labels.size)} disconnected solid bodies, "
            f"and {unsupported} of them have no support or connection to a supported body. "
            "Join touching bodies in CAD, import them as separate parts so assembly "
            "interfaces can bond or contact them, or add supports to every body."
        )
    warnings.append(
        f"The part mesh contains {int(body_labels.size)} disconnected solid bodies; "
        "each body is independently supported."
    )


def _el_file_outputs(analysis_type: str) -> str:
    # ERR: CalculiX's estimate of the stress discretisation error in percent,
    # the basis of a mesh-convergence check.
    return "S, E, PEEQ, ENER, ERR" if analysis_type == "Nonlinear (Plastic)" else "S, E, ENER, ERR"


def _face_centroids_for_pairs(mesh: Any, faces: list[tuple[int, int]]) -> np.ndarray:
    """Return ``(len(faces), 3)`` centroids for 1-based ``(elem_id, face_id)`` pairs."""
    pts = np.asarray(mesh.p, dtype=float).T
    cell_blocks = getattr(mesh, "cell_blocks", None)
    if cell_blocks:
        from .selection import external_solid_face_data

        lookup = {
            (eid, fid): nodes
            for nodes, eid, fid in external_solid_face_data(cell_blocks)
        }
        out = np.zeros((len(faces), 3), dtype=float)
        for i, pair in enumerate(faces):
            fnodes = lookup.get(pair)
            if fnodes:
                out[i] = pts[list(fnodes)].mean(axis=0)
        return out
    from .selection import TET_FACE_CORNERS

    _, cells = mesh_to_tet4(mesh, [])
    out = np.zeros((len(faces), 3), dtype=float)
    for i, (eid, fid) in enumerate(faces):
        corners = cells[int(eid) - 1, TET_FACE_CORNERS[int(fid) - 1]]
        out[i] = pts[corners].mean(axis=0)
    return out


def _build_sets_and_step(
    mesh: Any,
    constraints: list[dict],
    loads: list[dict],
    warnings: list[str],
    analysis_type: str = "Linear",
    step_controls: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Build CalculiX node sets, surface sets, and step records."""
    model_lines: list[str] = []
    step_lines: list[str] = _step_header(analysis_type, step_controls=step_controls)

    boundary_lines: list[str] = []
    transformed_nodes: set[int] = set()
    node_transforms: dict[int, np.ndarray] = {}
    constrained_nodes: set[int] = set()
    supported_nodes: set[int] = set()
    mesh_coords = np.asarray(mesh.p, dtype=float).T
    n_points = int(mesh_coords.shape[0])
    next_element = int(np.asarray(mesh.t).shape[1]) + 1
    next_node = n_points + 1
    spring_count = 0
    for idx, constraint in enumerate(constraints, start=1):
        geoms = dict_geometries(constraint)
        condition = str(constraint.get("condition", "") or "").strip()
        stype_low = str(constraint.get("support_type") or constraint.get("type") or "").strip().lower()
        if stype_low in ("compression-only", "compression_only"):
            if not geoms:
                raise SolverBackendError(f"Constraint {idx}: Compression-Only support needs CAD faces.")
            node_ids = nodes_matching_geometries(mesh, geoms) + 1
            if len(node_ids) == 0:
                raise SolverBackendError(f"Constraint {idx} did not match any mesh nodes.")
            from .calculix_elements import emit_gap_elements

            # CalculiX GAPUNI (nodes: surf_n, back_n) closes under compression when n points
            # OUTWARD from the solid body toward the backing bed (verified on CalculiX 2.23).
            # Each node takes its own outward normal, so curved faces work too.
            normals_by_node = surface_node_normals(mesh, node_ids, geoms)
            if normals_by_node:
                node_ids = np.array([n for n in node_ids if int(n) - 1 in normals_by_node], dtype=int)
                normals_arr = np.array([normals_by_node[int(n) - 1] for n in node_ids])
            else:
                normal = _planar_face_normal(geoms, f"Constraint {idx}", support="Compression-only")
                centroid_face = mesh_coords[node_ids - 1].mean(axis=0)
                centroid_body = mesh_coords.mean(axis=0)
                if float(np.dot(normal, centroid_face - centroid_body)) < 0.0:
                    normal = -normal
                normals_arr = np.repeat(normal[None, :], len(node_ids), axis=0)
            gap_lines, gap_bcs, next_element, next_node = emit_gap_elements(
                node_ids.tolist(),
                normals_arr,
                elset=f"GAP_{idx}",
                element_start=next_element,
                node_start=next_node,
                clearance=float(constraint.get("gap_clearance", 0.0) or 0.0),
                spring_stiffness=float(constraint.get("gap_spring_stiffness", 1e7) or 1e7),
                coords=mesh_coords[np.asarray(node_ids, dtype=int) - 1],
            )
            model_lines.extend(gap_lines)
            boundary_lines.extend(gap_bcs)
            spring_count += len(node_ids)
            supported_nodes.update(int(n) for n in node_ids)
            continue
        if is_elastic_support(constraint):
            if not geoms:
                raise SolverBackendError(f"Constraint {idx}: Elastic Support needs CAD faces.")
            node_ids = nodes_matching_geometries(mesh, geoms) + 1
            if len(node_ids) == 0:
                raise SolverBackendError(f"Constraint {idx} did not match any mesh nodes.")
            set_name = f"BC_{idx}"
            ky = float(constraint.get("foundation_stiffness_y", 0.0) or 0.0)
            kz = float(constraint.get("foundation_stiffness_z", 0.0) or 0.0)
            stiff_mode = str(constraint.get("stiffness_mode") or "Per Area")
            if ky > 0.0 or kz > 0.0 or stiff_mode == "Total":
                from .calculix_constraints import emit_three_axis_springs

                kx = float(constraint.get("foundation_stiffness", 100.0))
                w_map = (
                    _consistent_surface_force_weights(mesh, node_ids, geoms)
                    or _surface_area_weights_from_mesh_selection(geoms)
                )
                area_w = np.array([max(float(w_map.get(int(n) - 1, 0.0)), 0.0) for n in node_ids], dtype=float)
                if float(area_w.sum()) <= 1e-16:
                    area_w = None
                s_lines, next_element = emit_three_axis_springs(
                    node_ids,
                    (kx, ky, kz),
                    elset_prefix=f"ELAS_{idx}",
                    element_start=next_element,
                    area_weights=area_w,
                    stiffness_per_area=(stiff_mode == "Per Area"),
                )
                model_lines.extend(s_lines)
                spring_count += len(node_ids)
                supported_nodes.update(int(n) for n in node_ids)
            else:
                springs = elastic_support_springs(mesh, node_ids, geoms, constraint, f"Constraint {idx}")
                model_lines.extend(elastic_support_deck_lines(springs, set_name, idx, next_element))
                next_element += int(springs["nodes0"].size)
                spring_count += int(springs["nodes0"].size)
                supported_nodes.update(int(n) + 1 for n in springs["nodes0"])
            continue
        if geoms:
            node_ids = nodes_matching_geometries(mesh, geoms) + 1
        elif condition:
            node_ids = (
                nodes_matching_condition(
                    mesh, condition, warnings, label=f"Constraint {idx}"
                )
                + 1
            )
        else:
            raise SolverBackendError(
                f"Constraint {idx} has no selected geometry or condition."
            )
        if len(node_ids) == 0:
            raise SolverBackendError(
                f"Constraint {idx} did not match any mesh nodes. Review the "
                "named selection and mesh tolerance before solving."
            )

        set_name = f"BC_{idx}"
        model_lines.append(f"*NSET, NSET={set_name}")
        model_lines.extend(id_lines(node_ids))
        constrained_nodes.update(int(n) for n in node_ids)
        supported_nodes.update(int(n) for n in node_ids)

        fixed_dofs, transform_spec = constraint_transform_spec(
            constraint, geoms, f"Constraint {idx}"
        )
        uses_transform = transform_spec is not None
        if uses_transform:
            overlap = transformed_nodes.intersection(int(n) for n in node_ids)
            if overlap:
                raise SolverBackendError(
                    f"Constraint {idx} shares {len(overlap)} node(s) with another "
                    "local-coordinate support (Roller / Frictionless or Cylindrical). "
                    "CalculiX allows only one local coordinate system (*TRANSFORM) per node."
                )
            transformed_nodes.update(int(n) for n in node_ids)
            kind, data = transform_spec
            values = ", ".join(f"{float(v):.12g}" for v in data)
            model_lines.extend([f"*TRANSFORM, NSET={set_name}, TYPE={kind}", values])
            nodes0 = np.asarray(node_ids, dtype=int) - 1
            bases = node_local_basis_matrices(transform_spec, mesh_coords[nodes0])
            for nid1, basis in zip(node_ids.tolist(), bases):
                node_transforms[int(nid1)] = basis

        disp = constraint.get("displacement", None)
        displacement: np.ndarray | None = None
        if disp is not None:
            try:
                displacement = np.asarray(disp, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise SolverBackendError(
                    f"Constraint {idx} displacement must contain three numbers."
                ) from exc
            if displacement.size != 3 or not np.all(np.isfinite(displacement)):
                raise SolverBackendError(
                    f"Constraint {idx} displacement must contain three finite numbers."
                )
        for dof_idx in fixed_dofs:
            value = 0.0 if displacement is None else float(displacement[dof_idx])
            ccx_dof = dof_idx + 1
            boundary_lines.append(f"{set_name}, {ccx_dof}, {ccx_dof}, {value:.12g}")

    if boundary_lines:
        step_lines.append("*BOUNDARY")
        step_lines.extend(boundary_lines)
    elif not spring_count:
        raise SolverBackendError(
            "No boundary constraints were exported to the CalculiX deck."
        )
    _check_mesh_connectivity(mesh, supported_nodes, warnings)

    cload_totals: dict[tuple[int, int], float] = {}
    dload_lines: list[str] = []
    for idx, load in enumerate(loads, start=1):
        ltype = str(load.get("type", "force") or "force").strip().lower()
        if ltype == "force":
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = (
                    nodes_matching_condition(
                        mesh, condition, warnings, label=f"Force load {idx}"
                    )
                    + 1
                )
            else:
                raise SolverBackendError(
                    f"Force load {idx} has no selected geometry or condition."
                )
            if len(node_ids) == 0:
                raise SolverBackendError(
                    f"Force load {idx} did not match any mesh nodes. Review the "
                    "named selection and mesh tolerance before solving."
                )
            force = load_vector(load)
            nodal_map, used_area = _force_load_nodal_vectors(mesh, node_ids, geoms, force)
            _add_cload_map(cload_totals, nodal_map)
            if used_area:
                warnings.append(
                    f"{load.get('name') or f'Force load {idx}'}: the selected faces could not "
                    "be integrated with the element shape functions; the force is shared by "
                    f"tributary surface area over {len(nodal_map)} mesh nodes."
                )
        elif ltype in ("bearing_load", "bearing"):
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = (
                    nodes_matching_condition(
                        mesh, condition, warnings, label=f"Bearing load {idx}"
                    )
                    + 1
                )
            else:
                raise SolverBackendError(
                    f"Bearing load {idx} has no selected cylindrical geometry or condition."
                )
            if len(node_ids) == 0:
                raise SolverBackendError(
                    f"Bearing load {idx} did not match any mesh nodes. Review the "
                    "named selection and mesh tolerance before solving."
                )
            force = load_vector(load)
            nodal_map = _bearing_load_nodal_vectors(
                mesh, node_ids, geoms, force, idx, warnings=warnings
            )
            _add_cload_map(cload_totals, nodal_map)
        elif ltype == "moment":
            geoms = dict_geometries(load)
            condition = str(load.get("condition", "") or "").strip()
            if geoms:
                node_ids = nodes_matching_geometries(mesh, geoms) + 1
            elif condition:
                node_ids = (
                    nodes_matching_condition(
                        mesh, condition, warnings, label=f"Moment load {idx}"
                    )
                    + 1
                )
            else:
                raise SolverBackendError(
                    f"Moment load {idx} has no selected face geometry or condition."
                )
            if len(node_ids) == 0:
                raise SolverBackendError(
                    f"Moment load {idx} did not match any mesh nodes. Review the "
                    "named selection and mesh tolerance before solving."
                )
            moment = load_vector(load)
            if str(load.get("behavior") or "Deformable") == "Rigid":
                shared = constrained_nodes.intersection(int(n) for n in node_ids)
                if shared or transformed_nodes.intersection(int(n) for n in node_ids):
                    raise SolverBackendError(
                        f"{load.get('name') or f'Moment load {idx}'}: the faces of a rigid moment "
                        "share nodes with a support. Pick faces away from the supports or use "
                        "Deformable behavior."
                    )
                ref_node, rot_node = next_node, next_node + 1
                next_node += 2
                centroid = _area_centroid(mesh, node_ids, geoms)
                set_name = f"RIGID_{idx}"
                model_lines.append(f"*NSET, NSET={set_name}")
                model_lines.extend(id_lines(node_ids))
                model_lines.append("*NODE")
                for node in (ref_node, rot_node):
                    model_lines.append(f"{node}, {centroid[0]:.12g}, {centroid[1]:.12g}, {centroid[2]:.12g}")
                model_lines.append(f"*RIGID BODY, NSET={set_name}, REF NODE={ref_node}, ROT NODE={rot_node}")
                # The rotational node carries the moment as its three translational DOFs.
                for dof, value in enumerate(moment, start=1):
                    if abs(float(value)) > 1e-16:
                        key = (rot_node, dof)
                        cload_totals[key] = cload_totals.get(key, 0.0) + float(value)
                constrained_nodes.update(int(n) for n in node_ids)
                continue
            nodal_map = _moment_load_nodal_vectors(
                mesh, node_ids, geoms, moment, idx, warnings=warnings
            )
            _add_cload_map(cload_totals, nodal_map)
        elif ltype == "rotational_velocity":
            dload_lines.append(centrif_dload_line("EALL", load))
        elif ltype == "gravity":
            direction = str(load.get("direction", "-Y") or "-Y").strip().upper()
            dir_map = {
                "-X": (-1.0, 0.0, 0.0),
                "+X": (1.0, 0.0, 0.0),
                "-Y": (0.0, -1.0, 0.0),
                "+Y": (0.0, 1.0, 0.0),
                "-Z": (0.0, 0.0, -1.0),
                "+Z": (0.0, 0.0, 1.0),
            }
            if direction not in dir_map:
                raise SolverBackendError(
                    f"Unsupported gravity direction: {direction!r}."
                )
            dx, dy, dz = dir_map[direction]
            acceleration = nonnegative_float(
                load.get("accel", 9810.0),
                label="Gravity acceleration",
            )
            dload_lines.append(
                f"EALL, GRAV, {acceleration:.12g}, {dx:.1f}, {dy:.1f}, {dz:.1f}"
            )
        elif ltype == "pressure":
            geoms = dict_geometries(load)
            if not geoms:
                raise SolverBackendError(
                    f"Pressure load {idx} has no selected face geometry."
                )
            faces = tet_face_sets_for_geometries(mesh, geoms)
            if not faces:
                raise SolverBackendError(
                    f"Pressure load {idx}: no external tet faces matched the selected geometry. "
                    "Check that the selected face is a boundary of the mesh."
                )
            set_name = f"PRESS_{idx}"
            model_lines.append(f"*SURFACE, NAME={set_name}, TYPE=ELEMENT")
            for elem_id, face_id in faces:
                model_lines.append(f"{int(elem_id)}, S{int(face_id)}")
            pressure = finite_float(
                load.get("pressure", load.get("magnitude", 0.0)),
                label=f"Pressure load {idx} magnitude",
            )
            dload_lines.append(f"{set_name}, P, {pressure:.12g}")
        elif ltype in ("hydrostatic_pressure", "variable_pressure", "mapped_pressure"):
            from .calculix_loads import (
                emit_per_face_dload_pressures,
                evaluate_spatial_expression,
                hydrostatic_face_pressures,
                load_mapped_csv,
                map_csv_field_to_points,
            )

            geoms = dict_geometries(load)
            if not geoms:
                raise SolverBackendError(f"Load {idx} ({ltype}) has no selected face geometry.")
            faces = tet_face_sets_for_geometries(mesh, geoms)
            if not faces:
                raise SolverBackendError(f"Load {idx} ({ltype}): no external faces matched.")
            centroids = _face_centroids_for_pairs(mesh, faces)
            sign = float(load.get("sign", 1.0) or 1.0)
            if ltype == "hydrostatic_pressure":
                gvec = np.asarray(load.get("gravity_dir", (0.0, -1.0, 0.0)), dtype=float)
                g_acc = float(load.get("gravity_accel", 9810.0))
                p_vals = hydrostatic_face_pressures(
                    centroids,
                    fluid_density=float(load.get("fluid_density", 1e-9)),
                    gravity_vector=tuple((gvec * g_acc).tolist()),
                    free_surface_point=tuple(load.get("zero_level", (0.0, 0.0, 0.0))),
                ) * sign
            elif ltype == "variable_pressure":
                p_vals = evaluate_spatial_expression(str(load.get("expression", "0.0")), centroids) * sign
            else:
                src_pts = load.get("source_points")
                src_vals = load.get("source_values")
                if src_pts is None or src_vals is None:
                    src_pts, src_vals = load_mapped_csv(str(load.get("csv_path") or ""))
                p_vals = map_csv_field_to_points(
                    np.asarray(src_pts, dtype=float),
                    np.asarray(src_vals, dtype=float),
                    centroids,
                    power=float(load.get("power", 2.0)),
                ) * sign
            pf_lines = emit_per_face_dload_pressures(faces, p_vals)
            # Strip *DLOAD header since we append to shared dload_lines
            dload_lines.extend(pf_lines[1:])
        elif ltype == "body_force":
            vec = load.get("vector") or [0.0, 0.0, 0.0]
            for label_c, val_c in zip(("BX", "BY", "BZ"), vec):
                if abs(float(val_c)) > 1e-16:
                    dload_lines.append(f"EALL, {label_c}, {float(val_c):.12g}")
        elif ltype == "body_temperature":
            temp_val = finite_float(load.get("temperature", 100.0), label=f"Body temperature {idx}")
            ref_t = float(load.get("reference_temperature", 20.0))
            geoms = dict_geometries(load)
            if geoms:
                tnodes = nodes_matching_geometries(mesh, geoms) + 1
                tset = f"TLOAD_{idx}"
                model_lines.append(f"*NSET, NSET={tset}")
                model_lines.extend(id_lines(tnodes))
            else:
                tset = "NALL_T"
                model_lines.append(f"*NSET, NSET={tset}, GENERATE")
                model_lines.append(f"1, {n_points}, 1")
            model_lines.extend(["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"{tset}, {ref_t:.12g}"])
            step_lines.extend(["*TEMPERATURE", f"{tset}, {temp_val:.12g}"])
            load["_applied_thermal"] = True
        else:
            warnings.append(f"Unsupported CalculiX load type: {ltype}")

    rotate_cloads_for_transforms(cload_totals, node_transforms)
    cload_lines = _aggregate_cload_lines(cload_totals)
    if cload_lines:
        step_lines.append("*CLOAD")
        step_lines.extend(cload_lines)
    if dload_lines:
        step_lines.append("*DLOAD")
        step_lines.extend(dload_lines)
    has_thermal = any(bool(ld.get("_applied_thermal")) for ld in loads)
    if not cload_lines and not dload_lines and not has_thermal:
        driven = any(
            constraint.get("displacement") is not None
            and any(
                abs(float(constraint["displacement"][dof])) > 1.0e-15
                for dof in constraint.get("fixed_dofs", (0, 1, 2))
            )
            for constraint in constraints
        )
        if not driven:
            raise SolverBackendError(
                "No external loads or non-zero prescribed displacements were "
                "exported to the CalculiX deck."
            )

    step_lines.extend(
        [
            "*NODE FILE",
            "U, RF",
            "*EL FILE",
            _el_file_outputs(analysis_type),
            "*END STEP",
        ]
    )
    return model_lines, step_lines


def _uses_advanced_material(material: dict[str, Any]) -> bool:
    if str(material.get("elasticity_model") or "Isotropic") != "Isotropic":
        return True
    if str(material.get("plastic_hardening") or "Isotropic").upper() != "ISOTROPIC":
        return True
    return any(
        bool(material.get(key))
        for key in (
            "elastic_table",
            "plastic_table",
            "flow_curve",
            "hyperelastic_coeffs",
            "thermal_expansion",
            "expansion_table",
            "thermal_conductivity",
            "conductivity_table",
            "specific_heat",
            "specific_heat_table",
            "density_table",
            "damping_alpha",
            "damping_beta",
            "orientation",
        )
    )


def _material_block(
    material: dict,
    *,
    include_plasticity: bool = False,
    material_name: str = "MAT1",
    element_set: str = "EALL",
    include_solid_section: bool = True,
    section_thickness: float | None = None,
) -> list[str]:
    """Write the material model selected explicitly by the solver study."""
    if _uses_advanced_material(material):
        from pylcss.cae.solver_backends.calculix_materials import emit_material_cards

        lines = emit_material_cards(
            material,
            material_name=material_name,
            element_set=element_set,
            include_plasticity=include_plasticity,
            include_solid_section=include_solid_section,
            section_thickness=section_thickness,
        )
        lines.append("")
        return lines

    validate_isotropic_material(material, require_yield=include_plasticity)
    e = positive_float(
        material.get("E", 210000.0),
        label="Material Young's modulus",
    )
    nu = finite_float(
        material.get("nu", material.get("poissons_ratio", 0.3)),
        label="Material Poisson's ratio",
    )
    rho = positive_float(
        material.get("rho", material.get("density", 7.85e-9)),
        label="Material density",
    )
    sigma_y = nonnegative_float(
        material.get("yield_strength", 0.0) or 0.0,
        label="Material yield strength",
    )
    et = nonnegative_float(
        material.get("tangent_modulus", 0.0) or 0.0,
        label="Material tangent modulus",
    )

    lines: list[str] = [
        f"*MATERIAL, NAME={material_name}",
        "*ELASTIC",
        f"{e:.12g}, {nu:.12g}",
        "*DENSITY",
        f"{rho:.12g}",
    ]
    if include_plasticity:
        if sigma_y <= 0.0:
            raise SolverBackendError(
                "Nonlinear (Plastic) requires Material.yield_strength greater than zero."
            )
        if et >= e:
            raise SolverBackendError(
                "Material tangent modulus must be smaller than Young's modulus."
            )
        lines.append("*PLASTIC, HARDENING=ISOTROPIC")
        lines.append(f"{sigma_y:.12g}, 0.0")
        if et > 0.0:
            hardening_modulus = (e * et) / (e - et)
            eps_anchor = 10.0
            sigma_anchor = sigma_y + hardening_modulus * eps_anchor
            lines.append(f"{sigma_anchor:.12g}, {eps_anchor:.6g}")
    if include_solid_section:
        lines.append(f"*SOLID SECTION, ELSET={element_set}, MATERIAL={material_name}")
        if section_thickness is not None and float(section_thickness) > 0.0:
            lines.append(f"{float(section_thickness):.12g}")
    lines.append("")
    return lines


# Omit SOLVER= on *STATIC so each CalculiX build uses its highest-priority
# compiled direct solver (PaStiX in the bundled Windows ccx_static.exe,
# PARDISO in MKL-linked builds, SPOOLES on SPOOLES-only Linux/macOS builds).
# Forcing SOLVER=SPOOLES exhausts memory (0xC0000005) on large C3D10 meshes.
EQUATION_SOLVER_MAP = {
    "Default": "",
    "PaStiX": "PASTIX",
    "Pardiso": "PARDISO",
    "SPOOLES": "SPOOLES",
    "Iterative Scaling": "ITERATIVE SCALING",
    "Iterative Cholesky": "ITERATIVE CHOLESKY",
}


def format_equation_solver_param(solver_name: str | None) -> str:
    """Return ``', SOLVER=...'`` suffix for CalculiX step procedures, or empty string."""
    key = str(solver_name or "Default").strip()
    mapped = EQUATION_SOLVER_MAP.get(key, key.upper() if key and key.upper() != "DEFAULT" else "")
    return f", SOLVER={mapped}" if mapped else ""


def emit_controls_cards(controls: dict[str, Any] | None) -> list[str]:
    """Emit CalculiX ``*CONTROLS`` cards for time incrementation, field, contact, or line search."""
    if not isinstance(controls, dict) or not controls:
        return []
    lines: list[str] = []
    if controls.get("reset"):
        lines.append("*CONTROLS, RESET")
    ti = controls.get("time_incrementation")
    if isinstance(ti, (list, tuple)) and ti:
        lines.append("*CONTROLS, PARAMETERS=TIME INCREMENTATION")
        vals = [("" if v is None else f"{v}") for v in ti]
        lines.append(", ".join(vals[:8]))
        if len(vals) > 8:
            lines.append(", ".join(vals[8:16]))
    fld = controls.get("field")
    if isinstance(fld, (list, tuple)) and fld:
        lines.append("*CONTROLS, PARAMETERS=FIELD")
        vals = [("" if v is None else f"{v}") for v in fld]
        lines.append(", ".join(vals[:8]))
    cnt = controls.get("contact")
    if isinstance(cnt, (list, tuple)) and cnt:
        lines.append("*CONTROLS, PARAMETERS=CONTACT")
        vals = [("" if v is None else f"{v}") for v in cnt]
        lines.append(", ".join(vals[:8]))
    ls = controls.get("line_search")
    if isinstance(ls, (list, tuple)) and ls:
        lines.append("*CONTROLS, PARAMETERS=LINE SEARCH")
        vals = [("" if v is None else f"{v}") for v in ls]
        lines.append(", ".join(vals[:5]))
    return lines


def _step_header(
    analysis_type: str,
    *,
    step_controls: dict[str, Any] | None = None,
    force_incremented: bool = False,
) -> list[str]:
    """Return the *STEP / *STATIC header lines for the requested analysis."""
    ctrl = step_controls if isinstance(step_controls, dict) else {}
    solver_suffix = format_equation_solver_param(ctrl.get("equation_solver"))
    controls_lines = emit_controls_cards(ctrl.get("controls"))
    direct_suffix = ", DIRECT" if ctrl.get("direct") else ""
    if analysis_type == "Linear" and not force_incremented:
        return ["*STEP", f"*STATIC{solver_suffix}{direct_suffix}", *controls_lines]
    max_inc = integer(
        ctrl.get("max_increments", 200),
        label="Maximum increments",
        minimum=1,
        maximum=100_000,
    )
    time_period = positive_float(ctrl.get("time_period", 1.0), label="Step time period")
    init_inc = positive_float(
        ctrl.get("initial_increment", 0.1 * time_period if analysis_type != "Linear" else 0.25 * time_period),
        label="Initial increment",
    )
    min_inc = positive_float(
        ctrl.get("min_increment", 1e-5 * time_period),
        label="Minimum increment",
    )
    max_step = positive_float(
        ctrl.get("max_increment", time_period),
        label="Maximum increment",
    )
    if init_inc > time_period + 1e-12:
        raise SolverBackendError(f"Initial increment must not exceed total step time ({time_period:g}).")
    if min_inc > init_inc + 1e-12:
        raise SolverBackendError("Minimum increment must not exceed initial increment.")
    if max_step < init_inc - 1e-12 or max_step > time_period + 1e-12:
        raise SolverBackendError(f"Maximum increment must be between initial increment and {time_period:g}.")
    nlgeom = ", NLGEOM" if analysis_type != "Linear" else ""
    return [
        f"*STEP{nlgeom}, INC={max_inc}",
        f"*STATIC{solver_suffix}{direct_suffix}",
        f"{init_inc:.12g}, {time_period:.12g}, {min_inc:.12g}, {max_step:.12g}",
        *controls_lines,
    ]


def _build_input_deck(
    mesh: Any,
    material: dict,
    constraints: list[dict],
    loads: list[dict],
    warnings: list[str],
    analysis_type: str = "Linear",
    step_controls: dict[str, Any] | None = None,
) -> str:
    """Create a CalculiX input deck (Tet4, Tet10, Tet10T, Hex8/20, Wedge6/15)."""
    from pylcss.cae.solver_backends.calculix_elements import map_cell_type_to_calculix

    cell_blocks = getattr(mesh, "cell_blocks", None)
    if cell_blocks and not hasattr(mesh, "shell_thickness"):
        points = np.asarray(mesh.p, dtype=float).T
        elem_blocks: list[tuple[str, np.ndarray]] = []
        reduced = bool(getattr(mesh, "reduced_integration", False))
        incomp = bool(getattr(mesh, "incompatible_modes", False))
        mod_tet = getattr(mesh, "calculix_element_type", "") == "C3D10T"
        mspace = str(getattr(mesh, "model_space", "3D") or "3D")
        for ctype, conn in cell_blocks:
            ccx_type = (
                ctype
                if str(ctype).upper().startswith(("C3D", "CPS", "CPE", "CAX"))
                else map_cell_type_to_calculix(
                    ctype,
                    model_space=mspace,
                    reduced_integration=reduced,
                    incompatible_modes=incomp,
                    modified_tet=mod_tet,
                )
            )
            elem_blocks.append((ccx_type, np.asarray(conn, dtype=int)))
    else:
        quadratic = tet10_connectivity(mesh) is not None
        if quadratic:
            points, tets = mesh_to_tet10(mesh, warnings, check_jacobians=True)
            elem_type = str(getattr(mesh, "calculix_element_type", "") or "C3D10")
        else:
            points, tets = mesh_to_tet4(mesh, warnings)
            elem_type = "C3D4"
        elem_blocks = [(elem_type, tets)]

    model_lines, step_lines = _build_sets_and_step(
        mesh,
        constraints,
        loads,
        warnings,
        analysis_type=analysis_type,
        step_controls=step_controls,
    )

    lines: list[str] = [
        "*HEADING",
        f"PyLCSS CalculiX deck ({analysis_type})",
        "*NODE",
    ]
    for idx, xyz in enumerate(points, start=1):
        lines.append(f"{idx}, {xyz[0]:.12g}, {xyz[1]:.12g}, {xyz[2]:.12g}")

    from pylcss.cae.solver_backends.calculix_elements import format_element_card_lines

    elem_id = 1
    for etype, conn_arr in elem_blocks:
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET=EALL")
        for conn in conn_arr:
            lines.extend(format_element_card_lines(elem_id, [int(v) + 1 for v in conn]))
            elem_id += 1

    lines.extend(
        _material_block(
            material,
            include_plasticity=analysis_type == "Nonlinear (Plastic)" and material.get("plastic", True),
            section_thickness=getattr(mesh, "plane_stress_thickness", None),
        )
    )
    lines.extend(model_lines)
    lines.extend(step_lines)
    return "\n".join(lines) + "\n"
