# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The loads of a study as forces on the mesh nodes."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_loads import (
    hydrostatic_pressures,
    load_mapped_csv,
    map_csv_field_to_points,
)
from pylcss.cae.solver_backends.element_faces import (
    edge_weights,
    inward_quadrature,
    load_shares,
    means_over_faces,
    nodal_integral,
    nodal_volumes,
    pressure_nodal_forces,
    selected_faces,
)
from pylcss.cae.solver_backends.expressions import evaluate_spatial_expression
from pylcss.cae.solver_backends.mesh import load_vector
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
)
from pylcss.cae.solver_backends.validation import (
    finite_float,
    material_value,
    nonnegative_float,
    positive_float,
)

AXIS_DIRECTIONS = {
    "+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0), "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0),
}
SURFACE_FORCES = ("force", "bearing_load", "moment", "shell_edge_load")
FIELD_PRESSURES = ("hydrostatic_pressure", "variable_pressure", "mapped_pressure")
# Loads without an external nodal force: heat, and the internal force of a bolt.
FORCELESS_LOADS = ("body_temperature", "heat_flux", "concentrated_heat_flux", "heat_generation",
                   "convection", "radiation", "bolt_pretension")


def rotational_nodal_loads(
    mesh: Any,
    load: dict[str, Any],
    density: float,
    coords: np.ndarray | None = None,
    section: float | None = None,
) -> np.ndarray:
    """Centrifugal nodal forces of a spinning part, at its deformed *coords* if they are given."""
    omega = nonnegative_float(load.get("omega", 0.0), label="Rotational speed")
    axis = np.asarray(load.get("axis", (0.0, 0.0, 1.0)), dtype=float).reshape(3)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-30)
    origin = np.asarray(load.get("origin", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    xyz = np.asarray(mesh.p, dtype=float).T if coords is None else np.asarray(coords, dtype=float)
    radial = xyz - origin[None, :]
    radial -= (radial @ axis)[:, None] * axis[None, :]
    return density * omega**2 * nodal_integral(mesh, radial, section)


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

    Uses area-weighted linear traction ``f_i = w_i * (omega x r_i)`` around the area centroid
    ``r_c`` with ``J @ omega = M``, where ``J`` is the geometric inertia tensor of the tributary
    nodal area weights. So the forces add up to zero and their moment is ``M``, and the face stays
    free to deform.
    """
    m_vec = np.asarray(moment, dtype=float).reshape(3)
    m_mag = float(np.linalg.norm(m_vec))
    if m_mag <= 1e-12:
        raise SolverBackendError(f"Moment load {idx} magnitude is zero.")
    shares = load_shares(mesh, node_ids_1based, geoms, f"Moment load {idx}", warnings=warnings)
    # Positive weights keep the centroid and inertia matrix definite on curved quadratic faces.
    pos_weights = {node: abs(share) for node, share in shares.items() if share}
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
            f"Moment load {idx}: the selected nodes lie on a line. Apply the moment to a planar "
            "or cylindrical face."
        )
    omega = np.linalg.solve(inertia, m_vec)
    nodal_f = weights[:, None] * np.cross(omega[None, :], r)
    tol = 1e-14 * float(np.max(np.abs(nodal_f)))
    nodal_f[np.abs(nodal_f) < tol] = 0.0
    return {
        int(nid0): nodal_f[k].copy()
        for k, nid0 in enumerate(nodes0)
        if np.any(nodal_f[k] != 0.0)
    }


def area_centroid(mesh: Any, node_ids_1based: np.ndarray, geoms: list[Any], label: str) -> np.ndarray:
    """Centroid of the selected surface, integrated with the element shape functions."""
    shares = load_shares(mesh, node_ids_1based, geoms, label)
    coords = np.asarray(mesh.p, dtype=float).T
    return np.array(list(shares.values())) @ coords[list(shares)]


def _force_load_nodal_vectors(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    force: np.ndarray,
    label: str,
    *,
    entity: str | None = None,
    warnings: list[str] | None = None,
) -> dict[int, np.ndarray]:
    """Consistent nodal vectors ``{zero-based node: [fx, fy, fz]}`` of a total force."""
    shares = load_shares(mesh, node_ids_1based, geoms, label, entity=entity, warnings=warnings)
    return {node: np.asarray(force, dtype=float) * share for node, share in shares.items() if share}


def _bearing_load_nodal_vectors(
    mesh: Any,
    node_ids_1based: np.ndarray,
    geoms: list[Any],
    force: np.ndarray,
    idx: int,
    warnings: list[str] | None = None,
) -> dict[int, np.ndarray]:
    """Consistent radial cosine bearing traction ``p(theta) = p_max cos(theta) n_in``.

    The pressure on the bore adds up to ``force``. Its transverse parts (``+/- F / pi`` on the two
    loaded quadrants) cancel, but they put the lug under tension.
    """
    force_mag = float(np.linalg.norm(force))
    if force_mag <= 1e-12:
        raise SolverBackendError(f"Bearing load {idx} force vector magnitude is zero.")
    force_hat = force / force_mag
    if hasattr(mesh, "shell_thickness") or hasattr(mesh, "beam_cells"):
        raise SolverBackendError(f"Bearing load {idx} needs the bore of a solid mesh.")
    groups = selected_faces(mesh, node_ids_1based, geoms)
    if not groups:
        raise SolverBackendError(
            f"Bearing load {idx}: no outside element face of the mesh lies wholly on the selection. "
            "Select the bore face, or use a smaller element size there."
        )
    points = np.asarray(mesh.p, dtype=float).T
    nodal_f = np.zeros_like(points)
    # Weight that corrects the small transverse force of an unsymmetrical mesh
    nodal_w = np.zeros(len(points))
    total_area = proj_total = 0.0
    for group in groups:
        shape_values, vectors = inward_quadrature(group, points)
        areas = np.linalg.norm(vectors, axis=2)
        cos_theta = np.maximum(vectors @ force_hat / np.maximum(areas, 1e-30), 0.0)
        cos_theta = np.where(cos_theta > 1e-6, cos_theta, 0.0)
        # Normal traction times area: cos(theta) * (n_in * dA)
        traction_vec = cos_theta[..., None] * vectors
        total_area += float(areas.sum())
        proj_total += float((traction_vec @ force_hat).sum())
        np.add.at(nodal_f, group.nodes, np.einsum("eqd,qa->ead", traction_vec, shape_values))
        np.add.at(nodal_w, group.nodes, (cos_theta * areas) @ shape_values)
    if proj_total <= max(1e-16, 1e-4 * total_area):
        raise SolverBackendError(
            f"Bearing load {idx}: the force does not press on the selected face(s). Reverse the "
            "force or select the bore face that carries it."
        )
    nodal_f *= force_mag / proj_total
    active = np.flatnonzero(np.abs(nodal_w) > 1e-14 * max(float(np.abs(nodal_w).max()), 1e-30))
    residual_perp = nodal_f.sum(axis=0) - force
    residual_mag = float(np.linalg.norm(residual_perp))
    if active.size and residual_mag > 1e-14 * force_mag:
        total_w = float(nodal_w[active].sum())
        if abs(total_w) > 1e-16:
            nodal_f[active] -= residual_perp[None, :] * (nodal_w[active, None] / total_w)
        if warnings is not None and residual_mag > 0.05 * force_mag:
            warnings.append(
                f"Bearing load {idx}: the selected face is not symmetric about the load direction "
                f"({residual_mag / force_mag * 100:.1f}% transverse part). The distribution was "
                "corrected so that its sum equals the given force."
            )

    tol = 1e-14 * force_mag
    nodal_f[np.abs(nodal_f) < tol] = 0.0
    loaded = np.flatnonzero(np.any(nodal_f != 0.0, axis=1))
    return {int(nid0): nodal_f[nid0].copy() for nid0 in loaded}


def load_nodes(mesh: Any, load: dict[str, Any], label: str, warnings: list[str] | None = None) -> np.ndarray:
    """One-based nodes of a load or support selection; a selection without nodes is an error."""
    geoms = dict_geometries(load)
    condition = str(load.get("condition", "") or "").strip()
    if geoms:
        nodes = nodes_matching_geometries(mesh, geoms)
    elif condition:
        nodes = nodes_matching_condition(mesh, condition, warnings, label=label)
    else:
        raise SolverBackendError(f"{label} has no selected geometry or condition.")
    if nodes.size == 0:
        raise SolverBackendError(
            f"{label} did not match any mesh nodes. Check the named selection and the mesh."
        )
    return nodes + 1


def load_faces(mesh: Any, load: dict[str, Any], label: str) -> list[tuple[int, int]]:
    """CalculiX ``(element, face)`` pairs under a surface load; none is an error."""
    geoms = dict_geometries(load)
    nodes = load_nodes(mesh, load, label)
    faces = [(int(element) + 1, int(face)) for group in selected_faces(mesh, nodes, geoms)
             for element, face in zip(group.elements, group.faces) if face > 0]
    if not faces:
        raise SolverBackendError(
            f"{label}: no outside face of a solid element lies wholly on the selection. "
            "Select a face on the boundary of the mesh, or use a smaller element size there."
        )
    return faces


def field_face_pressures(mesh: Any, load: dict[str, Any], faces: list[tuple[int, int]]) -> np.ndarray:
    """Mean pressure on each face of a hydrostatic, expression or CSV pressure load."""
    kind = str(load["type"]).strip().lower()
    if kind == "hydrostatic_pressure":
        gravity = np.asarray(load.get("gravity_dir", (0.0, -1.0, 0.0)), dtype=float)
        gravity = gravity * float(load.get("gravity_accel", 9810.0))

        def pressure_at(sites: np.ndarray) -> np.ndarray:
            return hydrostatic_pressures(
                sites, fluid_density=float(load["fluid_density"]), gravity=gravity,
                free_surface_point=tuple(load["zero_level"]))
    elif kind == "variable_pressure":
        def pressure_at(sites: np.ndarray) -> np.ndarray:
            return evaluate_spatial_expression(str(load["expression"]), sites)
    else:
        points, samples = load.get("source_points"), load.get("source_values")
        if points is None or samples is None:
            points, samples = load_mapped_csv(str(load.get("csv_path") or ""))

        def pressure_at(sites: np.ndarray) -> np.ndarray:
            return map_csv_field_to_points(
                np.asarray(points, dtype=float), np.asarray(samples, dtype=float), sites,
                power=float(load.get("power", 2.0)))
    return means_over_faces(mesh, faces, pressure_at) * float(load.get("sign", 1.0))


def _load_label(load: dict[str, Any], kind: str, idx: int) -> str:
    return str(load.get("name") or f"{kind} load {idx}")


def surface_load_vectors(
    mesh: Any, load: dict[str, Any], idx: int, warnings: list[str] | None = None,
) -> dict[int, np.ndarray]:
    """Nodal vectors ``{zero-based node: [fx, fy, fz]}`` of a force, bearing, moment or edge load."""
    ltype = str(load.get("type", "force") or "force").strip().lower()
    kind = {"force": "Force", "moment": "Moment", "shell_edge_load": "Edge"}.get(ltype, "Bearing")
    label = _load_label(load, kind, idx)
    node_ids = load_nodes(mesh, load, label, warnings)
    geoms = dict_geometries(load)
    vector = load_vector(load)
    if ltype == "force":
        return _force_load_nodal_vectors(
            mesh, node_ids, geoms, vector, label, entity=load.get("selection_entity_type"), warnings=warnings)
    if ltype == "moment":
        return _moment_load_nodal_vectors(mesh, node_ids, geoms, vector, idx, warnings=warnings)
    if ltype != "shell_edge_load":
        return _bearing_load_nodal_vectors(mesh, node_ids, geoms, vector, idx, warnings=warnings)
    # A traction in N/mm along the selected edges.
    lengths = edge_weights(mesh, node_ids, geoms)
    if not lengths:
        raise SolverBackendError(
            f"{label}: no element edge of the mesh lies wholly on the selection. "
            "Select an edge of the shell, or use a smaller element size there.")
    return {node: vector * length for node, length in lengths.items()}


def equivalent_nodal_loads(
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
    volumes: np.ndarray | None = None
    for idx, load in enumerate(loads or [], start=1):
        if not isinstance(load, dict):
            raise SolverBackendError(f"Load {idx} must be a dictionary.")
        ltype = str(load.get("type", "force") or "force").strip().lower()
        if ltype in SURFACE_FORCES:
            for nid0, vec in surface_load_vectors(mesh, load, idx).items():
                total[nid0] += vec
        elif ltype in ("gravity", "body_force"):
            if volumes is None:
                volumes = nodal_volumes(mesh)
            if ltype == "gravity":
                rho = positive_float(material_value(material, "rho"), label="Material density")
                accel = nonnegative_float(load.get("accel", 9810.0), label="Gravity acceleration")
                direction = str(load.get("direction", "-Y") or "-Y").strip().upper()
                if direction not in AXIS_DIRECTIONS:
                    raise SolverBackendError(f"Unsupported gravity direction: {direction!r}.")
                density = rho * accel * np.asarray(AXIS_DIRECTIONS[direction], dtype=float)
            else:
                density = np.asarray(load["vector"], dtype=float).reshape(3)
            total += volumes[:, None] * density[None, :]
        elif ltype == "rotational_velocity":
            rho = positive_float(material_value(material, "rho"), label="Material density")
            total += rotational_nodal_loads(mesh, load, rho, coords=deformed_coords)
        elif ltype == "pressure":
            pressure = finite_float(
                load.get("pressure", load.get("magnitude")), label=f"Pressure load {idx} magnitude")
            faces = load_faces(mesh, load, _load_label(load, "Pressure", idx))
            total += pressure_nodal_forces(mesh, faces, pressure, deformed_coords)
        elif ltype in FIELD_PRESSURES:
            faces = load_faces(mesh, load, _load_label(load, "Pressure", idx))
            total += pressure_nodal_forces(mesh, faces, field_face_pressures(mesh, load, faces), deformed_coords)
        elif ltype not in FORCELESS_LOADS:
            raise SolverBackendError(f"Load {idx}: {ltype!r} has no nodal force.")
    return total
