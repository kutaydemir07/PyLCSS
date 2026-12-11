# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX FRD-to-PyLCSS result normalization."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.frd_reader import read_frd
from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import (
    load_vector,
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
    nonnegative_float,
    positive_float,
)


logger = logging.getLogger(__name__)


def _compute_applied_forces(
    mesh: Any,
    loads: list[dict] | None,
    material: dict | None,
    total_volume: float,
) -> np.ndarray:
    """Compute resultant 3D vector of all external loads applied to the model."""
    applied_force = np.zeros(3, dtype=float)
    for index, load in enumerate(loads or [], start=1):
        if not isinstance(load, dict):
            raise SolverBackendError(f"Load {index} must be a dictionary.")
        ltype = str(load.get("type", "force") or "force").strip().lower()
        if ltype in ("force", "bearing_load", "bearing"):
            vector = load.get("vector")
            if vector is None:
                vector = [load.get(f"force_{axis}", 0.0) for axis in "xyz"]
            applied_force += load_vector({"vector": vector})
        elif ltype == "gravity":
            material_values = material or {}
            rho = positive_float(
                material_values.get("rho", material_values.get("density", 7.85e-9)),
                label="Material density",
            )
            mass = nonnegative_float(total_volume, label="Mesh volume") * rho
            accel = nonnegative_float(
                load.get("accel", 9810.0), label="Gravity acceleration"
            )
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
            applied_force += mass * accel * np.asarray(dir_map[direction])
        elif ltype == "pressure":
            pressure_val = finite_float(
                load.get("pressure", load.get("magnitude", 0.0)),
                label=f"Pressure load {index} magnitude",
            )
            if abs(pressure_val) <= 1e-12:
                continue
            geoms = dict_geometries(load)
            faces = tet_face_sets_for_geometries(mesh, geoms) if geoms else []
            if not faces:
                raise SolverBackendError(
                    f"Pressure load {index} has no matched external mesh faces."
                )
            from .tet10_geometry import inward_face_quadrature

            _, _, vectors = inward_face_quadrature(mesh, faces)
            applied_force += pressure_val * vectors.sum(axis=(0, 1))
    return applied_force


def _resolve_deformation_scale(
    requested: Any, auto_scale: float, warnings: list[str]
) -> float:
    """Resolve the visual-only deformation scale selected in the solver node."""
    if requested is None:
        return auto_scale
    if isinstance(requested, str):
        text = requested.strip().lower()
        if not text or text == "auto":
            return auto_scale
        text = text.rstrip("x").strip()
    else:
        text = requested
    try:
        value = float(text)
    except (TypeError, ValueError):
        warnings.append(f"Invalid deformation scale {requested!r}; using Auto.")
        return auto_scale
    if not math.isfinite(value) or value <= 0.0:
        warnings.append(
            f"Deformation scale must be finite and positive, got {value:g}; using Auto."
        )
        return auto_scale
    return value


def parse_calculix_sta(sta_path: Path) -> list[dict[str, Any]]:
    """Parse CalculiX ``.sta`` increment status lines."""
    if not sta_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in sta_path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 7 or not tokens[0].isdigit() or not tokens[1].isdigit():
            continue
        attempt_tok = tokens[2]
        converged = not attempt_tok.upper().endswith("U")
        try:
            rows.append(
                {
                    "step": int(tokens[0]),
                    "increment": int(tokens[1]),
                    "attempt": attempt_tok,
                    "converged": converged,
                    "iterations": int(tokens[3]),
                    "total_time": float(tokens[4].replace("D", "E").replace("d", "e")),
                    "step_time": float(tokens[5].replace("D", "E").replace("d", "e")),
                    "increment_size": float(tokens[6].replace("D", "E").replace("d", "e")),
                }
            )
        except ValueError:
            continue
    return rows


def parse_calculix_cvg(cvg_path: Path) -> list[dict[str, Any]]:
    """Parse CalculiX ``.cvg`` Newton-Raphson convergence history lines."""
    if not cvg_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in cvg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 7 or not tokens[0].isdigit() or not tokens[1].isdigit():
            continue
        try:
            rows.append(
                {
                    "step": int(tokens[0]),
                    "increment": int(tokens[1]),
                    "attempt": int(tokens[2]),
                    "iteration": int(tokens[3]),
                    "contact_elements": int(tokens[4]),
                    "resid_force_pct": float(tokens[5].replace("D", "E").replace("d", "e")),
                    "corr_disp_pct": float(tokens[6].replace("D", "E").replace("d", "e")),
                }
            )
        except ValueError:
            continue
    return rows


def _is_transformed_constraint(constraint: dict[str, Any]) -> bool:
    if constraint.get("cartesian_axes") is not None:
        return True
    raw = str(constraint.get("support_type") or constraint.get("type") or "").strip().lower()
    return raw in {
        "roller / frictionless",
        "roller_/_frictionless",
        "frictionless",
        "roller",
        "cylindrical",
        "cylindrical_support",
        "pin",
    }


def compute_support_reactions(
    coords: np.ndarray,
    nodal_force: np.ndarray,
    external_nodal_force: np.ndarray | None,
    support_masks: list[tuple[str, str, np.ndarray]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(per_support_rows, total_force, total_moment, combined_mask)``."""
    n_points = int(coords.shape[0])
    combined = np.zeros((n_points, 3), dtype=bool)
    dof_owner_count = np.zeros((n_points, 3), dtype=int)
    for _name, _stype, mask in support_masks:
        combined |= mask
        dof_owner_count += mask.astype(int)

    ext = (
        external_nodal_force
        if external_nodal_force is not None and external_nodal_force.shape == (n_points, 3)
        else np.zeros((n_points, 3), dtype=float)
    )
    net_nodal_rx = np.where(combined, nodal_force - ext, 0.0)
    total_force = net_nodal_rx.sum(axis=0)
    total_moment = np.cross(coords, net_nodal_rx).sum(axis=0)

    rows: list[dict[str, Any]] = []
    for name, stype, mask in support_masks:
        if not mask.any():
            continue
        shared = bool(np.any(mask & (dof_owner_count > 1)))
        local_rx = np.where(mask, nodal_force - ext, 0.0)
        f_vec = local_rx.sum(axis=0)
        m_vec = np.cross(coords, local_rx).sum(axis=0)
        # Moments about the centroid of the supported nodes, as commercial
        # codes report a support reaction; the origin moments feed the balance.
        centroid = coords[mask.any(axis=1)].mean(axis=0)
        m_centroid = m_vec - np.cross(centroid, f_vec)
        rows.append(
            {
                "name": str(name or "Support"),
                "support_type": str(stype or "Fixed"),
                "node_count": int(np.count_nonzero(mask.any(axis=1))),
                "fx": float(f_vec[0]),
                "fy": float(f_vec[1]),
                "fz": float(f_vec[2]),
                "resultant_n": float(np.linalg.norm(f_vec)),
                "mx": float(m_vec[0]),
                "my": float(m_vec[1]),
                "mz": float(m_vec[2]),
                "resultant_moment_nmm": float(np.linalg.norm(m_vec)),
                "centroid": [float(v) for v in centroid],
                "mx_centroid": float(m_centroid[0]),
                "my_centroid": float(m_centroid[1]),
                "mz_centroid": float(m_centroid[2]),
                "resultant_moment_centroid_nmm": float(np.linalg.norm(m_centroid)),
                "shared_dofs": shared,
            }
        )
    return rows, total_force, total_moment, combined


def brittle_safety_factor(stress_tensor: np.ndarray, material: dict) -> tuple[np.ndarray, float | None]:
    """Nodal safety factor of a brittle material and its minimum.

    Maximum principal stress: n = S_t / sigma_1. Mohr-Coulomb (brittle
    Coulomb-Mohr): 1/n = max(sigma_1, 0)/S_t + max(-sigma_3, 0)/S_c, which
    reduces to the maximum principal rule in tension and to S_c/|sigma_3| in
    compression.
    """
    tensile = float(material.get("tensile_strength") or 0.0)
    compressive = float(material.get("compressive_strength") or 0.0)
    tensor = np.asarray(stress_tensor, dtype=float)
    matrices = np.zeros((tensor.shape[0], 3, 3), dtype=float)
    matrices[:, 0, 0], matrices[:, 1, 1], matrices[:, 2, 2] = tensor[:, 0], tensor[:, 1], tensor[:, 2]
    matrices[:, 0, 1] = matrices[:, 1, 0] = tensor[:, 3]
    matrices[:, 1, 2] = matrices[:, 2, 1] = tensor[:, 4]
    matrices[:, 2, 0] = matrices[:, 0, 2] = tensor[:, 5]
    principal = np.linalg.eigvalsh(matrices)
    ratio = np.maximum(principal[:, 2], 0.0) / tensile
    if str(material.get("failure_criterion") or "").startswith("Mohr") and compressive > 0.0:
        ratio = ratio + np.maximum(-principal[:, 0], 0.0) / compressive
    factor = np.where(ratio > 1e-12, np.clip(1.0 / np.maximum(ratio, 1e-12), 0.01, 100.0), 100.0)
    peak = float(np.max(ratio)) if ratio.size else 0.0
    return factor, (1.0 / peak if peak > 1e-12 else None)


def compute_moment_equilibrium(
    coords: np.ndarray,
    external_nodal_force: np.ndarray | None,
    reaction_moment: np.ndarray,
    reaction_scale_nmm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Return moment balance about the global origin.

    The sum of applied nodal moment magnitudes provides a load scale even
    when opposing moments cancel. With no applied moment scale, report only
    the absolute residual unless imposed motion provides a reaction scale.
    """
    reference = 0.0
    if external_nodal_force is None or external_nodal_force.shape != coords.shape:
        applied_moment = np.zeros(3, dtype=float)
    else:
        nodal_moments = np.cross(coords, external_nodal_force)
        applied_moment = nodal_moments.sum(axis=0)
        reference = float(np.linalg.norm(nodal_moments, axis=1).sum())
    if reference <= 1e-6:
        reference = reaction_scale_nmm
    residual_moment = applied_moment + reaction_moment
    err_pct = float(np.linalg.norm(residual_moment) / reference * 100.0) if reference > 1e-6 else None
    return applied_moment, residual_moment, err_pct


def _ingest_frd_into_result(
    mesh: Any,
    frd_path: Path,
    visualization_mode: str,
    warnings: list[str],
    deformation_scale: Any = "Auto",
    analysis_type: str = "Linear",
    constraints: list[dict] | None = None,
    loads: list[dict] | None = None,
    material: dict | None = None,
) -> dict:
    """Read CalculiX ``.frd`` output and shape it into the viewer's result dict.

    The deck writes 1-based node IDs and the reader sorts by ID. Every source
    mesh node must have results before fields are passed to the viewer.
    """
    required_fields = ("DISP", "STRESS", "FORC", "ENER", "STRAIN")
    if analysis_type == "Nonlinear (Plastic)":
        required_fields += ("PEEQ",)
    parsed = read_frd(frd_path, required_fields=required_fields)

    n_points = int(np.asarray(mesh.p).shape[1])
    frd_node_ids = np.asarray(parsed["node_ids"], dtype=int)
    if not np.array_equal(frd_node_ids, np.arange(1, n_points + 1)):
        raise ValueError("CalculiX FRD node IDs do not match the analysis mesh.")
    result = static_result_from_fields(
        mesh, parsed, visualization_mode, warnings,
        deformation_scale=deformation_scale, analysis_type=analysis_type,
        constraints=constraints, loads=loads, material=material,
    )
    result.update(frd_file=str(frd_path), frd_steps=parsed.get("steps", []))
    result.update(parsed.get("contact_fields") or {})
    return result


def static_result_from_fields(
    mesh: Any,
    parsed: dict,
    visualization_mode: str,
    warnings: list[str],
    *,
    deformation_scale: Any = "Auto",
    analysis_type: str = "Linear",
    constraints: list[dict] | None = None,
    loads: list[dict] | None = None,
    material: dict | None = None,
) -> dict:
    """Convert CalculiX nodal fields into the viewer's result dictionary."""
    n_points = int(np.asarray(mesh.p).shape[1])
    disp_xyz_frd = np.asarray(parsed["displacement"], dtype=float)
    vm_frd = np.asarray(parsed["von_mises"], dtype=float)
    stress_tensor_frd = np.asarray(parsed.get("stress", np.zeros((0, 6))), dtype=float)
    strain_tensor_frd = np.asarray(parsed.get("strain", np.zeros((0, 6))), dtype=float)
    equiv_strain_frd = np.asarray(parsed.get("equiv_strain", np.zeros(0)), dtype=float)
    stress_err_frd = np.asarray(parsed.get("stress_error_pct", np.zeros(0)), dtype=float)
    ener_frd = np.asarray(parsed.get("ener", np.zeros(0)), dtype=float)
    peeq_frd = np.asarray(parsed.get("peeq", np.zeros(0)), dtype=float)
    force_frd = np.asarray(parsed.get("nodal_force", np.zeros((0, 3))), dtype=float)
    for field_name, values in (
        ("node coordinates", parsed["nodes"]),
        ("displacement", disp_xyz_frd),
        ("stress", stress_tensor_frd),
        ("von Mises stress", vm_frd),
        ("strain", strain_tensor_frd),
        ("equivalent strain", equiv_strain_frd),
        ("stress error estimate", stress_err_frd),
        ("strain-energy density", ener_frd),
        ("equivalent plastic strain", peeq_frd),
        ("nodal force", force_frd),
    ):
        if not np.all(np.isfinite(np.asarray(values, dtype=float))):
            raise ValueError(f"CalculiX FRD contains non-finite {field_name} values.")
    disp_xyz = disp_xyz_frd
    vm = vm_frd
    stress_tensor = stress_tensor_frd
    strain_tensor = strain_tensor_frd if strain_tensor_frd.size else None
    equiv_strain = equiv_strain_frd if equiv_strain_frd.size else None
    stress_error_pct = stress_err_frd if stress_err_frd.size else None
    ener_nodal = ener_frd
    peeq_nodal = peeq_frd if peeq_frd.size else None
    nodal_force = force_frd

    coords = np.asarray(mesh.p, dtype=float).T
    eq_coords = (coords + disp_xyz) if analysis_type != "Linear" else coords

    support_masks: list[tuple[str, str, np.ndarray]] = []
    for idx_c, constraint in enumerate(constraints or [], start=1):
        geoms = dict_geometries(constraint)
        condition = str(constraint.get("condition", "") or "").strip()
        if geoms:
            selected = nodes_matching_geometries(mesh, geoms)
        elif condition:
            selected = nodes_matching_condition(
                mesh, condition, [], label="Reaction force"
            )
        else:
            continue
        mask = np.zeros((n_points, 3), dtype=bool)
        if _is_transformed_constraint(constraint):
            # Local-frame (*TRANSFORM) reactions appear across all 3 global components in FRD.
            dofs = np.array([0, 1, 2], dtype=int)
        else:
            dofs = np.asarray(constraint.get("fixed_dofs", [0, 1, 2]), dtype=int)
        if np.asarray(selected).size and dofs.size:
            mask[np.ix_(np.asarray(selected, dtype=int), dofs)] = True
        support_masks.append(
            (
                str(constraint.get("name") or f"Support {idx_c}"),
                str(constraint.get("support_type") or constraint.get("type") or "Fixed"),
                mask,
            )
        )
    # CalculiX FRD FORC holds internal nodal force f_int = K*u; subtracting
    # equivalent external loads applied directly to constrained DOFs recovers
    # the true total support reaction R = f_int - f_ext.
    external_nodal_force: np.ndarray | None = None
    if loads:
        from pylcss.cae.solver_backends.calculix_deck import _equivalent_nodal_loads

        external_nodal_force = _equivalent_nodal_loads(
            mesh,
            loads,
            material,
            deformed_coords=eq_coords if analysis_type != "Linear" else None,
        )
    support_reactions, reaction_force, reaction_moment, constrained_dofs = (
        compute_support_reactions(
            eq_coords, nodal_force, external_nodal_force, support_masks
        )
    )
    constrained_node_ids = np.flatnonzero(constrained_dofs.any(axis=1))
    # Elastic supports react through their springs: F = -k (u . n) n per node.
    from pylcss.cae.solver_backends.calculix_deck import (
        elastic_support_reaction,
        elastic_support_springs,
        is_elastic_support,
    )

    for idx_c, constraint in enumerate(constraints or [], start=1):
        if not is_elastic_support(constraint):
            continue
        geoms = dict_geometries(constraint)
        node_ids = nodes_matching_geometries(mesh, geoms) + 1
        springs = elastic_support_springs(mesh, node_ids, geoms, constraint, f"Support {idx_c}")
        spring_forces, spring_nodes = elastic_support_reaction(springs, disp_xyz, eq_coords)
        f_vec = spring_forces.sum(axis=0)
        m_vec = np.cross(eq_coords, spring_forces).sum(axis=0)
        centroid = eq_coords[spring_nodes].mean(axis=0)
        m_centroid = m_vec - np.cross(centroid, f_vec)
        reaction_force = reaction_force + f_vec
        reaction_moment = reaction_moment + m_vec
        support_reactions.append({
            "name": str(constraint.get("name") or f"Support {idx_c}"),
            "support_type": "Elastic Support",
            "node_count": int(spring_nodes.size),
            "fx": float(f_vec[0]), "fy": float(f_vec[1]), "fz": float(f_vec[2]),
            "resultant_n": float(np.linalg.norm(f_vec)),
            "mx": float(m_vec[0]), "my": float(m_vec[1]), "mz": float(m_vec[2]),
            "resultant_moment_nmm": float(np.linalg.norm(m_vec)),
            "centroid": [float(v) for v in centroid],
            "mx_centroid": float(m_centroid[0]),
            "my_centroid": float(m_centroid[1]),
            "mz_centroid": float(m_centroid[2]),
            "resultant_moment_centroid_nmm": float(np.linalg.norm(m_centroid)),
            "shared_dofs": False,
        })

    # Viewer expects flat (3*N,) reshaping to (3, N) with order='F'.
    flat_disp: np.ndarray = np.zeros(3 * n_points, dtype=float)
    flat_disp[0::3] = disp_xyz[:, 0]
    flat_disp[1::3] = disp_xyz[:, 1]
    flat_disp[2::3] = disp_xyz[:, 2]

    max_disp = float(np.max(np.linalg.norm(disp_xyz, axis=1))) if disp_xyz.size else 0.0
    peak_vm = float(np.max(vm)) if vm.size else 0.0

    # Tet element volumes (used to integrate the nodal ENER density into the
    # total elastic strain energy and to project ENER back per-element for SIMP).
    quadratic_conn = tet10_connectivity(mesh)
    energy_conn = (
        quadratic_conn.T if quadratic_conn is not None else np.asarray(mesh.t).T[:, :4]
    ).astype(int)
    tets = energy_conn[:, :4]
    coords = np.asarray(mesh.p).T
    if quadratic_conn is None:
        corners = coords[tets]
        elem_vol = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.
    else:
        from .tet10_geometry import tet10_volumes
        elem_vol = tet10_volumes(coords, energy_conn)

    # Average every element node (4 for C3D4, 10 for C3D10).
    elem_ener = (
        ener_nodal[energy_conn].mean(axis=1)
        if ener_nodal.size
        else np.zeros(tets.shape[0])
    )

    # Total elastic strain energy ≈ Σ_e (ENER_e × V_e); compliance = 2 × SE for
    # linear elasticity (C = u·f = u·K·u = 2·SE).
    total_strain_energy = float(np.sum(elem_ener * elem_vol))
    # The 2*SE identity is valid only for a linear elastic load path.
    compliance = 2.0 * total_strain_energy if analysis_type == "Linear" else None
    compliance_method = 'Approximate integration of extrapolated nodal energy'
    has_prescribed_nonzero = any(
        constraint.get("displacement") is not None
        and any(
            abs(float(constraint["displacement"][dof])) > 1e-15
            for dof in constraint.get("fixed_dofs", (0, 1, 2))
        )
        for constraint in (constraints or [])
    )
    # A rigid moment works through a rigid body and a spinning part through a
    # lumped body force, so their nodal forces give the work only approximately.
    approximate_work = any(
        (str(load.get("type") or "") == "moment" and str(load.get("behavior") or "") == "Rigid")
        or str(load.get("type") or "") == "rotational_velocity"
        for load in (loads or [])
    )
    if (analysis_type == "Linear" and external_nodal_force is not None
            and not has_prescribed_nonzero and not approximate_work):
        # Exact discrete external force work C = f^T u for Force, Bearing, Moment, Gravity, and Pressure.
        compliance = float(np.sum(external_nodal_force * disp_xyz))
        total_strain_energy = 0.5 * compliance
        compliance_method = "Discrete external force work with homogeneous Dirichlet values"

    logger.debug(
        "FEA result fields: mesh_nodes=%d, "
        "max|u|=%.4e, peak VM=%.4e, compliance=%.4e",
        n_points,
        max_disp,
        peak_vm,
        compliance if compliance is not None else float("nan"),
    )

    # Auto deformation scale so deformed shape is visible without misleading.
    bbox = np.ptp(np.asarray(mesh.p), axis=1)
    char_len = max(float(np.max(bbox)), 1e-9)
    if analysis_type == "Linear" and max_disp > 10.0 * char_len:
        # A linear solve this far beyond the part size means a stiffness of
        # round-off size: some rigid-body motion is left free.
        warnings.append(
            f"The largest displacement ({max_disp:.3g} mm) is {max_disp / char_len:.3g} times the "
            "part size: the supports leave the part free to move or turn in some direction "
            "(for example rotation about a cylindrical support with Tangential free). "
            "Add or change supports so they hold the part in every direction."
        )
    auto_scale = (0.05 * char_len / max_disp) if max_disp > 1e-9 else 1.0
    auto_scale = float(np.clip(auto_scale, 1.0, 200.0))
    resolved_scale = _resolve_deformation_scale(deformation_scale, auto_scale, warnings)

    total_volume = float(np.sum(elem_vol))

    # Static equilibrium verification
    applied_force = (
        external_nodal_force.sum(axis=0)
        if external_nodal_force is not None
        else _compute_applied_forces(mesh, loads, material, total_volume)
    )
    applied_magnitude = float(np.linalg.norm(applied_force))
    reaction_magnitude = float(np.linalg.norm(reaction_force))
    residual_force = applied_force + reaction_force
    residual_magnitude = float(np.linalg.norm(residual_force))
    # A pure moment has no resultant force; the sum of the nodal load sizes
    # then scales the residual instead of a near-zero resultant.
    nodal_load_scale = (
        float(np.linalg.norm(external_nodal_force, axis=1).sum())
        if external_nodal_force is not None and np.size(external_nodal_force)
        else 0.0
    )
    if nodal_load_scale <= 1e-9:
        nodal_load_scale = sum(row["resultant_n"] for row in support_reactions)
    ref_mag = max(applied_magnitude, reaction_magnitude, nodal_load_scale, 1e-12)
    equilibrium_error_pct = (
        float((residual_magnitude / ref_mag) * 100.0) if ref_mag > 1e-9 else 0.0
    )
    equilibrium_balanced = bool(equilibrium_error_pct < 1.0)
    applied_moment, residual_moment, moment_equilibrium_error_pct = (
        compute_moment_equilibrium(
            eq_coords, external_nodal_force, reaction_moment,
            sum(row["resultant_moment_nmm"] for row in support_reactions),
        )
    )

    # Factor of Safety calculation
    yield_strength = 0.0
    if material is not None:
        try:
            yield_strength = float(
                material.get("yield_strength", material.get("yield_stress", 0.0)) or 0.0
            )
        except (TypeError, ValueError):
            yield_strength = 0.0

    safety_factor: np.ndarray | None = None
    min_safety_factor: float | None = None
    criterion = str((material or {}).get("failure_criterion") or "Von Mises (Ductile)")
    brittle = criterion.endswith("(Brittle)") and stress_tensor.ndim == 2 and stress_tensor.shape[0] == n_points
    if brittle:
        safety_factor, min_safety_factor = brittle_safety_factor(stress_tensor, material or {})
    elif yield_strength > 0.0 and vm.size:
        safety_factor = np.where(
            vm > 1e-12,
            np.clip(yield_strength / np.maximum(vm, 1e-12), 0.01, 100.0),
            100.0,
        )
        # Keep the reported scalar unclipped so severe overstress (< 0.01) or
        # large reserve (> 100) matches multi-part assembly summaries honestly.
        min_safety_factor = float(yield_strength / peak_vm) if peak_vm > 1e-12 else None

    peak_plastic_strain = (
        float(np.max(peeq_nodal)) if (peeq_nodal is not None and peeq_nodal.size) else None
    )
    peak_equiv_strain = (
        float(np.max(equiv_strain)) if (equiv_strain is not None and equiv_strain.size) else None
    )
    peak_stress_error_pct = (
        float(np.max(stress_error_pct))
        if (stress_error_pct is not None and stress_error_pct.size)
        else None
    )

    return {
        "type": "fea",
        "backend": "CalculiX",
        "mesh": mesh,
        "displacement": flat_disp,
        "stress": vm,
        "stress_tensor": stress_tensor,
        "strain_tensor": strain_tensor,
        "equiv_strain": equiv_strain,
        "peak_equiv_strain": peak_equiv_strain,
        "stress_error_pct": stress_error_pct,
        "peak_stress_error_pct": peak_stress_error_pct,
        "plastic_strain": peeq_nodal,
        "peak_plastic_strain": peak_plastic_strain,
        "safety_factor": safety_factor,
        "min_safety_factor": min_safety_factor,
        "safety_factor_basis": criterion if brittle else "Von Mises (Ductile)",
        "yield_strength": yield_strength,
        "applied_force": applied_force,
        "applied_magnitude": applied_magnitude,
        "reaction_force": reaction_force,
        "reaction_magnitude": reaction_magnitude,
        "residual_force": residual_force,
        "residual_magnitude": residual_magnitude,
        "equilibrium_error_pct": equilibrium_error_pct,
        "equilibrium_balanced": equilibrium_balanced,
        "applied_moment": applied_moment,
        "reaction_moment": reaction_moment,
        "residual_moment": residual_moment,
        "moment_residual_nmm": float(np.linalg.norm(residual_moment)),
        "moment_equilibrium_error_pct": moment_equilibrium_error_pct,
        "support_reactions": support_reactions,
        "ener_nodal": ener_nodal,
        "nodal_force": nodal_force,
        "reaction_node_ids": constrained_node_ids,
        "element_ener": elem_ener,
        "element_volumes": elem_vol,
        "strain_energy": total_strain_energy,
        "compliance": compliance,
        'compliance_method': compliance_method,
        "volume": total_volume,
        "peak_displacement": max_disp,
        "peak_stress_nodal": peak_vm,
        "stress_location": "nodal_extrapolated",
        "auto_deformation_scale": auto_scale,
        "deformation_scale": resolved_scale,
        "visualization_mode": visualization_mode,
    }
