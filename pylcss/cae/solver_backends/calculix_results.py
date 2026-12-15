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


def _node_constrained_axes(
    local_frame: tuple[np.ndarray, np.ndarray, list[int]],
) -> dict[int, np.ndarray]:
    """Map 0-based node id -> ``(3, k)`` matrix of constrained unit directions."""
    nodes0, bases, local_dofs = local_frame
    dofs = [int(d) for d in local_dofs if 0 <= int(d) <= 2]
    if not dofs or len(nodes0) == 0:
        return {}
    selected = bases[:, :, dofs]
    return {int(nid): selected[idx] for idx, nid in enumerate(nodes0.tolist())}


def _is_compression_only(constraint: dict) -> bool:
    kind = str(constraint.get("support_type") or constraint.get("type") or "").strip().lower()
    return kind in ("compression-only", "compression_only")


def compute_support_reactions(
    coords: np.ndarray,
    nodal_force: np.ndarray,
    external_nodal_force: np.ndarray | None,
    support_masks: list[tuple[Any, ...]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(per_support_rows, total_force, total_moment, combined_mask)``.

    Each entry in ``support_masks`` is either ``(name, stype, mask)`` (global
    Cartesian DOFs) or ``(name, stype, mask, local_frame)`` where
    ``local_frame = (nodes0, bases_Q, local_dofs)`` projects nodal reactions
    strictly onto the constrained local subspace (zeroing unconstrained local
    directions even when external loads act on the same or shared nodes).
    """
    n_points = int(coords.shape[0])
    combined = np.zeros((n_points, 3), dtype=bool)
    dof_owner_count = np.zeros((n_points, 3), dtype=int)
    node_local_axes: dict[int, list[np.ndarray]] = {}
    parsed_entries: list[tuple[str, str, np.ndarray, dict[int, np.ndarray] | None]] = []

    for entry in support_masks:
        name, stype, mask = entry[0], entry[1], entry[2]
        local_frame = entry[3] if len(entry) >= 4 else None
        if local_frame is not None:
            axes_map = _node_constrained_axes(local_frame)
            if axes_map:
                for nid, cols in axes_map.items():
                    node_local_axes.setdefault(nid, []).append(cols)
                    combined[nid] = True
            parsed_entries.append((name, stype, mask, axes_map))
        else:
            combined |= mask
            dof_owner_count += mask.astype(int)
            parsed_entries.append((name, stype, mask, None))

    ext = (
        external_nodal_force
        if external_nodal_force is not None and external_nodal_force.shape == (n_points, 3)
        else np.zeros((n_points, 3), dtype=float)
    )
    diff = nodal_force - ext
    net_nodal_rx = np.where(combined, diff, 0.0)

    # On any node with a local-frame (*TRANSFORM) constraint, project diff onto
    # the exact span of all constrained directions (global + local) at that node.
    if node_local_axes:
        eye3 = np.eye(3, dtype=float)
        global_masks = [mask for _, _, mask, amap in parsed_entries if amap is None]
        for nid, axis_list in node_local_axes.items():
            cols_list = list(axis_list)
            for gmask in global_masks:
                for d in range(3):
                    if gmask[nid, d]:
                        cols_list.append(eye3[:, d : d + 1])
            mat = np.hstack(cols_list)
            u, s, _vt = np.linalg.svd(mat, full_matrices=False)
            rank = int(np.count_nonzero(s > 1e-8))
            if rank >= 3:
                net_nodal_rx[nid] = diff[nid]
            elif rank > 0:
                basis = u[:, :rank]
                net_nodal_rx[nid] = basis @ (basis.T @ diff[nid])
            else:
                net_nodal_rx[nid] = 0.0

    total_force = net_nodal_rx.sum(axis=0)
    total_moment = np.cross(coords, net_nodal_rx).sum(axis=0)

    rows: list[dict[str, Any]] = []
    eye3 = np.eye(3, dtype=float)
    for idx_e, (name, stype, mask, axes_map) in enumerate(parsed_entries):
        if axes_map is not None:
            if not axes_map:
                continue
            local_rx = np.zeros((n_points, 3), dtype=float)
            node_indices = np.array(sorted(axes_map.keys()), dtype=int)
            for nid in node_indices.tolist():
                basis = axes_map[nid]
                local_rx[nid] = basis @ (basis.T @ diff[nid])
            shared = False
            for idx_o, (_on, _os, omask, omap) in enumerate(parsed_entries):
                if idx_o == idx_e:
                    continue
                for nid in node_indices.tolist():
                    basis = axes_map[nid]
                    if omap is not None:
                        obasis = omap.get(nid)
                        if obasis is not None and float(np.max(np.abs(basis.T @ obasis))) > 1e-6:
                            shared = True
                            break
                    elif omask[nid].any():
                        gcols = eye3[:, omask[nid]]
                        if float(np.max(np.abs(basis.T @ gcols))) > 1e-6:
                            shared = True
                            break
                if shared:
                    break
            centroid = coords[node_indices].mean(axis=0)
            node_count = int(node_indices.size)
        else:
            if not mask.any():
                continue
            shared = bool(np.any(mask & (dof_owner_count > 1)))
            if not shared and node_local_axes:
                for nid in np.flatnonzero(mask.any(axis=1)).tolist():
                    if nid in node_local_axes:
                        gcols = eye3[:, mask[nid]]
                        for obasis in node_local_axes[nid]:
                            if float(np.max(np.abs(gcols.T @ obasis))) > 1e-6:
                                shared = True
                                break
                    if shared:
                        break
            local_rx = np.where(mask, diff, 0.0)
            centroid = coords[mask.any(axis=1)].mean(axis=0)
            node_count = int(np.count_nonzero(mask.any(axis=1)))

        f_vec = local_rx.sum(axis=0)
        m_vec = np.cross(coords, local_rx).sum(axis=0)
        m_centroid = m_vec - np.cross(centroid, f_vec)
        rows.append(
            {
                "name": str(name or "Support"),
                "support_type": str(stype or "Fixed"),
                "node_count": node_count,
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
    if frd_node_ids.size < n_points or not np.array_equal(frd_node_ids[:n_points], np.arange(1, n_points + 1)):
        raise ValueError("CalculiX FRD node IDs do not match the analysis mesh.")
    if frd_node_ids.size > n_points:
        # Slice away auxiliary solver nodes (e.g., GAPUNI backing nodes, rigid-body ref/rot nodes)
        parsed = dict(parsed)
        # Gap backing nodes carry the reactions of compression-only supports.
        aux_nodes = parsed.get("nodes")
        aux_force = parsed.get("nodal_force")
        if (
            isinstance(aux_nodes, np.ndarray) and aux_nodes.shape[0] == frd_node_ids.size
            and isinstance(aux_force, np.ndarray) and aux_force.shape[0] == frd_node_ids.size
        ):
            parsed["aux_nodes"] = aux_nodes[n_points:]
            parsed["aux_nodal_force"] = aux_force[n_points:]
        parsed["node_ids"] = frd_node_ids[:n_points]
        for key in (
            "nodes", "displacement", "stress", "von_mises", "strain", "equiv_strain",
            "peeq", "nodal_force", "ener", "temperature", "heat_flux", "heat_flux_mag",
            "reaction_heat_flux", "displacement_imag", "stress_imag",
        ):
            val = parsed.get(key)
            if isinstance(val, np.ndarray) and val.shape[0] == frd_node_ids.size:
                parsed[key] = val[:n_points]
        if isinstance(parsed.get("contact_fields"), dict):
            parsed["contact_fields"] = {
                k: (v[:n_points] if isinstance(v, np.ndarray) and v.shape[0] == frd_node_ids.size else v)
                for k, v in parsed["contact_fields"].items()
            }
    result = static_result_from_fields(
        mesh, parsed, visualization_mode, warnings,
        deformation_scale=deformation_scale, analysis_type=analysis_type,
        constraints=constraints, loads=loads, material=material,
    )
    result.update(
        frd_file=str(frd_path),
        frd_steps=parsed.get("steps", []),
        increments=parsed.get("increments", []),
    )
    if parsed.get("temperature") is not None and np.asarray(parsed["temperature"]).size == n_points:
        result["temperature"] = parsed["temperature"]
    if parsed.get("heat_flux") is not None and np.asarray(parsed["heat_flux"]).shape == (n_points, 3):
        result["heat_flux"] = parsed["heat_flux"]
        result["heat_flux_mag"] = parsed["heat_flux_mag"]
    if parsed.get("reaction_heat_flux") is not None and np.asarray(parsed["reaction_heat_flux"]).size == n_points:
        result["reaction_heat_flux"] = parsed["reaction_heat_flux"]
    if parsed.get("displacement_imag") is not None and np.asarray(parsed["displacement_imag"]).shape == (n_points, 3):
        result["displacement_imag"] = parsed["displacement_imag"]
    if parsed.get("stress_imag") is not None and np.asarray(parsed["stress_imag"]).shape == (n_points, 6):
        result["stress_imag"] = parsed["stress_imag"]
    result.update(parsed.get("contact_fields") or {})
    dat_path = frd_path.with_suffix(".dat")
    if dat_path.is_file():
        from pylcss.cae.solver_backends.calculix_dat_reader import parse_calculix_dat

        result["dat_history"] = parse_calculix_dat(dat_path)
    return result


def support_reaction_summary(
    mesh: Any,
    constraints: list[dict] | None,
    loads: list[dict] | None,
    material: dict | None,
    *,
    disp_xyz: np.ndarray,
    nodal_force: np.ndarray,
    nonlinear: bool,
    warnings: list[str],
    aux_nodes: np.ndarray | None = None,
    aux_force: np.ndarray | None = None,
    frd_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reaction of every support of one mesh, from CalculiX nodal forces.

    Rigid supports react at their constrained DOFs (internal force less the
    external load there), elastic supports through their springs and
    compression-only supports at the backing nodes of their gaps
    (*aux_nodes*, *aux_force*: the FRD nodes after the mesh nodes).
    """
    n_points = int(np.asarray(mesh.p).shape[1])
    coords = np.asarray(mesh.p, dtype=float).T
    eq_coords = (coords + disp_xyz) if nonlinear else coords
    from pylcss.cae.solver_backends.calculix_deck import (
        constraint_transform_spec,
        elastic_support_reaction,
        elastic_support_springs,
        is_elastic_support,
        node_local_basis_matrices,
    )

    support_masks: list[tuple[Any, ...]] = []
    for idx_c, constraint in enumerate(constraints or [], start=1):
        if is_elastic_support(constraint) or _is_compression_only(constraint):
            continue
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
        selected_arr = np.asarray(selected, dtype=int)
        mask = np.zeros((n_points, 3), dtype=bool)
        local_frame = None
        if _is_transformed_constraint(constraint) and selected_arr.size:
            try:
                local_dofs, transform_spec = constraint_transform_spec(
                    constraint, geoms, f"Support {idx_c}"
                )
            except Exception:
                local_dofs, transform_spec = [0, 1, 2], None
            if transform_spec is not None:
                bases = node_local_basis_matrices(transform_spec, coords[selected_arr])
                local_frame = (selected_arr, bases, local_dofs)
                mask[selected_arr, :] = True
            else:
                dofs = np.asarray([d for d in local_dofs if 0 <= d <= 2], dtype=int)
                if dofs.size:
                    mask[np.ix_(selected_arr, dofs)] = True
        else:
            dofs = np.asarray(
                [int(d) for d in constraint.get("fixed_dofs", [0, 1, 2]) if 0 <= int(d) <= 2],
                dtype=int,
            )
            if selected_arr.size and dofs.size:
                mask[np.ix_(selected_arr, dofs)] = True
        sname = str(constraint.get("name") or f"Support {idx_c}")
        stype = str(constraint.get("support_type") or constraint.get("type") or "Fixed")
        if local_frame is not None:
            support_masks.append((sname, stype, mask, local_frame))
        else:
            support_masks.append((sname, stype, mask))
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
            deformed_coords=eq_coords if nonlinear else None,
        )
    support_reactions, reaction_force, reaction_moment, constrained_dofs = (
        compute_support_reactions(
            eq_coords, nodal_force, external_nodal_force, support_masks
        )
    )
    constrained_node_ids = np.flatnonzero(constrained_dofs.any(axis=1))
    # Elastic supports react through their springs: F = -k (u . n) n per node.

    for idx_c, constraint in enumerate(constraints or [], start=1):
        if not is_elastic_support(constraint):
            continue
        geoms = dict_geometries(constraint)
        node_ids = nodes_matching_geometries(mesh, geoms) + 1
        ky = float(constraint.get("foundation_stiffness_y", 0.0) or 0.0)
        kz = float(constraint.get("foundation_stiffness_z", 0.0) or 0.0)
        stiff_mode = str(constraint.get("stiffness_mode") or "Per Area")
        if ky > 0.0 or kz > 0.0 or stiff_mode == "Total":
            from pylcss.cae.solver_backends.calculix_deck import (
                _consistent_surface_force_weights,
                _surface_area_weights_from_mesh_selection,
            )

            w_map = (
                _consistent_surface_force_weights(mesh, node_ids, geoms)
                or _surface_area_weights_from_mesh_selection(geoms)
            )
            spring_nodes = np.asarray(node_ids, dtype=int) - 1
            w = np.array([max(float(w_map.get(int(n), 0.0)), 0.0) for n in spring_nodes], dtype=float)
            w_sum = float(w.sum())
            if w_sum <= 1e-16:
                scales = np.ones(len(spring_nodes), dtype=float) / max(len(spring_nodes), 1)
            else:
                scales = w if stiff_mode == "Per Area" else (w / w_sum)
            k_xyz = np.array([float(constraint.get("foundation_stiffness", 100.0)), ky, kz], dtype=float)
            spring_forces = np.zeros((eq_coords.shape[0], 3), dtype=float)
            spring_forces[spring_nodes] = -disp_xyz[spring_nodes] * (scales[:, None] * k_xyz[None, :])
        else:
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

    # Compression-only supports react through their gap elements; the fixed
    # backing node of each gap sits on its surface node and carries the force.
    for idx_c, constraint in enumerate(constraints or [], start=1):
        if not _is_compression_only(constraint):
            continue
        name = str(constraint.get("name") or f"Support {idx_c}")
        geoms = dict_geometries(constraint)
        support_nodes = np.asarray(nodes_matching_geometries(mesh, geoms) if geoms else [], dtype=int)
        gap_aux_nodes = np.asarray(aux_nodes if aux_nodes is not None else np.zeros((0, 3)), dtype=float).reshape(-1, 3)
        gap_aux_force = np.asarray(aux_force if aux_force is not None else np.zeros((0, 3)), dtype=float).reshape(-1, 3)
        if support_nodes.size == 0 or gap_aux_nodes.shape[0] == 0 or gap_aux_force.shape != gap_aux_nodes.shape:
            warnings.append(f"{name}: the reaction of the compression-only support is not available.")
            continue
        from scipy.spatial import cKDTree

        # Compare against the FRD's own (rounded) coordinates of the mesh nodes,
        # which carry the same rounding as those of the backing nodes.
        frd_coords = np.asarray(frd_coords if frd_coords is not None else coords, dtype=float).reshape(-1, 3)[:n_points]
        span = float(np.ptp(frd_coords, axis=0).max()) if frd_coords.size else 1.0
        distance, nearest = cKDTree(gap_aux_nodes).query(frd_coords[support_nodes])
        hit = distance <= 1e-6 * max(span, 1.0)
        if not np.any(hit):
            warnings.append(f"{name}: the reaction of the compression-only support is not available.")
            continue
        gap_forces = np.zeros((n_points, 3), dtype=float)
        gap_forces[support_nodes[hit]] = gap_aux_force[nearest[hit]]
        gap_nodes = support_nodes[hit]
        f_vec = gap_forces.sum(axis=0)
        m_vec = np.cross(eq_coords, gap_forces).sum(axis=0)
        centroid = eq_coords[gap_nodes].mean(axis=0)
        m_centroid = m_vec - np.cross(centroid, f_vec)
        reaction_force = reaction_force + f_vec
        reaction_moment = reaction_moment + m_vec
        support_reactions.append({
            "name": name,
            "support_type": "Compression-Only",
            "node_count": int(gap_nodes.size),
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

    return {
        "support_reactions": support_reactions,
        "reaction_force": reaction_force,
        "reaction_moment": reaction_moment,
        "constrained_dofs": constrained_dofs,
        "constrained_node_ids": constrained_node_ids,
        "external_nodal_force": external_nodal_force,
        "eq_coords": eq_coords,
    }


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
    if stress_error_pct is not None and not np.any(stress_error_pct) and np.any(vm_frd):
        # CalculiX writes zeros where it makes no estimate (linear
        # tetrahedra); a zero error would read as a converged mesh.
        stress_error_pct = None
    ener_nodal = ener_frd
    peeq_nodal = peeq_frd if peeq_frd.size else None
    nodal_force = force_frd

    coords = np.asarray(mesh.p, dtype=float).T
    reactions = support_reaction_summary(
        mesh, constraints, loads, material,
        disp_xyz=disp_xyz, nodal_force=nodal_force,
        nonlinear=analysis_type != "Linear", warnings=warnings,
        aux_nodes=parsed.get("aux_nodes"), aux_force=parsed.get("aux_nodal_force"),
        frd_coords=parsed.get("nodes"),
    )
    eq_coords = reactions["eq_coords"]
    support_reactions = reactions["support_reactions"]
    reaction_force = reactions["reaction_force"]
    reaction_moment = reactions["reaction_moment"]
    constrained_node_ids = reactions["constrained_node_ids"]
    external_nodal_force = reactions["external_nodal_force"]

    # Viewer expects flat (3*N,) reshaping to (3, N) with order='F'.
    flat_disp: np.ndarray = np.zeros(3 * n_points, dtype=float)
    flat_disp[0::3] = disp_xyz[:, 0]
    flat_disp[1::3] = disp_xyz[:, 1]
    flat_disp[2::3] = disp_xyz[:, 2]

    max_disp = float(np.max(np.linalg.norm(disp_xyz, axis=1))) if disp_xyz.size else 0.0
    peak_vm = float(np.max(vm)) if vm.size else 0.0

    # Element volumes (supports Tet4, Tet10, Hex8/20, Wedge6/15, and 2D elements).
    coords = np.asarray(mesh.p).T
    cell_blocks = getattr(mesh, "cell_blocks", None)
    if cell_blocks and not hasattr(mesh, "shell_thickness"):
        vol_parts: list[np.ndarray] = []
        ener_parts: list[np.ndarray] = []
        hex_tets = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))
        wedge_tets = ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))
        for ctype, conn in cell_blocks:
            arr = np.asarray(conn, dtype=int)
            cname = str(ctype).lower()
            if cname.startswith(("hex", "c3d8", "c3d20")):
                v = np.zeros(len(arr), dtype=float)
                for a, b, c, d in hex_tets:
                    pts_t = coords[arr[:, [a, b, c, d]]]
                    v += np.abs(np.linalg.det(pts_t[:, 1:] - pts_t[:, :1])) / 6.0
                vol_parts.append(v)
            elif cname.startswith(("wedge", "c3d6", "c3d15")):
                v = np.zeros(len(arr), dtype=float)
                for a, b, c, d in wedge_tets:
                    pts_t = coords[arr[:, [a, b, c, d]]]
                    v += np.abs(np.linalg.det(pts_t[:, 1:] - pts_t[:, :1])) / 6.0
                vol_parts.append(v)
            elif cname.startswith(("tetra", "c3d4", "c3d10")):
                corners = coords[arr[:, :4]]
                vol_parts.append(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0)
            else:
                # 2D elements: area * thickness
                t_2d = float(getattr(mesh, "plane_stress_thickness", 1.0) or 1.0)
                c0, c1, c2 = coords[arr[:, 0]], coords[arr[:, 1]], coords[arr[:, 2]]
                area = 0.5 * np.linalg.norm(np.cross(c1 - c0, c2 - c0), axis=1)
                if arr.shape[1] >= 4 and cname.startswith(("quad", "cps4", "cps8", "cpe4", "cpe8", "cax4", "cax8")):
                    c3 = coords[arr[:, 3]]
                    area += 0.5 * np.linalg.norm(np.cross(c2 - c0, c3 - c0), axis=1)
                vol_parts.append(area * t_2d)
            if ener_nodal.size:
                ener_parts.append(ener_nodal[arr].mean(axis=1))
            else:
                ener_parts.append(np.zeros(len(arr), dtype=float))
        elem_vol = np.concatenate(vol_parts) if vol_parts else np.zeros(0, dtype=float)
        elem_ener = np.concatenate(ener_parts) if ener_parts else np.zeros(0, dtype=float)
    else:
        quadratic_conn = tet10_connectivity(mesh)
        energy_conn = (
            quadratic_conn.T if quadratic_conn is not None else np.asarray(mesh.t).T[:, :4]
        ).astype(int)
        tets = energy_conn[:, :4]
        if quadratic_conn is None:
            corners = coords[tets]
            elem_vol = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.
        else:
            from .tet10_geometry import tet10_volumes
            elem_vol = tet10_volumes(coords, energy_conn)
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
        "displacement_xyz": disp_xyz,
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
