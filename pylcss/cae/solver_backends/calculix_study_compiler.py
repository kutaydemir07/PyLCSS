# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Compile any PyLCSS FEA Study (multi-part, multi-step, multi-physics) into CalculiX decks and results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.calculix_assembly import CombinedMesh, PartLayout, _build_connections
from pylcss.cae.solver_backends.calculix_constraints import (
    csys_to_orientation_card,
    emit_coupling_constraint,
    emit_cyclic_symmetry,
    emit_linear_equations,
    emit_mechanical_joint,
    emit_point_mass_cards,
    emit_reference_point_nodes,
    emit_rigid_body_constraint,
    emit_three_axis_springs,
    emit_two_point_spring,
)
from pylcss.cae.solver_backends.calculix_deck import (
    _area_centroid,
    _consistent_surface_force_weights,
    _face_centroids_for_pairs,
    _force_load_nodal_vectors,
    _moment_load_nodal_vectors,
    _planar_face_normal,
    _surface_area_weights_from_mesh_selection,
    centrif_dload_line,
    constraint_transform_spec,
    elastic_support_deck_lines,
    elastic_support_springs,
    is_elastic_support,
    load_vector,
    node_local_basis_matrices,
    rotate_cloads_for_transforms,
    surface_node_normals,
)
from pylcss.cae.solver_backends.calculix_elements import (
    emit_gap_elements,
    map_cell_type_to_calculix,
)
from pylcss.cae.solver_backends.calculix_loads import (
    emit_body_force_dload,
    emit_body_temperature_load,
    emit_cflux,
    emit_convection_film,
    emit_dflux,
    emit_per_face_dload_pressures,
    emit_pretension_section,
    emit_radiation,
    emit_temperature_bc,
    evaluate_spatial_expression,
    hydrostatic_face_pressures,
    load_mapped_csv,
    map_csv_field_to_points,
)
from pylcss.cae.solver_backends.calculix_multistep import (
    AnalysisStepSpec,
    WearPart,
    build_multistep_deck,
    run_calculix_multistep,
    run_calculix_slip_wear,
)
from pylcss.cae.solver_backends.mesh import id_lines, mesh_to_tet4, mesh_to_tet10, tet10_connectivity
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    tet_face_sets_for_geometries,
)


ADVANCED_ANALYSIS_TYPES = frozenset({
    "Linear Buckling",
    "Heat Transfer",
    "Coupled Thermo-Mechanical",
    "Uncoupled Thermo-Mechanical",
    "Dynamic",
    "Modal Dynamic",
    "Steady-State Dynamics",
    "Complex Frequency",
    "Submodel",
    "Slip Wear",
    "Multi-Step",
})


# Step types in which a compression-only gap support must be nonlinear.
GAP_NONLINEAR_STEP_TYPES = frozenset({
    "Static", "Dynamic", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical", "Submodel", "Slip Wear",
})


def parse_step_targets(raw: Any) -> tuple[str, ...]:
    """Step names a support or load is limited to; empty means every step.

    ``"Step-2"`` or ``"Step-1, Step-3"`` (comma or semicolon separated).
    """
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        parts = [str(item) for item in raw]
    else:
        parts = str(raw).replace(";", ",").split(",")
    names: list[str] = []
    for part in parts:
        name = part.strip()
        if name and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    return tuple(names)


@dataclass
class StepFragment:
    """The step-level cards of one support or load.

    A fragment is written in every step it is active in. From the second step
    on each step resets the previous boundary conditions and loads with
    ``OP=NEW`` and writes the active fragments again, so a fragment limited to
    some steps is removed from the others, as in PrePoMax.
    """

    label: str
    targets: tuple[str, ...] = ()
    boundary_lines: list[str] = field(default_factory=list)
    boundary_blocks: list[list[str]] = field(default_factory=list)
    cload_totals: dict[tuple[int, int], float] = field(default_factory=dict)
    cload_blocks: list[list[str]] = field(default_factory=list)
    dload_lines: list[str] = field(default_factory=list)
    dload_blocks: list[list[str]] = field(default_factory=list)
    thermal_blocks: list[list[str]] = field(default_factory=list)
    submodel_bcs: list[dict[str, Any]] = field(default_factory=list)

    def active_in(self, step_name: str) -> bool:
        return not self.targets or step_name.casefold() in {t.casefold() for t in self.targets}


def assemble_step_fragments(
    fragments: list[StepFragment],
    node_transforms: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Merge fragments into the card lists of one ``AnalysisStepSpec``.

    Concentrated loads of several fragments on one node and DOF are summed
    into one ``*CLOAD`` line, as CalculiX replaces rather than adds them.
    """
    cload_totals: dict[tuple[int, int], float] = {}
    merged: dict[str, Any] = {
        "boundary_lines": [],
        "boundary_blocks": [],
        "cload_blocks": [],
        "dload_lines": [],
        "dload_blocks": [],
        "thermal_blocks": [],
        "submodel_bcs": [],
    }
    for frag in fragments:
        merged["boundary_lines"].extend(frag.boundary_lines)
        merged["boundary_blocks"].extend(frag.boundary_blocks)
        merged["cload_blocks"].extend(frag.cload_blocks)
        merged["dload_lines"].extend(frag.dload_lines)
        merged["dload_blocks"].extend(frag.dload_blocks)
        merged["thermal_blocks"].extend(frag.thermal_blocks)
        merged["submodel_bcs"].extend(frag.submodel_bcs)
        for key, value in frag.cload_totals.items():
            cload_totals[key] = cload_totals.get(key, 0.0) + float(value)
    rotate_cloads_for_transforms(cload_totals, node_transforms)
    merged["cload_lines"] = [
        f"{nid}, {dof}, {val:.12g}"
        for (nid, dof), val in sorted(cload_totals.items())
        if abs(val) > 1e-15
    ]
    return merged


def thermal_reset_keywords(fragments: list[StepFragment]) -> list[str]:
    """Thermal load keywords used by any fragment, for the ``OP=NEW`` resets."""
    keywords: list[str] = []
    for frag in fragments:
        for block in frag.thermal_blocks:
            if not block:
                continue
            keyword = str(block[0]).split(",")[0].strip().upper()
            if keyword.startswith("*") and keyword not in keywords:
                keywords.append(keyword)
    return keywords


# Steps whose nodal forces are in static balance, so a support reaction
# and the equilibrium of loads and reactions mean something.
REACTION_STEP_TYPES = frozenset({
    "Static", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical", "Submodel", "Slip Wear",
})


def attach_step_reactions(
    res: dict[str, Any],
    *,
    steps: list[Any],
    components: list[dict[str, Any]],
    part_kinds: list[str],
    node_offsets: list[int],
    n_mesh_nodes: int,
    materials: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    support_parts: list[int],
    support_fragments: list[StepFragment],
    loads: list[dict[str, Any]],
    load_parts: list[int],
    load_fragments: list[StepFragment],
) -> None:
    """Support reactions and force balance of every static increment.

    Each increment of a static step gets the reactions of the supports
    active in its step, from its own nodal forces and the loads of that
    step; the result shows those of its last such increment. Parts meshed
    with shells or beams are left out.
    """
    from pylcss.cae.solver_backends.calculix_results import support_reaction_summary

    increments = res.get("increments") or []
    all_nodes = res.get("nodes")
    if not increments or not isinstance(all_nodes, np.ndarray) or all_nodes.shape[0] < n_mesh_nodes:
        return
    aux_nodes = all_nodes[n_mesh_nodes:]
    skipped = [str(comp.get("name") or f"Part {i + 1}") for i, comp in enumerate(components) if part_kinds[i] != "solid"]
    # The FRD numbers its datasets, not the analysis steps; the converged
    # increments of the status file give the step of each total time.
    converged = [
        (float(row["total_time"]), int(row["step"]), float(row.get("step_time") or 0.0))
        for row in res.get("step_summary") or []
        if row.get("converged") and row.get("total_time") is not None and row.get("step") is not None
    ]

    def step_of(snap: dict[str, Any]) -> tuple[int, bool] | None:
        """Analysis step of a snapshot, and whether it ends that step."""
        if not converged:
            if len(increments) != len(steps):
                return None
            return int(snap.get("step", 1)), True
        time_value = float(snap.get("time", 0.0))
        gap, step_no, step_time = min(
            (abs(total - time_value), number, local) for total, number, local in converged
        )
        if gap > 1e-4 * max(1.0, abs(time_value)) or not 1 <= step_no <= len(steps):
            return None
        period = float(steps[step_no - 1].time_period or 1.0)
        return step_no, abs(step_time - period) <= 1e-4 * max(1.0, period)

    last: dict[str, Any] | None = None
    for snap in increments:
        located = step_of(snap)
        if located is None:
            continue
        step_no, step_end = located
        snap["analysis_step"] = step_no
        step = steps[step_no - 1]
        force = snap.get("nodal_force")
        disp = snap.get("displacement")
        if step.step_type not in REACTION_STEP_TYPES or force is None or disp is None:
            continue
        force = np.asarray(force, dtype=float)
        disp = np.asarray(disp, dtype=float)
        if force.shape[0] < n_mesh_nodes or disp.shape[0] < n_mesh_nodes:
            continue
        rows: list[dict[str, Any]] = []
        reaction = np.zeros(3)
        moment = np.zeros(3)
        applied = np.zeros(3)
        load_size = 0.0
        notes: list[str] = []
        ramped = any(
            str(ld.get("amplitude_name") or "").strip()
            for ld, frag in zip(loads, load_fragments) if frag.active_in(step.name)
        )
        for pidx, comp in enumerate(components):
            mesh = comp["mesh"]
            n_part = int(np.asarray(mesh.p).shape[1])
            if part_kinds[pidx] != "solid" or (pidx + 1 < len(node_offsets) and node_offsets[pidx + 1] - node_offsets[pidx] != n_part):
                continue
            part_supports = [
                sup for sup, part, frag in zip(supports, support_parts, support_fragments)
                if part == pidx and frag.active_in(step.name)
            ]
            if not part_supports:
                continue
            part_loads = [
                ld for ld, part, frag in zip(loads, load_parts, load_fragments)
                if part == pidx and frag.active_in(step.name)
            ]
            span = slice(node_offsets[pidx], node_offsets[pidx] + n_part)
            summary = support_reaction_summary(
                mesh, part_supports, part_loads, materials[pidx],
                disp_xyz=disp[span], nodal_force=force[span],
                nonlinear=bool(step.nlgeom), warnings=notes,
                aux_nodes=aux_nodes, aux_force=force[n_mesh_nodes:],
                frd_coords=all_nodes[span],
            )
            rows.extend(summary["support_reactions"])
            reaction += summary["reaction_force"]
            moment += summary["reaction_moment"]
            external = summary["external_nodal_force"]
            if external is not None and np.size(external):
                applied += external.sum(axis=0)
                load_size += float(np.linalg.norm(external, axis=1).sum())
        if not rows:
            continue
        snap.update(support_reactions=rows, reaction_force=reaction, reaction_moment=moment)
        # The loads of a step ramp over it (or follow an amplitude), so the
        # balance with the full loads holds only at its end, without amplitudes.
        if step_end and not ramped:
            reference = max(float(np.linalg.norm(applied)), float(np.linalg.norm(reaction)), load_size, 1e-12)
            snap.update(
                applied_force=applied,
                equilibrium_error_pct=float(np.linalg.norm(applied + reaction) / reference * 100.0)
                if reference > 1e-9 else 0.0,
            )
        last = snap
        for note in notes:
            if note not in res.setdefault("warnings", []):
                res["warnings"].append(note)
    if last is None:
        return
    for key in ("support_reactions", "reaction_force", "reaction_moment", "applied_force", "equilibrium_error_pct"):
        if key in last:
            res[key] = last[key]
    if "equilibrium_error_pct" in last:
        res["equilibrium_balanced"] = bool(last["equilibrium_error_pct"] < 1.0)
    if skipped:
        res.setdefault("warnings", []).append(
            f"Support reactions leave out the shell or beam parts {', '.join(skipped)}."
        )


def study_requires_multistep_compiler(study: Any, components: list[dict[str, Any]], loads: list[dict[str, Any]], supports: list[dict[str, Any]]) -> bool:
    """Return True when the study uses multi-physics, multi-step, or advanced model features."""
    atype = str(study.solver.get_property("analysis_type") or "Static Structural")
    if atype in ADVANCED_ANALYSIS_TYPES:
        return True
    if atype == "Modal" and (
        len(components) > 1
        or any(
            c.get("beam_section") is not None
            or hasattr(c["mesh"], "shell_thickness")
            or getattr(c["mesh"], "cell_blocks", None)
            for c in components
        )
    ):
        return True
    if getattr(study, "steps", None) or getattr(study, "constraints", None):
        return True
    if getattr(study, "amplitudes", None) or getattr(study, "keyword_edits", None):
        return True
    if getattr(study, "section_prints", None) or getattr(study, "history_outputs", None):
        return True
    if getattr(study, "initial_velocities", None) or getattr(study, "reference_points", None):
        return True
    if str(getattr(study, "model_space", "3D") or "3D") != "3D":
        return True
    if str(study.solver.get_property("output_format") or "ASCII") == "Binary":
        return True
    if any(
        str(ld.get("type") or "").lower() in {
            "bolt_pretension", "heat_flux", "concentrated_heat_flux",
            "heat_generation", "convection", "radiation",
        }
        for ld in loads
    ):
        return True
    if any(
        str(sp.get("support_type") or sp.get("type") or "").lower() in {
            "fixed temperature", "fixed_temperature", "submodel",
        }
        for sp in supports
    ):
        return True
    return False


def _extract_part_mesh_blocks(
    mesh: Any,
    *,
    model_space: str = "3D",
    beam_section: dict[str, Any] | None = None,
    warnings: list[str],
) -> tuple[np.ndarray, list[tuple[str, np.ndarray]], str]:
    """Extract ``(points (N,3), [(ccx_type, conn_0based), ...], section_kind)`` from any mesh."""
    pts = np.asarray(mesh.p, dtype=float).T
    if beam_section is not None or hasattr(mesh, "beam_cells"):
        cells = np.asarray(getattr(mesh, "beam_cells", mesh.t.T), dtype=int)
        quadratic = cells.shape[1] == 3
        if quadratic:
            cells = cells[:, [0, 2, 1]]
        truss = bool((beam_section or {}).get("truss", False))
        profile = str((beam_section or {}).get("profile") or "Rect")
        reduced = bool((beam_section or {}).get("reduced_integration", False)) or profile in {
            "Pipe", "Box", "I-Beam", "L-Section", "T-Section", "General"
        }
        etype = ("T3D3" if quadratic else "T3D2") if truss else (
            ("B32R" if reduced else "B32") if quadratic else ("B31R" if reduced else "B31")
        )
        return pts, [(etype, cells)], "beam"

    if hasattr(mesh, "shell_thickness"):
        reduced = bool(getattr(mesh, "shell_reduced_integration", getattr(mesh, "reduced_integration", False)))
        membrane = bool(getattr(mesh, "shell_membrane", getattr(mesh, "membrane", False)))
        blocks: list[tuple[str, np.ndarray]] = []
        tris6 = getattr(mesh, "shell_triangles6", None)
        quads8 = getattr(mesh, "shell_quads8", None)
        raw_blocks = getattr(mesh, "cell_blocks", None)
        if (tris6 is not None and len(tris6)) or (quads8 is not None and len(quads8)):
            if tris6 is not None and len(tris6):
                blocks.append(("M3D6" if membrane else "S6", np.asarray(tris6, dtype=int)))
            if quads8 is not None and len(quads8):
                blocks.append(("M3D8" if membrane else ("S8R" if reduced else "S8"), np.asarray(quads8, dtype=int)))
        elif raw_blocks:
            for ctype, conn in raw_blocks:
                ccx_t = map_cell_type_to_calculix(
                    ctype, model_space="3D", reduced_integration=reduced, membrane=membrane
                )
                blocks.append((ccx_t, np.asarray(conn, dtype=int)))
        else:
            quads = getattr(mesh, "shell_quads", None)
            if quads is not None and len(quads):
                blocks.append(("M3D4" if membrane else ("S4R" if reduced else "S4"), np.asarray(quads, dtype=int)))
            t_arr = np.asarray(mesh.t, dtype=int).T
            qtris = getattr(mesh, "shell_quad_triangles", np.array([], dtype=int))
            tri_mask = np.ones(len(t_arr), dtype=bool)
            if qtris is not None and np.asarray(qtris).size:
                tri_mask[np.asarray(qtris, dtype=int).ravel()] = False
            rem_tris = t_arr[tri_mask]
            if len(rem_tris):
                blocks.append(("M3D3" if membrane else "S3", rem_tris))
        return pts, blocks, "shell"

    raw_blocks = getattr(mesh, "cell_blocks", None)
    if raw_blocks:
        reduced = bool(getattr(mesh, "reduced_integration", False))
        incomp = bool(getattr(mesh, "incompatible_modes", False))
        mod_tet = str(getattr(mesh, "calculix_element_type", "") or "") == "C3D10T"
        mspace = str(getattr(mesh, "model_space", model_space) or model_space)
        blocks = []
        for ctype, conn in raw_blocks:
            ccx_t = (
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
            blocks.append((ccx_t, np.asarray(conn, dtype=int)))
        return pts, blocks, "solid"

    if tet10_connectivity(mesh) is not None:
        pts10, cells10 = mesh_to_tet10(mesh, warnings, check_jacobians=True)
        etype = str(getattr(mesh, "calculix_element_type", "") or "C3D10")
        return pts10, [(etype, cells10)], "solid"

    pts4, cells4 = mesh_to_tet4(mesh, warnings)
    return pts4, [("C3D4", cells4)], "solid"


def _resolve_part_index(cond: dict[str, Any], components: list[dict[str, Any]]) -> int:
    mesh_ref = cond.get("mesh")
    if mesh_ref is not None:
        for i, comp in enumerate(components):
            if comp["mesh"] is mesh_ref:
                return i
    pname = str(cond.get("part") or "")
    if pname:
        for i, comp in enumerate(components):
            if comp["name"] == pname:
                return i
    return 0


def _resolve_nodes_global(
    cond: dict[str, Any],
    components: list[dict[str, Any]],
    node_offsets: list[int],
    warnings: list[str],
    label: str,
) -> tuple[int, np.ndarray]:
    """Return ``(part_index, 1-based global node IDs)`` for a condition dict."""
    pidx = _resolve_part_index(cond, components)
    mesh = components[pidx]["mesh"]
    offset = node_offsets[pidx]
    geoms = dict_geometries(cond)
    condition = str(cond.get("condition") or "").strip()
    if geoms:
        local0 = nodes_matching_geometries(mesh, geoms)
    elif condition:
        local0 = nodes_matching_condition(mesh, condition, warnings, label=label)
    else:
        n_pts = int(np.asarray(mesh.p).shape[1])
        local0 = np.arange(n_pts, dtype=int)
    return pidx, (np.asarray(local0, dtype=int) + offset + 1)


def _resolve_faces_global(
    cond: dict[str, Any],
    components: list[dict[str, Any]],
    elem_offsets: list[int],
) -> tuple[int, list[tuple[int, int]]]:
    pidx = _resolve_part_index(cond, components)
    mesh = components[pidx]["mesh"]
    geoms = dict_geometries(cond)
    faces = tet_face_sets_for_geometries(mesh, geoms) if geoms else []
    eoff = elem_offsets[pidx]
    return pidx, [(int(eid) + eoff, int(fid)) for eid, fid in faces]


def compile_and_run_calculix_study(
    study: Any,
    components: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    settings: Any,
    cancel_callback: Any = None,
    job_name: str = "pylcss_calculix",
    *,
    contact_pairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compile and solve any multi-step / multi-physics PyLCSS FEA Study on CalculiX.

    ``contact_pairs`` are the pair overrides with their face selections resolved.
    """
    warnings: list[str] = []
    model_space = str(getattr(study, "model_space", "3D") or "3D")
    analysis_type = str(settings.get_property("analysis_type") or "Static Structural")
    binary_out = str(settings.get_property("output_format") or "ASCII") == "Binary"
    eq_solver = str(settings.get_property("equation_solver") or "Default")
    ctrl_dict = settings._parse_controls_dict() if hasattr(settings, "_parse_controls_dict") else {}

    # 1. Assemble all component meshes
    all_pts: list[np.ndarray] = []
    element_blocks: list[tuple[str, str, np.ndarray]] = []
    materials_spec: list[dict[str, Any]] = []
    node_offsets: list[int] = []
    elem_offsets: list[int] = []
    part_elsets: list[str] = []
    part_section_kinds: list[str] = []
    layouts: list[PartLayout] = []

    n_cursor = 0
    e_cursor = 0
    for idx, comp in enumerate(components, start=1):
        mesh = comp["mesh"]
        pts, blocks, sec_kind = _extract_part_mesh_blocks(
            mesh, model_space=model_space, beam_section=comp.get("beam_section"), warnings=warnings
        )
        elset = f"EL_P{idx}"
        node_offsets.append(n_cursor)
        elem_offsets.append(e_cursor)
        part_elsets.append(elset)
        part_section_kinds.append(sec_kind)
        all_pts.append(pts)

        n_el_part = 0
        for etype, conn in blocks:
            element_blocks.append((etype, elset, conn + n_cursor))
            n_el_part += int(conn.shape[0])

        mat = dict(comp["material"])
        mat["material_name"] = f"MAT_{idx}"
        mat["element_set"] = elset
        mat["section_kind"] = sec_kind
        if sec_kind == "shell":
            mat["shell_thickness"] = float(getattr(mesh, "shell_thickness", 1.0))
            mat["shell_offset"] = float(getattr(mesh, "shell_offset", 0.0) or 0.0)
            mat["membrane"] = bool(getattr(mesh, "shell_membrane", getattr(mesh, "membrane", False)))
            cplies = getattr(mesh, "shell_composite_plies", getattr(mesh, "composite_plies", None))
            if cplies:
                mat["composite_plies"] = list(cplies)
        elif sec_kind == "beam":
            bs = comp.get("beam_section") or {}
            mat["beam_profile"] = str(bs.get("profile") or "Rect")
            mat["beam_params"] = dict(bs)
            mat["beam_direction"] = tuple(bs.get("direction") or (0.0, 1.0, 0.0))
            mat["truss"] = bool(bs.get("truss", False))
        elif getattr(mesh, "plane_stress_thickness", None):
            mat["section_thickness"] = float(mesh.plane_stress_thickness)
        materials_spec.append(mat)

        # Build PartLayout when Tet mesh supports automatic assembly connections
        if sec_kind == "solid" and not getattr(mesh, "cell_blocks", None):
            layouts.append(
                PartLayout(
                    name=str(comp["name"]),
                    token=f"P{idx}",
                    mesh=mesh,
                    material=mat,
                    node_start=n_cursor,
                    node_count=int(pts.shape[0]),
                    element_start=e_cursor,
                    element_count=n_el_part,
                    element_set=elset,
                    surface_name=f"SURF_P{idx}",
                )
            )
        n_cursor += int(pts.shape[0])
        e_cursor += n_el_part

    combined_pts = np.vstack(all_pts)
    n_total_nodes = int(combined_pts.shape[0])
    next_node = n_total_nodes + 1
    next_elem = e_cursor + 1

    # Build combined mesh object for viewer compatibility
    if len(components) == 1:
        viewer_mesh = components[0]["mesh"]
    else:
        cell_arrs = [blk[2].T for blk in element_blocks if blk[2].shape[1] == element_blocks[0][2].shape[1]]
        viewer_mesh = CombinedMesh(combined_pts.T, np.hstack(cell_arrs) if cell_arrs else np.zeros((4, 0), dtype=int))

    extra_model_lines: list[str] = []
    node_sets: dict[str, np.ndarray] = {}
    surfaces: dict[str, list[tuple[int, int]]] = {}
    submodel_specs: list[dict[str, Any]] = []
    has_radiation = False
    has_contact = False
    conn_reports: list[dict[str, Any]] = []
    contact_sides: list[tuple[PartLayout, PartLayout, list[tuple[int, int]], float]] = []

    # 2. Automatic multi-part connections (ties / contact)
    if len(layouts) > 1:
        conn_mode = str(settings.get_property("assembly_connection") or "Automatic Bonded")
        contact_pairs = contact_pairs or []
        if conn_mode != "None (Disconnected)" or any(pair.get("type") != "None" for pair in contact_pairs):
            raw_tol = settings.get_property("connection_tolerance_mm")
            contact_options = settings.contact_options()
            conn_lines, conn_reports = _build_connections(
                layouts,
                tolerance=0.25 if raw_tol is None else float(raw_tol),
                connection_mode=conn_mode,
                warnings=warnings,
                contact_friction=float(settings.get_property("contact_friction") or 0.0),
                contact_stiffness=float(settings.get_property("contact_stiffness") or 0.0),
                contact_pairs=contact_pairs,
                contact_options=contact_options,
                contact_sides=contact_sides,
            )
            extra_model_lines.extend(conn_lines)
            has_contact = any(r.get("type") != "bonded_tie" for r in conn_reports)
            if has_contact and contact_options.thermal and not contact_options.gap_conductance > 0.0:
                warnings.append(
                    "No heat flows through the contact interfaces: the thermal gap conductance is off."
                )

    # 3. Coordinate Systems & Reference Points
    for cs in getattr(study, "coordinate_systems", ()) or ():
        cname = str(cs["name"]).replace(" ", "_")[:72]
        cs_payload = {
            "type": "Cylindrical" if str(cs.get("kind", "Cartesian")).lower().startswith("cyl") else "Rectangular",
            "origin": cs.get("origin", (0.0, 0.0, 0.0)),
            "axis": cs.get("axis", (0.0, 0.0, 1.0)),
            "axis_x": np.asarray(cs.get("p1", (1.0, 0.0, 0.0)), dtype=float) - np.asarray(cs.get("origin", (0.0, 0.0, 0.0)), dtype=float),
            "axis_y": np.asarray(cs.get("p2", (0.0, 1.0, 0.0)), dtype=float) - np.asarray(cs.get("origin", (0.0, 0.0, 0.0)), dtype=float),
        }
        extra_model_lines.extend(csys_to_orientation_card(cs_payload, cname))

    ref_point_nodes: dict[str, tuple[int, int]] = {}
    for rp in getattr(study, "reference_points", ()) or ():
        rp_lines, r_id, rot_id, next_node = emit_reference_point_nodes(
            tuple(rp.get("coords", (0.0, 0.0, 0.0))), next_node, with_rot_node=True
        )
        extra_model_lines.extend(rp_lines)
        ref_point_nodes[str(rp["name"])] = (r_id, int(rot_id or r_id))

    # 4. Study-level advanced constraints (Rigid Body, Couplings, Joints, Springs, Masses, Cyclic Sym, Equations)
    for c_idx, cst in enumerate(getattr(study, "constraints", ()) or (), start=1):
        ctype = str(cst.get("type") or "").strip()
        cname = str(cst.get("name") or f"CST_{c_idx}").replace(" ", "_")[:48]
        if ctype == "Rigid Body":
            _, nids = _resolve_nodes_global(cst, components, node_offsets, warnings, label=cname)
            rp_name = str(cst.get("ref_point") or "")
            if rp_name in ref_point_nodes:
                r_id, rot_id = ref_point_nodes[rp_name]
            else:
                center = tuple(cst.get("center") or combined_pts[nids - 1].mean(axis=0).tolist())
                rp_l, r_id, rot_id, next_node = emit_reference_point_nodes(center, next_node, with_rot_node=True)
                extra_model_lines.extend(rp_l)
                ref_point_nodes[cname] = (r_id, int(rot_id or r_id))
            extra_model_lines.extend(emit_rigid_body_constraint(nids, r_id, int(rot_id), set_name=f"RB_{c_idx}"))
        elif ctype in ("Kinematic Coupling", "Distributing Coupling"):
            _, faces = _resolve_faces_global(cst, components, elem_offsets)
            if not faces:
                raise SolverBackendError(f"Constraint {cname}: coupling requires a surface face selection.")
            sname = f"CSURF_{c_idx}"
            surfaces[sname] = faces
            rp_name = str(cst.get("ref_point") or "")
            if rp_name in ref_point_nodes:
                r_id, _ = ref_point_nodes[rp_name]
            else:
                center = tuple(cst.get("center") or (0.0, 0.0, 0.0))
                rp_l, r_id, _, next_node = emit_reference_point_nodes(center, next_node, with_rot_node=False)
                extra_model_lines.extend(rp_l)
                ref_point_nodes[cname] = (r_id, r_id)
            extra_model_lines.extend(
                emit_coupling_constraint(
                    sname,
                    r_id,
                    constraint_name=f"COUP_{c_idx}",
                    coupling_type="Kinematic" if "Kinematic" in ctype else "Distributing",
                    dofs=cst.get("dofs"),
                    orientation=cst.get("orientation"),
                )
            )
        elif ctype.endswith("Joint") or ctype in ("Hinge", "Ball", "Cylindrical", "Slider", "Weld"):
            jkind = ctype.replace(" Joint", "").strip()
            _, nids_a = _resolve_nodes_global(cst.get("side_a") or cst, components, node_offsets, warnings, label=f"{cname} A")
            _, nids_b = _resolve_nodes_global(cst.get("side_b") or cst, components, node_offsets, warnings, label=f"{cname} B")
            center = tuple(cst.get("center") or (0.5 * (combined_pts[nids_a - 1].mean(axis=0) + combined_pts[nids_b - 1].mean(axis=0))).tolist())
            axis = tuple(cst.get("axis") or (0.0, 0.0, 1.0))
            j_lines, next_node, next_elem = emit_mechanical_joint(
                joint_name=cname,
                joint_type=jkind,
                surf_a_nodes_1based=nids_a,
                surf_b_nodes_1based=nids_b,
                center=center,
                axis=axis,
                next_node_id=next_node,
                next_element_id=next_elem,
                formulation=str(cst.get("formulation") or "Rigid"),
                stiffness_trans=float(cst.get("stiffness_trans", 1e6)),
                stiffness_rot=float(cst.get("stiffness_rot", 1e6)),
            )
            extra_model_lines.extend(j_lines)
        elif ctype in ("Point Spring", "Surface Spring"):
            _, nids = _resolve_nodes_global(cst, components, node_offsets, warnings, label=cname)
            s_lines, next_elem = emit_three_axis_springs(
                nids,
                (float(cst.get("kx", 0.0)), float(cst.get("ky", 0.0)), float(cst.get("kz", 0.0))),
                elset_prefix=f"SPRC_{c_idx}",
                element_start=next_elem,
                stiffness_per_area=bool(cst.get("stiffness_per_area", False)),
            )
            extra_model_lines.extend(s_lines)
        elif ctype == "Two-Point Spring":
            sp_lines, next_elem = emit_two_point_spring(
                int(cst["node_a"]),
                int(cst["node_b"]),
                float(cst.get("stiffness", 100.0)),
                elset=f"SPR2_{c_idx}",
                element_id=next_elem,
                axial=bool(cst.get("axial", True)),
                dof_a=int(cst.get("dof_a", 1)),
                dof_b=int(cst.get("dof_b", 1)),
            )
            extra_model_lines.extend(sp_lines)
        elif ctype in ("Point Mass", "Surface Mass"):
            _, nids = _resolve_nodes_global(cst, components, node_offsets, warnings, label=cname)
            m_lines, next_elem = emit_point_mass_cards(
                nids.tolist(), float(cst.get("mass", 1e-3)), elset=f"MASS_{c_idx}", element_start=next_elem
            )
            extra_model_lines.extend(m_lines)
        elif ctype == "Cyclic Symmetry":
            _, faces_s = _resolve_faces_global(cst.get("slave") or {}, components, elem_offsets)
            _, faces_m = _resolve_faces_global(cst.get("master") or {}, components, elem_offsets)
            s_surf, m_surf = f"CYCS_{c_idx}", f"CYCM_{c_idx}"
            surfaces[s_surf] = faces_s
            surfaces[m_surf] = faces_m
            extra_model_lines.extend(
                emit_cyclic_symmetry(
                    name=cname,
                    slave_surface=s_surf,
                    master_surface=m_surf,
                    num_sectors=int(cst.get("num_sectors", 4)),
                    axis_point_a=tuple(cst.get("axis_point_a") or (0.0, 0.0, 0.0)),
                    axis_point_b=tuple(cst.get("axis_point_b") or (0.0, 0.0, 1.0)),
                    position_tolerance=cst.get("position_tolerance"),
                    harmonic_n=cst.get("harmonic_n"),
                )
            )
        elif ctype == "Linear Equation":
            extra_model_lines.extend(emit_linear_equations(cst.get("equations") or []))

    # 5. Compile Supports & Loads into one StepFragment each, written in the
    # steps its optional step_name (Target step) names, or in every step.
    fragments: list[StepFragment] = []
    support_parts: list[int] = []  # part of each support, for its reaction
    load_parts: list[int] = []
    transformed_nodes: set[int] = set()
    node_transforms: dict[int, np.ndarray] = {}
    # Global axes in which something other than contact holds each part.
    held_axes: list[set[int]] = [set() for _ in components]

    for idx, sup in enumerate(supports, start=1):
        pidx, nids = _resolve_nodes_global(sup, components, node_offsets, warnings, label=f"Support {idx}")
        mesh = components[pidx]["mesh"]
        geoms = dict_geometries(sup)
        stype_low = str(sup.get("support_type") or sup.get("type") or "").strip().lower()
        amp = str(sup.get("amplitude_name") or "").strip() or None
        set_name = f"BC_{idx}"
        sup_label = str(sup.get("name") or f"Support {idx}")
        frag = StepFragment(sup_label, parse_step_targets(sup.get("step_name")))
        fragments.append(frag)
        support_parts.append(pidx)

        if stype_low in ("fixed temperature", "fixed_temperature"):
            node_sets[set_name] = nids
            frag.boundary_blocks.append(emit_temperature_bc(set_name, float(sup.get("temperature", 20.0)), amplitude=amp))
            continue
        if stype_low in ("submodel", "compression-only", "compression_only") or is_elastic_support(sup):
            held_axes[pidx].update(range(3))
        if stype_low == "submodel":
            node_sets[set_name] = nids
            gfrd = str(sup.get("submodel_global_frd") or settings.get_property("submodel_global_frd") or "").strip()
            gstep = int(sup.get("submodel_step") or settings.get_property("submodel_step") or 1)
            if gfrd:
                submodel_specs.append({"type": "NODE", "global_frd": gfrd, "nset": set_name})
            frag.submodel_bcs.append({"nset": set_name, "global_step": gstep, "dof_start": 1, "dof_end": 3})
            continue
        if frag.targets and (stype_low in ("compression-only", "compression_only") or is_elastic_support(sup)):
            raise SolverBackendError(
                f"{sup_label}: a {sup.get('support_type') or 'spring'} support is made of gap or spring "
                "elements, which act in every step. Clear its Target step."
            )
        if stype_low in ("compression-only", "compression_only"):
            # Each node is held against moving along its own outward surface
            # normal, so a curved face (a bore, a dome) is supported as well
            # as a flat one.
            local_nids = nids - node_offsets[pidx]
            normals_by_node = surface_node_normals(mesh, local_nids, geoms)
            if normals_by_node:
                keep = np.array([int(n) - 1 in normals_by_node for n in local_nids], dtype=bool)
                if not np.all(keep):
                    warnings.append(
                        f"{sup_label}: {int((~keep).sum())} selected node(s) lie on no selected "
                        "boundary face and get no compression-only gap."
                    )
                gap_nids = nids[keep]
                gap_normals = np.array([normals_by_node[int(n) - 1] for n in local_nids[keep]])
            else:
                # Shell or node selection without boundary facets: one plane normal.
                normal = _planar_face_normal(geoms, sup_label, support="Compression-only")
                local_pts = np.asarray(mesh.p, dtype=float).T
                if float(np.dot(normal, local_pts[local_nids - 1].mean(axis=0) - local_pts.mean(axis=0))) < 0.0:
                    normal = -normal
                gap_nids = nids
                gap_normals = np.repeat(normal[None, :], len(nids), axis=0)
            gap_lines, gap_bcs, next_elem, next_node = emit_gap_elements(
                gap_nids.tolist(),
                gap_normals,
                elset=f"GAP_{idx}",
                element_start=next_elem,
                node_start=next_node,
                clearance=float(sup.get("gap_clearance", 0.0) or 0.0),
                spring_stiffness=float(sup.get("gap_spring_stiffness", 1e7) or 1e7),
                coords=np.asarray(mesh.p, dtype=float).T[np.asarray(gap_nids - node_offsets[pidx], dtype=int) - 1],
            )
            extra_model_lines.extend(gap_lines)
            frag.boundary_lines.extend(gap_bcs)
            continue
        if is_elastic_support(sup):
            local_nids = nids - node_offsets[pidx]
            springs = elastic_support_springs(mesh, local_nids, geoms, sup, f"Support {idx}")
            springs["nodes0"] = springs["nodes0"] + node_offsets[pidx]
            extra_model_lines.extend(elastic_support_deck_lines(springs, set_name, idx, next_elem))
            next_elem += int(springs["nodes0"].size)
            continue

        node_sets[set_name] = nids
        fixed_dofs, transform_spec = constraint_transform_spec(sup, geoms, f"Support {idx}")
        held_axes[pidx].update(fixed_dofs if transform_spec is None else range(3))
        if part_section_kinds[pidx] in ("shell", "beam"):
            if stype_low == "fixed":
                fixed_dofs = [0, 1, 2, 3, 4, 5]
            elif stype_low == "symmetry_x" or stype_low == "symmetry x":
                fixed_dofs = [0, 4, 5]
            elif stype_low == "symmetry_y" or stype_low == "symmetry y":
                fixed_dofs = [1, 3, 5]
            elif stype_low == "symmetry_z" or stype_low == "symmetry z":
                fixed_dofs = [2, 3, 4]
        if transform_spec is not None:
            kind, data = transform_spec
            extra_model_lines.extend([
                f"*TRANSFORM, NSET={set_name}, TYPE={kind}",
                ", ".join(f"{float(v):.12g}" for v in data),
            ])
            bases = node_local_basis_matrices(transform_spec, combined_pts[nids - 1])
            for nid1, b in zip(nids.tolist(), bases):
                node_transforms[int(nid1)] = b
            transformed_nodes.update(int(n) for n in nids)

        disp = sup.get("displacement")
        bc_entries: list[str] = []
        for dof in fixed_dofs:
            val = 0.0 if disp is None else float(disp[dof])
            bc_entries.append(f"{set_name}, {dof + 1}, {dof + 1}, {val:.12g}")
        if amp:
            frag.boundary_blocks.append([f"*BOUNDARY, AMPLITUDE={amp}", *bc_entries])
        else:
            frag.boundary_lines.extend(bc_entries)

    # Compile Loads
    pretension_defs: list[dict[str, Any]] = []

    for idx, ld in enumerate(loads, start=1):
        ltype = str(ld.get("type") or "force").strip().lower()
        amp = str(ld.get("amplitude_name") or "").strip() or None
        phase = float(ld.get("phase_deg", 0.0) or 0.0)
        pidx = _resolve_part_index(ld, components)
        mesh = components[pidx]["mesh"]
        noff = node_offsets[pidx]
        elset = part_elsets[pidx]
        load_label = str(ld.get("name") or f"Load {idx}")
        frag = StepFragment(load_label, parse_step_targets(ld.get("step_name")))
        fragments.append(frag)
        load_parts.append(pidx)
        # The loads below write into the fragment of this load.
        cload_totals = frag.cload_totals
        cload_blocks = frag.cload_blocks
        dload_lines = frag.dload_lines
        dload_blocks = frag.dload_blocks
        thermal_blocks = frag.thermal_blocks

        if ltype == "force":
            _, nids = _resolve_nodes_global(ld, components, node_offsets, warnings, label=f"Load {idx}")
            local_nids = nids - noff
            fvec = load_vector(ld)
            nmap, _ = _force_load_nodal_vectors(mesh, local_nids, dict_geometries(ld), fvec)
            if amp or abs(phase) > 1e-12:
                hdr = "*CLOAD" + (f", AMPLITUDE={amp}" if amp else "")
                if abs(phase) > 1e-12:
                    c_real = math.cos(math.radians(phase))
                    c_imag = math.sin(math.radians(phase))
                    blk_r = [hdr]
                    blk_i = [hdr + ", LOAD CASE=2"]
                    for ln0, vec in nmap.items():
                        gn1 = int(ln0) + noff + 1
                        for d in range(3):
                            if abs(vec[d]) > 1e-15:
                                blk_r.append(f"{gn1}, {d + 1}, {vec[d] * c_real:.12g}")
                                blk_i.append(f"{gn1}, {d + 1}, {vec[d] * c_imag:.12g}")
                    if len(blk_r) > 1:
                        cload_blocks.append(blk_r)
                    if len(blk_i) > 1:
                        cload_blocks.append(blk_i)
                else:
                    blk = [hdr]
                    for ln0, vec in nmap.items():
                        gn1 = int(ln0) + noff + 1
                        for d in range(3):
                            if abs(vec[d]) > 1e-15:
                                blk.append(f"{gn1}, {d + 1}, {vec[d]:.12g}")
                    if len(blk) > 1:
                        cload_blocks.append(blk)
            else:
                for ln0, vec in nmap.items():
                    gn1 = int(ln0) + noff + 1
                    for d in range(3):
                        if abs(vec[d]) > 1e-15:
                            cload_totals[(gn1, d + 1)] = cload_totals.get((gn1, d + 1), 0.0) + float(vec[d])
        elif ltype == "moment":
            _, nids = _resolve_nodes_global(ld, components, node_offsets, warnings, label=f"Moment {idx}")
            local_nids = nids - noff
            mvec = load_vector(ld)
            nmap = _moment_load_nodal_vectors(mesh, local_nids, dict_geometries(ld), mvec, idx, warnings=warnings)
            for ln0, vec in nmap.items():
                gn1 = int(ln0) + noff + 1
                for d in range(3):
                    if abs(vec[d]) > 1e-15:
                        cload_totals[(gn1, d + 1)] = cload_totals.get((gn1, d + 1), 0.0) + float(vec[d])
        elif ltype == "gravity":
            dmap = {"-X": (-1, 0, 0), "+X": (1, 0, 0), "-Y": (0, -1, 0), "+Y": (0, 1, 0), "-Z": (0, 0, -1), "+Z": (0, 0, 1)}
            dx, dy, dz = dmap.get(str(ld.get("direction", "-Y")).upper(), (0, -1, 0))
            line = f"{elset}, GRAV, {float(ld.get('accel', 9810.0)):.12g}, {dx:.1f}, {dy:.1f}, {dz:.1f}"
            if amp:
                dload_blocks.append([f"*DLOAD, AMPLITUDE={amp}", line])
            else:
                dload_lines.append(line)
        elif ltype == "rotational_velocity":
            line = centrif_dload_line(elset, ld)
            if amp:
                dload_blocks.append([f"*DLOAD, AMPLITUDE={amp}", line])
            else:
                dload_lines.append(line)
        elif ltype == "body_force":
            dload_blocks.append(emit_body_force_dload(elset, tuple(ld.get("vector") or (0, 0, 0)), amplitude=amp))
        elif ltype == "pressure":
            _, faces = _resolve_faces_global(ld, components, elem_offsets)
            if faces:
                sname = f"PRESS_{idx}"
                surfaces[sname] = faces
                line = f"{sname}, P, {float(ld.get('pressure', 0.0)):.12g}"
                if amp:
                    dload_blocks.append([f"*DLOAD, AMPLITUDE={amp}", line])
                else:
                    dload_lines.append(line)
        elif ltype in ("hydrostatic_pressure", "variable_pressure", "mapped_pressure"):
            _, faces_g = _resolve_faces_global(ld, components, elem_offsets)
            local_faces = [(eid - elem_offsets[pidx], fid) for eid, fid in faces_g]
            if local_faces:
                centroids = _face_centroids_for_pairs(mesh, local_faces)
                sign = float(ld.get("sign", 1.0) or 1.0)
                if ltype == "hydrostatic_pressure":
                    gvec = np.asarray(ld.get("gravity_dir", (0.0, -1.0, 0.0)), dtype=float)
                    p_vals = hydrostatic_face_pressures(
                        centroids,
                        fluid_density=float(ld.get("fluid_density", 1e-9)),
                        gravity_vector=tuple((gvec * float(ld.get("gravity_accel", 9810.0))).tolist()),
                        free_surface_point=tuple(ld.get("zero_level", (0.0, 0.0, 0.0))),
                    ) * sign
                elif ltype == "variable_pressure":
                    p_vals = evaluate_spatial_expression(str(ld.get("expression", "0.0")), centroids) * sign
                else:
                    src_pts, src_vals = load_mapped_csv(str(ld.get("csv_path") or ""))
                    p_vals = map_csv_field_to_points(src_pts, src_vals, centroids, power=float(ld.get("power", 2.0))) * sign
                dload_blocks.append(emit_per_face_dload_pressures(faces_g, p_vals, amplitude=amp))
        elif ltype == "bolt_pretension":
            if frag.targets:
                raise SolverBackendError(
                    f"{load_label}: a bolt pre-tension acts from the first step and is locked "
                    "from its lock step. Clear its Target step and set the lock step instead."
                )
            _, faces = _resolve_faces_global(ld, components, elem_offsets)
            sname = f"PRET_{idx}"
            surfaces[sname] = faces
            pt_nid = next_node
            next_node += 1
            extra_model_lines.extend(
                emit_pretension_section(
                    surface_name=sname,
                    pretension_node_id=pt_nid,
                    normal=tuple(ld.get("axis") or (0.0, 0.0, 1.0)),
                )
            )
            pretension_defs.append({
                "node_id": pt_nid,
                "force": float(ld.get("force", 1000.0)),
                "lock_step": int(ld.get("lock_step", 2)),
                "amplitude": amp,
            })
        elif ltype == "body_temperature":
            if dict_geometries(ld):
                _, nids = _resolve_nodes_global(ld, components, node_offsets, warnings, label=f"Temp {idx}")
                tset = f"TSET_{idx}"
                node_sets[tset] = nids
            else:
                tset = "NALL"
            thermal_blocks.append(emit_body_temperature_load(tset, float(ld.get("temperature", 100.0)), amplitude=amp))
        elif ltype == "heat_flux":
            _, faces = _resolve_faces_global(ld, components, elem_offsets)
            if faces:
                thermal_blocks.append(emit_dflux(faces, float(ld.get("magnitude", 0.0)), body_heat=False, amplitude=amp))
        elif ltype == "concentrated_heat_flux":
            _, nids = _resolve_nodes_global(ld, components, node_offsets, warnings, label=f"CFlux {idx}")
            thermal_blocks.append(emit_cflux(nids, float(ld.get("magnitude", 0.0)), amplitude=amp))
        elif ltype == "heat_generation":
            thermal_blocks.append(emit_dflux(elset, float(ld.get("magnitude", 0.0)), body_heat=True, amplitude=amp))
        elif ltype == "convection":
            _, faces = _resolve_faces_global(ld, components, elem_offsets)
            if faces:
                thermal_blocks.append(
                    emit_convection_film(
                        faces, float(ld.get("sink_temperature", 20.0)), float(ld.get("film_coefficient", 1e-5)), amplitude=amp
                    )
                )
        elif ltype == "radiation":
            has_radiation = True
            _, faces = _resolve_faces_global(ld, components, elem_offsets)
            if faces:
                thermal_blocks.append(
                    emit_radiation(
                        faces, float(ld.get("ambient_temperature", 20.0)), float(ld.get("emissivity", 0.8)), amplitude=amp
                    )
                )

    # Every support and load, for an analysis of one step (and the first
    # step of a script-defined sequence that carries no step names).
    all_cards = assemble_step_fragments(fragments, node_transforms)
    base_bc_lines = all_cards["boundary_lines"]
    base_bc_blocks = all_cards["boundary_blocks"]
    submodel_bcs = all_cards["submodel_bcs"]
    cload_lines = all_cards["cload_lines"]
    cload_blocks = all_cards["cload_blocks"]
    dload_lines = all_cards["dload_lines"]
    dload_blocks = all_cards["dload_blocks"]
    thermal_blocks = all_cards["thermal_blocks"]

    # Section prints & history outputs from Study
    sec_prints: list[dict[str, Any]] = []
    for sp_idx, sp_def in enumerate(getattr(study, "section_prints", ()) or (), start=1):
        sname = str(sp_def.get("surface") or sp_def.get("name") or f"SECP_{sp_idx}").replace(" ", "_")[:72]
        if sname not in surfaces and sp_def.get("geometries"):
            _, faces = _resolve_faces_global(sp_def, components, elem_offsets)
            surfaces[sname] = faces
        sec_prints.append({"surface": sname, "name": str(sp_def.get("name") or sname), "keys": sp_def.get("keys") or ["SOF", "SOM", "SOAREA"]})

    node_prints = [h for h in (getattr(study, "history_outputs", ()) or ()) if h.get("kind") == "node"]
    elem_prints = [h for h in (getattr(study, "history_outputs", ()) or ()) if h.get("kind") == "element"]
    contact_prints = [h for h in (getattr(study, "history_outputs", ()) or ()) if h.get("kind") == "contact"]

    # 6. Build AnalysisStepSpec list
    # A GAPUNI gap opens and closes only in a nonlinear step; in a linear
    # one CalculiX keeps it closed, so it would also pull.
    has_gap = any(
        str(sup.get("support_type") or sup.get("type") or "").strip().lower() in ("compression-only", "compression_only")
        for sup in supports
    )
    steps: list[AnalysisStepSpec] = []
    raw_steps = list(getattr(study, "steps", None) or []) if analysis_type == "Multi-Step" else []
    if analysis_type == "Multi-Step" and not raw_steps:
        raise SolverBackendError(
            "The Multi-Step analysis has no steps. Add them under Solver > Steps."
        )
    if raw_steps:
        step_names = [str(sdef.get("name") or f"Step-{i}") for i, sdef in enumerate(raw_steps, start=1)]
        seen: set[str] = set()
        for name in step_names:
            if name.casefold() in seen:
                raise SolverBackendError(f"Two steps are named {name!r}; give every step its own name.")
            seen.add(name.casefold())
        for frag in fragments:
            unknown = [t for t in frag.targets if t.casefold() not in seen]
            if unknown:
                raise SolverBackendError(
                    f"{frag.label}: Target step {', '.join(repr(t) for t in unknown)} is not a step of "
                    f"this analysis. The steps are {', '.join(step_names)}."
                )
        reset_keywords = thermal_reset_keywords(fragments)
        for s_idx, sdef in enumerate(raw_steps, start=1):
            step_name = step_names[s_idx - 1]
            cards = assemble_step_fragments(
                [frag for frag in fragments if frag.active_in(step_name)], node_transforms
            )
            # A pre-tension pulls with its force until its lock step and is
            # locked at its length from then on.
            pt_actions = []
            for ptd in pretension_defs:
                if s_idx < ptd["lock_step"]:
                    pt_actions.append({"node_id": ptd["node_id"], "mode": "Force", "value": ptd["force"], "amplitude": ptd["amplitude"]})
                else:
                    pt_actions.append({"node_id": ptd["node_id"], "lock_fixed": True})
            step_type = str(sdef.get("step_type") or "Static")
            # A frequency or buckling step after the first one is taken about
            # the state the steps before it left.
            perturbation = bool(sdef.get("perturbation", s_idx > 1 and step_type in {"Modal", "Buckling"}))
            steps.append(
                AnalysisStepSpec(
                    name=step_name,
                    step_type=step_type,
                    nlgeom=bool(sdef.get("nlgeom", settings.get_property("large_deflection")))
                    or (has_gap and step_type in GAP_NONLINEAR_STEP_TYPES),
                    perturbation=perturbation,
                    steady_state=bool(sdef.get("steady_state", settings.get_property("steady_state"))),
                    time_period=float(sdef.get("time_period", settings.get_property("time_period") or 1.0)),
                    initial_inc=float(sdef.get("initial_inc", settings.get_property("initial_increment") or 0.1)),
                    min_inc=float(sdef.get("min_inc", settings.get_property("min_increment") or 1e-5)),
                    max_inc=float(sdef.get("max_inc", settings.get_property("max_increment") or 1.0)),
                    max_increments=int(sdef.get("max_increments", settings.get_property("max_increments") or 200)),
                    direct=bool(sdef.get("direct", settings.get_property("direct_increment"))),
                    num_modes=int(sdef.get("num_modes", settings.get_property("num_modes") or 6)),
                    min_freq_hz=float(sdef.get("min_freq_hz", settings.get_property("min_frequency_hz") or 0.0)),
                    max_freq_hz=float(sdef.get("max_freq_hz", settings.get_property("max_frequency_hz") or 0.0)),
                    explicit=bool(sdef.get("explicit", settings.get_property("dynamic_explicit"))),
                    alpha=float(sdef.get("alpha", settings.get_property("dynamic_alpha") or -0.05)),
                    equation_solver=str(sdef.get("equation_solver") or eq_solver),
                    controls=sdef.get("controls") or ctrl_dict,
                    # From the second step on the previous cards are reset
                    # and the active ones written again (PrePoMax does the same).
                    op_mode=str(sdef.get("op_mode") or ("MOD" if s_idx == 1 else "NEW")),
                    reset_keywords=reset_keywords,
                    model_changes=list(sdef.get("model_changes") or []),
                    boundary_lines=list(sdef.get("boundary_lines") or cards["boundary_lines"]),
                    boundary_blocks=list(sdef.get("boundary_blocks") or cards["boundary_blocks"]),
                    cload_lines=list(sdef.get("cload_lines") or cards["cload_lines"]),
                    cload_blocks=list(sdef.get("cload_blocks") or cards["cload_blocks"]),
                    dload_lines=list(sdef.get("dload_lines") or cards["dload_lines"]),
                    dload_blocks=list(sdef.get("dload_blocks") or cards["dload_blocks"]),
                    thermal_blocks=list(sdef.get("thermal_blocks") or cards["thermal_blocks"]),
                    pretension_actions=pt_actions,
                    submodel_bcs=cards["submodel_bcs"],
                    binary_output=binary_out,
                    section_prints=sec_prints,
                    node_prints=node_prints,
                    element_prints=elem_prints,
                    contact_prints=contact_prints,
                )
            )
    else:
        targeted = [frag.label for frag in fragments if frag.targets]
        if targeted:
            warnings.append(
                f"Target step ignored for {', '.join(targeted)}: a {analysis_type} analysis has one "
                "step, and every support and load acts in it. Choose Multi-Step to stage them."
            )
        step_map = {
            "Static Structural": "Static",
            "Modal": "Modal",
            "Linear Buckling": "Buckling",
            "Heat Transfer": "Heat Transfer",
            "Coupled Thermo-Mechanical": "Coupled Thermo-Mechanical",
            "Uncoupled Thermo-Mechanical": "Uncoupled Thermo-Mechanical",
            "Dynamic": "Dynamic",
            "Modal Dynamic": "Modal Dynamic",
            "Steady-State Dynamics": "Steady-State Dynamics",
            "Complex Frequency": "Complex Frequency",
            "Submodel": "Submodel",
            "Slip Wear": "Slip Wear",
        }
        stype = step_map.get(analysis_type, "Static")
        if stype == "Modal" and bool(settings.get_property("prestressed_modal")):
            steps.append(
                AnalysisStepSpec(
                    name="Preload",
                    step_type="Static",
                    nlgeom=True,
                    boundary_lines=base_bc_lines,
                    boundary_blocks=base_bc_blocks,
                    cload_lines=cload_lines,
                    cload_blocks=cload_blocks,
                    dload_lines=dload_lines,
                    dload_blocks=dload_blocks,
                    thermal_blocks=thermal_blocks,
                    equation_solver=eq_solver,
                    controls=ctrl_dict,
                )
            )
            steps.append(
                AnalysisStepSpec(
                    name="PrestressedModal",
                    step_type="Modal",
                    perturbation=True,
                    num_modes=int(settings.get_property("num_modes") or 6),
                    min_freq_hz=float(settings.get_property("min_frequency_hz") or 0.0),
                    max_freq_hz=float(settings.get_property("max_frequency_hz") or 0.0),
                    equation_solver=eq_solver,
                )
            )
        else:
            md_zeta = float(settings.get_property("modal_damping_ratio") or 0.0)
            modal_damping = [(1, max(1, int(settings.get_property("num_modes") or 6)), md_zeta)] if md_zeta > 0.0 else []
            pt_actions = [
                {"node_id": ptd["node_id"], "mode": "Force", "value": ptd["force"], "amplitude": ptd["amplitude"]}
                for ptd in pretension_defs
            ]
            min_f = (
                float(settings.get_property("ssd_min_freq_hz") or 10.0)
                if stype == "Steady-State Dynamics"
                else float(settings.get_property("min_frequency_hz") or 0.0)
            )
            max_f = (
                float(settings.get_property("ssd_max_freq_hz") or 1000.0)
                if stype == "Steady-State Dynamics"
                else float(settings.get_property("max_frequency_hz") or 0.0)
            )
            steps.append(
                AnalysisStepSpec(
                    name=analysis_type.replace(" ", "_"),
                    step_type=stype,
                    nlgeom=bool(settings.get_property("large_deflection")) or has_contact
                    or (has_gap and stype in GAP_NONLINEAR_STEP_TYPES)
                    or any(bool(m.get("plastic")) for m in materials_spec),
                    steady_state=bool(settings.get_property("steady_state")),
                    time_period=float(settings.get_property("time_period") or 1.0),
                    initial_inc=float(settings.get_property("initial_increment") or 0.1),
                    min_inc=float(settings.get_property("min_increment") or 1e-5),
                    max_inc=float(settings.get_property("max_increment") or 1.0),
                    max_increments=int(settings.get_property("max_increments") or 200),
                    direct=bool(settings.get_property("direct_increment")),
                    num_modes=int(settings.get_property("num_modes") or 6),
                    min_freq_hz=min_f,
                    max_freq_hz=max_f,
                    explicit=bool(settings.get_property("dynamic_explicit")),
                    alpha=float(settings.get_property("dynamic_alpha") or -0.05),
                    modal_damping=modal_damping,
                    rayleigh_alpha=float(settings.get_property("rayleigh_alpha") or 0.0),
                    rayleigh_beta=float(settings.get_property("rayleigh_beta") or 0.0),
                    harmonic_points=int(settings.get_property("ssd_data_points") or 20),
                    harmonic_bias=float(settings.get_property("ssd_bias") or 3.0),
                    equation_solver=eq_solver,
                    controls=ctrl_dict,
                    boundary_lines=base_bc_lines,
                    boundary_blocks=base_bc_blocks,
                    cload_lines=cload_lines,
                    cload_blocks=cload_blocks,
                    dload_lines=dload_lines,
                    dload_blocks=dload_blocks,
                    thermal_blocks=thermal_blocks,
                    pretension_actions=pt_actions,
                    submodel_bcs=submodel_bcs,
                    binary_output=binary_out,
                    contact_outputs=["CDIS", "CSTR"] if stype == "Slip Wear" else [],
                    section_prints=sec_prints,
                    node_prints=node_prints,
                    element_prints=elem_prints,
                    contact_prints=contact_prints,
                )
            )
            if pretension_defs and stype == "Static":
                # Auto-add lock step if bolt pretension defined without custom steps
                steps.append(
                    AnalysisStepSpec(
                        name="Bolt_Lock",
                        step_type="Static",
                        nlgeom=steps[0].nlgeom,
                        pretension_actions=[{"node_id": ptd["node_id"], "lock_fixed": True} for ptd in pretension_defs],
                        binary_output=binary_out,
                    )
                )

    init_temp = getattr(study, "initial_temperature", None)
    if init_temp is None and (
        analysis_type in {"Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical"}
        or any(str(ld.get("type") or "").lower() == "body_temperature" for ld in loads)
    ):
        init_temp = 20.0

    # Initial velocities
    init_vels: list[dict[str, Any]] = []
    for iv in getattr(study, "initial_velocities", ()) or ():
        _, nids = _resolve_nodes_global(iv, components, node_offsets, warnings, label="Initial velocity")
        init_vels.append({
            "node_ids_1based": nids,
            "translational": iv.get("translational", (0.0, 0.0, 0.0)),
            "angular": iv.get("angular", (0.0, 0.0, 0.0)),
            "origin": iv.get("origin", (0.0, 0.0, 0.0)),
        })

    output_3d = any(k in {"shell", "beam"} for k in part_section_kinds)
    config = settings.run_config(job_name, cancel_callback)
    if bool(settings.get_property("allow_partial_results")):
        config.allow_partial_results = True

    def deck_for(points: np.ndarray) -> str:
        return build_multistep_deck(
            points=points,
            element_blocks=element_blocks,
            materials=materials_spec,
            steps=steps,
            heading=f"PyLCSS CalculiX ({analysis_type})",
            node_sets=node_sets,
            surfaces=surfaces,
            amplitudes=getattr(study, "amplitudes", None) or None,
            initial_temperature=("NALL", float(init_temp)) if init_temp is not None else None,
            initial_velocities=init_vels or None,
            physical_constants={"absolute_zero": -273.15, "stefan_boltzmann": 5.670374419e-11} if has_radiation else None,
            submodel_specs=submodel_specs or None,
            extra_model_lines=extra_model_lines or None,
            output_3d=output_3d,
            keyword_edits=getattr(study, "keyword_edits", None) or None,
        )

    if analysis_type == "Slip Wear":
        worn = [(slave, master, faces) for slave, master, faces, friction in contact_sides if friction > 0.0]
        index_of = {offset: index for index, offset in enumerate(node_offsets)}
        # Joints, couplings and springs may hold any part; bonds and other contacts hold the parts they join.
        if any("Mass" not in str(cst.get("type") or "") for cst in getattr(study, "constraints", ()) or ()):
            held_axes = [{0, 1, 2} for _ in components]
        for report in conn_reports:
            if report["type"] != "frictional_contact":
                for index, comp in enumerate(components):
                    if comp["name"] in (report["component_a"], report["component_b"]):
                        held_axes[index].update(range(3))
        coefficient, hardness, scale = (
            float(settings.get_property(name) or 0.0)
            for name in ("slip_wear_coeff", "slip_wear_hardness", "slip_wear_scale")
        )
        res = run_calculix_slip_wear(
            deck_builder=deck_for,
            points=combined_pts,
            element_blocks=element_blocks,
            interfaces=[
                (index_of[slave.node_start], index_of[master.node_start],
                 [(slave.element_start + el, fid) for el, fid in faces])
                for slave, master, faces in worn
            ],
            parts=[
                WearPart(str(comp["name"]), start, end - start, tuple(sorted({0, 1, 2} - held)))
                for comp, start, end, held in zip(
                    components, node_offsets, [*node_offsets[1:], n_total_nodes], held_axes
                )
            ],
            wear_rate=coefficient * scale / hardness if hardness > 0.0 else 0.0,
            cycles=int(settings.get_property("slip_wear_cycles") or 1),
            config=config,
            mesh=viewer_mesh,
            read_section_elements=output_3d,
        )
        names = ", ".join(dict.fromkeys(slave.name for slave, _master, _faces in worn))
        warnings.append(f"Slip Wear removes material from the contact surfaces of {names} only.")
    else:
        res = run_calculix_multistep(
            deck_for(combined_pts),
            config,
            mesh=viewer_mesh,
            read_section_elements=output_3d,
        )
    res["analysis_type"] = analysis_type
    res["visualization_mode"] = str(settings.get_property("visualization") or (
        "Temperature" if analysis_type == "Heat Transfer" else "Von Mises Stress"
    ))
    if "wear_depth" in res:
        res["visualization_mode"] = "Wear Depth"
    res.setdefault("warnings", []).extend(warnings)

    # Slice nodal fields to viewer mesh size if auxiliary solver nodes were added
    for key in (
        "stress", "temperature", "heat_flux_mag", "equiv_strain", "plastic_strain", "reaction_heat_flux",
        "contact_pressure_mpa", "contact_opening_mm", "contact_shear_mpa", "contact_slip_mm",
    ):
        val = res.get(key)
        if isinstance(val, np.ndarray) and val.shape[0] > n_total_nodes:
            res[key] = val[:n_total_nodes]
    for key in ("displacement_xyz", "stress_tensor", "strain_tensor", "heat_flux", "nodal_force", "displacement_imag", "stress_imag"):
        val = res.get(key)
        if isinstance(val, np.ndarray) and val.shape[0] > n_total_nodes:
            res[key] = val[:n_total_nodes]
    if isinstance(res.get("displacement_xyz"), np.ndarray) and res["displacement_xyz"].size:
        res["displacement"] = res["displacement_xyz"].ravel()

    # Outside a Multi-Step analysis every support and load acts in its one step.
    staged = analysis_type == "Multi-Step"
    step_fragments = fragments if staged else [StepFragment(frag.label) for frag in fragments]
    attach_step_reactions(
        res,
        steps=steps,
        components=components,
        part_kinds=part_section_kinds,
        node_offsets=node_offsets,
        n_mesh_nodes=n_total_nodes,
        materials=materials_spec,
        supports=supports,
        support_parts=support_parts,
        support_fragments=step_fragments[: len(supports)],
        loads=loads,
        load_parts=load_parts,
        load_fragments=step_fragments[len(supports):],
    )

    # Format modal / buckling mode shapes for viewer compatibility
    if analysis_type in {"Modal", "Linear Buckling"} and res.get("increments"):
        modes_list = []
        freqs = res.get("eigenvalues") or []
        bfacs = res.get("buckling_factors") or []
        for idx_m, inc in enumerate(res["increments"], start=1):
            d = inc.get("displacement")
            if d is None or not d.size:
                continue
            d_slice = d[:n_total_nodes]
            mag = np.linalg.norm(d_slice, axis=1)
            f_val = (
                float(bfacs[idx_m - 1]["factor"]) if (analysis_type == "Linear Buckling" and idx_m <= len(bfacs))
                else (float(freqs[idx_m - 1]["frequency_hz"]) if idx_m <= len(freqs) else float(inc.get("time", 0.0)))
            )
            modes_list.append({
                "mode": idx_m,
                "frequency_hz": f_val,
                "buckling_factor": f_val if analysis_type == "Linear Buckling" else None,
                "displacement": d_slice.ravel(),
                "displacement_xyz": d_slice,
                "magnitude": mag,
                "peak_displacement": float(np.max(mag)) if mag.size else 0.0,
            })
        if modes_list:
            res["modes"] = modes_list
            active_idx = max(0, min(int(settings.get_property("active_mode") or 1) - 1, len(modes_list) - 1))
            res["active_mode"] = active_idx + 1
            res["displacement"] = modes_list[active_idx]["displacement"]
            res["displacement_xyz"] = modes_list[active_idx]["displacement_xyz"]
            res["peak_displacement"] = modes_list[active_idx]["peak_displacement"]
            res["modal_frequencies_hz"] = [m["frequency_hz"] for m in modes_list]
    return res


__all__ = [
    "ADVANCED_ANALYSIS_TYPES",
    "compile_and_run_calculix_study",
    "study_requires_multistep_compiler",
]
