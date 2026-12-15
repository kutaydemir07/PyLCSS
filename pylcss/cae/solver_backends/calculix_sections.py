# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX shell, membrane, composite, beam, and truss decks (linear & nonlinear) and expanded results."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from .base import SolverBackendError
from .calculix_deck import (
    _GRAVITY_DIR_MAP,
    _aggregate_cload_lines,
    _el_file_outputs,
    _material_block,
    _step_header,
)
from .calculix_elements import emit_beam_section_cards, emit_shell_section_cards
from .calculix_materials import composite_failure_index
from .calculix_results import (
    _resolve_deformation_scale,
    brittle_safety_factor,
    compute_support_reactions,
)
from .frd_reader import read_frd
from .mesh import id_lines
from .selection import dict_geometries, nodes_matching_condition, nodes_matching_geometries


@dataclass
class SectionDeck:
    text: str
    element_type: str
    points: np.ndarray
    force: np.ndarray
    support_masks: list
    volume: float
    analysis_type: str = "Linear"


class ExpandedSectionMesh:
    def __init__(self, points, blocks):
        self.p = np.asarray(points, dtype=float).T
        self.cell_blocks = blocks
        width = max(cells.shape[1] for _, cells in blocks)
        self.t = np.concatenate([
            np.pad(cells, ((0, 0), (0, width - cells.shape[1])), mode="edge")
            for _, cells in blocks
        ]).T


def _scope_nodes(mesh, record):
    geometries = dict_geometries(record)
    if geometries:
        nodes = nodes_matching_geometries(mesh, geometries)
    else:
        condition = str(record.get("condition") or "").strip()
        nodes = nodes_matching_condition(mesh, condition) if condition else np.empty(0, dtype=int)
    if not nodes.size:
        raise SolverBackendError(f"{record.get('name') or 'Selection'} matched no analysis nodes.")
    return nodes


def _shell_integrals(points):
    """Return each node's tributary area and integral of the oriented normal."""
    count, width, _ = points.shape
    if width in (3, 6):
        c0, c1, c2 = points[:, 0], points[:, 1], points[:, 2]
        cross = np.cross(c1 - c0, c2 - c0)
        area_tri = 0.5 * np.linalg.norm(cross, axis=1)
        if width == 3:
            vec = cross / 6.0
            return np.repeat((area_tri / 3.0)[:, None], 3, axis=1), np.repeat(vec[:, None], 3, axis=1)
        # 6-node quadratic triangle: consistent weights (0, 0, 0, 1/3, 1/3, 1/3)
        area = np.zeros((count, 6))
        vectors = np.zeros((count, 6, 3))
        area[:, 3:] = (area_tri / 3.0)[:, None]
        vectors[:, 3:] = (cross / 6.0)[:, None, :]
        return area, vectors
    if width == 8:
        # 8-node serendipity quad: corner nodes are first 4, midside are 4..7
        c = points[:, :4]
        cross1 = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        cross2 = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0])
        total_vec = 0.5 * (cross1 + cross2)
        total_area = np.linalg.norm(total_vec, axis=1)
        # Consistent serendipity weights: -1/12 at corners, +1/3 at midsides (sum = 1)
        w = np.array([-1.0 / 12.0] * 4 + [1.0 / 3.0] * 4)
        return total_area[:, None] * w[None, :], total_vec[:, None, :] * w[None, :, None]
    sides = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    area = np.zeros((count, 4))
    vectors = np.zeros((count, 4, 3))
    for xi, eta in product((-1.0 / np.sqrt(3), 1.0 / np.sqrt(3)), repeat=2):
        a = 1.0 + xi * sides[:, 0]
        b = 1.0 + eta * sides[:, 1]
        shape = a * b / 4.0
        dx = (sides[:, 0] * b / 4.0) @ points
        dy = (sides[:, 1] * a / 4.0) @ points
        normal = np.cross(dx, dy)
        area += np.linalg.norm(normal, axis=1)[:, None] * shape
        vectors += shape[None, :, None] * normal[:, None]
    return area, vectors


def _beam_section_spec(beam_section) -> tuple[str, dict[str, Any], tuple[float, float, float], bool, bool]:
    """Normalize legacy tuple ``(width, height, axis)`` or rich beam dict."""
    if isinstance(beam_section, dict):
        profile = str(beam_section.get("profile") or "Rect")
        axis_raw = beam_section.get("orientation", "Y")
        if isinstance(axis_raw, str):
            direction = tuple(float(v) for v in np.eye(3)["XYZ".index(axis_raw.upper())])
        else:
            direction = tuple(float(v) for v in axis_raw[:3])
        truss = bool(beam_section.get("truss", False))
        reduced = bool(beam_section.get("reduced_integration", False))
        return profile, beam_section, direction, truss, reduced
    width, height, axis = beam_section
    direction = tuple(float(v) for v in np.eye(3)["XYZ".index(str(axis).upper())])
    return "Rect", {"width": width, "height": height}, direction, False, False


def _section_geometry(mesh, beam_section, points):
    if beam_section is not None:
        profile, params, direction, truss, reduced = _beam_section_spec(beam_section)
        cells = mesh.t.T
        n_per_el = cells.shape[1]
        quadratic = n_per_el == 3
        if quadratic:
            # Gmsh/meshio line3 is [end0, end1, mid]; CalculiX B32/B32R/T3D3 is [end0, mid, end1].
            cells = cells[:, [0, 2, 1]]
            p0, p1 = points[cells[:, 0]], points[cells[:, 2]]
        else:
            p0, p1 = points[cells[:, 0]], points[cells[:, 1]]
        tangent = p1 - p0
        lengths = np.linalg.norm(tangent, axis=1)
        if not truss and np.any(np.linalg.norm(np.cross(tangent, np.asarray(direction)), axis=1) <= 1e-8 * lengths):
            raise SolverBackendError("The beam section direction is parallel to an element. Choose a transverse axis.")
        # Cross-section area estimate for volume/weight bookkeeping
        if profile == "Circ":
            r = float(params.get("radius", 0.5 * float(params.get("width", 10.0))))
            area = np.pi * r * r
        elif profile == "Pipe":
            r = float(params.get("radius", 0.5 * float(params.get("width", 20.0))))
            t = float(params.get("wall_thickness", 2.0))
            area = np.pi * (r * r - (r - t) ** 2)
        elif profile == "Box":
            a, b, t = float(params.get("width", 20.0)), float(params.get("height", 20.0)), float(params.get("wall_thickness", 2.0))
            area = a * b - max(a - 2.0 * t, 0.0) * max(b - 2.0 * t, 0.0)
        elif profile in ("I-Beam", "L-Section", "T-Section", "General"):
            from .calculix_elements import _general_beam_properties
            area = _general_beam_properties(profile, params)[0]
        else:
            area = float(params.get("width", 10.0)) * float(params.get("height", 10.0))
        volume = np.repeat((lengths * area / n_per_el)[:, None], n_per_el, axis=1)
        section = emit_beam_section_cards("EALL", "MAT1", profile, params, direction, truss=truss)
        if truss:
            etype = "T3D3" if quadratic else "T3D2"
        elif quadratic:
            # CalculiX requires reduced integration (B32R) for PIPE, BOX, and GENERAL beam profiles.
            needs_reduced = reduced or profile in {"Pipe", "Box", "I-Beam", "L-Section", "T-Section", "General"}
            etype = "B32R" if needs_reduced else "B32"
        else:
            needs_reduced = reduced or profile in {"Pipe", "Box", "I-Beam", "L-Section", "T-Section", "General"}
            etype = "B31R" if needs_reduced else "B31"
        return [(etype, cells, volume, None)], section

    thickness = float(getattr(mesh, "shell_thickness", 1.0))
    offset = float(getattr(mesh, "shell_offset", 0.0) or 0.0)
    reduced = bool(getattr(mesh, "shell_reduced_integration", False))
    membrane = bool(getattr(mesh, "shell_membrane", False))
    composite_plies = getattr(mesh, "shell_composite_plies", None)
    if composite_plies:
        thickness = float(sum(float(p.get("thickness", 0.0)) for p in composite_plies))

    blocks = []
    # Support quadratic S6 / S8 / S8R meshes if stored on mesh
    tris6 = getattr(mesh, "shell_triangles6", None)
    quads8 = getattr(mesh, "shell_quads8", None)
    if (tris6 is not None and len(tris6)) or (quads8 is not None and len(quads8)):
        tri_name = "M3D6" if membrane else "S6"
        quad_name = "M3D8" if membrane else ("S8R" if reduced else "S8")
        for name, cells in ((tri_name, np.asarray(tris6, dtype=int) if tris6 is not None else np.empty((0, 6), dtype=int)),
                            (quad_name, np.asarray(quads8, dtype=int) if quads8 is not None else np.empty((0, 8), dtype=int))):
            if len(cells):
                area, vectors = _shell_integrals(points[cells])
                blocks.append((name, cells, area * thickness, vectors))
    else:
        quads = mesh.shell_quads
        triangular = np.ones(mesh.t.shape[1], dtype=bool)
        if mesh.shell_quad_triangles.size:
            triangular[mesh.shell_quad_triangles.ravel()] = False
        tri_name = "M3D3" if membrane else "S3"
        quad_name = "M3D4" if membrane else ("S4R" if reduced else "S4")
        for name, cells in ((tri_name, mesh.t.T[triangular]), (quad_name, quads)):
            if len(cells):
                area, vectors = _shell_integrals(points[cells])
                blocks.append((name, cells, area * thickness, vectors))

    section = emit_shell_section_cards(
        "EALL",
        "MAT1",
        thickness=thickness,
        offset=offset,
        composite_plies=composite_plies,
        membrane=membrane,
    )
    return blocks, section


def _force_weights(mesh, points, blocks, selected, entity):
    weights = np.zeros(len(points))
    membership = np.zeros(len(points), dtype=bool)
    membership[selected] = True
    if entity == "Edge":
        edge_parts = []
        for _, cells, _, _ in blocks:
            w = cells.shape[1]
            corners = cells[:, :3] if w == 6 else (cells[:, :4] if w == 8 else (cells[:, :2] if w == 3 else cells))
            edge_parts.append(np.stack((corners, np.roll(corners, -1, axis=1)), axis=2).reshape(-1, 2))
        edges = np.concatenate(edge_parts)
        edges = np.unique(np.sort(edges[membership[edges].all(axis=1)], axis=1), axis=0)
        lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        np.add.at(weights, edges, lengths[:, None] / 2.0)
    elif entity == "Face":
        for _, cells, volume, _ in blocks:
            mask = membership[cells].all(axis=1)
            np.add.at(weights, cells[mask], np.abs(volume[mask]))
    if not np.any(weights):
        weights[selected] = 1.0
    return weights / weights.sum()


def _shell_pressure_dload(mesh, points, blocks, load, block_offsets, surface_index):
    """Build native CalculiX ``*DLOAD`` shell pressure surface + equivalent nodal force."""
    from cadquery import Vector

    pressure_val = float(load["pressure"])
    force = np.zeros((len(points), 3))
    pos_el_ids: list[int] = []
    neg_el_ids: list[int] = []
    for face in dict_geometries(load):
        nodes = nodes_matching_geometries(mesh, [face])
        selected = np.zeros(len(points), dtype=bool)
        selected[nodes] = True
        count = 0
        for (name, cells, _, normals), el_offset in zip(blocks, block_offsets):
            mask = selected[cells].all(axis=1)
            local_indices = np.flatnonzero(mask)
            if not len(local_indices):
                continue
            scoped = cells[local_indices]
            count += len(scoped)
            vectors = normals[local_indices].copy()
            for idx_loc, (el_local, cell) in enumerate(zip(local_indices.tolist(), scoped)):
                el_id_1based = el_offset + el_local + 1
                sign_flip = 1.0
                if callable(getattr(face, "normalAt", None)):
                    normal = np.asarray(face.normalAt(Vector(*points[cell].mean(axis=0))).toTuple())
                    if np.dot(vectors[idx_loc].sum(axis=0), normal) < 0.0:
                        vectors[idx_loc] *= -1.0
                        sign_flip = -1.0
                # CalculiX shell P acts in positive element normal direction;
                # our inward pressure acts opposite the outward CAD face normal.
                if sign_flip > 0.0:
                    neg_el_ids.append(el_id_1based)
                else:
                    pos_el_ids.append(el_id_1based)
            np.add.at(force, scoped, -pressure_val * vectors)
        if not count:
            raise SolverBackendError(f"{load.get('name') or 'Pressure'} matched no shell elements.")

    elset_lines: list[str] = []
    dload_lines: list[str] = []
    if neg_el_ids:
        ename = f"SHPRESS_{surface_index}_N"
        elset_lines.append(f"*ELSET, ELSET={ename}")
        elset_lines.extend(id_lines(np.asarray(sorted(set(neg_el_ids)), dtype=int)))
        dload_lines.append(f"{ename}, P, {-pressure_val:.12g}")
    if pos_el_ids:
        ename = f"SHPRESS_{surface_index}_P"
        elset_lines.append(f"*ELSET, ELSET={ename}")
        elset_lines.extend(id_lines(np.asarray(sorted(set(pos_el_ids)), dtype=int)))
        dload_lines.append(f"{ename}, P, {pressure_val:.12g}")
    return force, elset_lines, dload_lines


def make_section_deck(
    mesh,
    material,
    constraints,
    loads,
    beam_section=None,
    *,
    analysis_type: str = "Linear",
    step_controls: dict[str, Any] | None = None,
):
    from pylcss.cae.studies.conditions import AXIS_DIRECTIONS
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.asarray(mesh.p, dtype=float).T
    blocks, section = _section_geometry(mesh, beam_section, points)
    lines = ["*HEADING", f"PyLCSS structural sections ({analysis_type})", "*NODE"]
    lines.extend(f"{idx}, {x:.12g}, {y:.12g}, {z:.12g}" for idx, (x, y, z) in enumerate(points, 1))
    first = 1
    block_offsets: list[int] = []
    edges = []
    nodal_volume = np.zeros(len(points))
    for name, cells, volume, _ in blocks:
        block_offsets.append(first - 1)
        lines.append(f"*ELEMENT, TYPE={name}, ELSET=EALL")
        for index, conn in enumerate(cells, first):
            lines.append(f"{index}, " + ", ".join(str(int(node) + 1) for node in conn))
        first += len(cells)
        np.add.at(nodal_volume, cells, volume)
        edges.append(np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2))

    include_plasticity = analysis_type == "Nonlinear (Plastic)" and bool(material.get("plastic", True))
    lines.extend(
        _material_block(
            material,
            include_plasticity=include_plasticity,
            include_solid_section=False,
        )
    )
    lines.extend(section)

    boundary = {}
    masks = []
    for constraint in constraints:
        selected = _scope_nodes(mesh, constraint)
        fixed = constraint.get("support_type") == "Fixed"
        if (constraint.get("support_type") not in {"Fixed", "Pinned", "Displacement", "Symmetry X", "Symmetry Y", "Symmetry Z"}
                or constraint.get("cartesian_axes") is not None):
            raise SolverBackendError("Use Fixed, Pinned, Symmetry or global Displacement supports for shell and beam analyses.")
        values = np.zeros(6)
        if constraint.get("displacement") is not None:
            raw_d = np.asarray(constraint["displacement"], dtype=float).reshape(-1)
            values[: min(6, raw_d.size)] = raw_d[: min(6, raw_d.size)]
        if constraint.get("rotation") is not None:
            raw_r = np.asarray(constraint["rotation"], dtype=float).reshape(-1)
            values[3 : 3 + min(3, raw_r.size)] = raw_r[: min(3, raw_r.size)]
        stype = str(constraint.get("support_type") or "")
        if fixed:
            dofs = list(range(6))
        elif stype == "Symmetry X":
            dofs = [0, 4, 5]
        elif stype == "Symmetry Y":
            dofs = [1, 3, 5]
        elif stype == "Symmetry Z":
            dofs = [2, 3, 4]
        else:
            dofs = [int(d) for d in constraint["fixed_dofs"]]
        mask = np.zeros((len(points), 3), dtype=bool)
        trans_dofs = [dof for dof in dofs if dof < 3]
        if trans_dofs:
            mask[np.ix_(selected, trans_dofs)] = True
        masks.append((constraint.get("name"), constraint.get("support_type"), mask))
        for node, dof in product(selected, dofs):
            key = (int(node) + 1, dof + 1)
            prior = boundary.setdefault(key, values[dof])
            if not np.isclose(prior, values[dof], atol=1e-12, rtol=0.0):
                raise SolverBackendError("Conflicting constraints on a shell or beam node.")
    if not boundary:
        raise SolverBackendError("Add at least one support.")
    support_nodes = np.unique([node for node, _ in boundary])
    i, j = np.concatenate(edges).T
    connectivity = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(points), len(points))).tocsr()
    components, labels = connected_components(connectivity, directed=False)
    if len(np.unique(labels[support_nodes - 1])) != components:
        raise SolverBackendError("Each disconnected shell or beam component needs a support. Check shared CAD edges and endpoints.")

    force = np.zeros((len(points), 3))
    moment = np.zeros_like(force)
    dload_lines: list[str] = []
    surface_idx = 0
    for load in loads:
        kind = load["type"]
        if kind == "gravity":
            density = float(material.get("rho") or 0.0)
            if density <= 0.0:
                raise SolverBackendError("Gravity needs a positive material density.")
            direction = str(load["direction"]).strip().upper()
            dx, dy, dz = _GRAVITY_DIR_MAP[direction]
            accel = float(load["accel"])
            dload_lines.append(f"EALL, GRAV, {accel:.12g}, {dx:.1f}, {dy:.1f}, {dz:.1f}")
            force += density * nodal_volume[:, None] * accel * np.asarray(AXIS_DIRECTIONS[direction])
        elif kind == "pressure" and beam_section is None:
            surface_idx += 1
            p_force, p_elsets, p_dloads = _shell_pressure_dload(
                mesh, points, blocks, load, block_offsets, surface_idx
            )
            lines.extend(p_elsets)
            dload_lines.extend(p_dloads)
            force += p_force
        elif kind in {"force", "moment", "shell_edge_load"}:
            selected = _scope_nodes(mesh, load)
            weights = _force_weights(mesh, points, blocks, selected, load.get("selection_entity_type"))
            target = moment if kind == "moment" else force
            target += weights[:, None] * np.asarray(load["vector"], dtype=float)
        else:
            raise SolverBackendError(f"Load {kind!r} is unavailable for this element type.")
    load_records = {(int(node) + 1, int(dof) + 1 + offset): data[node, dof]
                    for data, offset in ((force if not dload_lines else np.zeros_like(force), 0),)
                    for node, dof in ()}
    # Separate nodal *CLOAD forces from native *DLOAD forces
    cload_force = np.zeros_like(force)
    for load in loads:
        if load["type"] in {"force", "shell_edge_load"}:
            selected = _scope_nodes(mesh, load)
            weights = _force_weights(mesh, points, blocks, selected, load.get("selection_entity_type"))
            cload_force += weights[:, None] * np.asarray(load["vector"], dtype=float)
    load_records = {
        (int(node) + 1, int(dof) + 1 + offset): data[node, dof]
        for data, offset in ((cload_force, 0), (moment, 3))
        for node, dof in zip(*np.nonzero(data))
    }
    if not load_records and not dload_lines and not any(boundary.values()):
        raise SolverBackendError("The shell or beam study has no effective loads or prescribed displacements.")
    lines.append("*NSET, NSET=SECTION_SUPPORTS")
    lines.extend(id_lines(support_nodes))
    lines.extend(_step_header(analysis_type, step_controls=step_controls))
    lines.append("*BOUNDARY")
    lines.extend(f"{node}, {dof}, {dof}, {value:.12g}" for (node, dof), value in sorted(boundary.items()))
    if load_records:
        lines.append("*CLOAD")
        lines.extend(_aggregate_cload_lines(load_records))
    if dload_lines:
        lines.append("*DLOAD")
        lines.extend(dload_lines)
    el_outs = "S, E, PEEQ" if include_plasticity else "S, E"
    lines.extend(("*NODE FILE, OUTPUT=3D", "U", "*EL FILE, OUTPUT=3D", el_outs,
                  "*NODE PRINT, NSET=SECTION_SUPPORTS", "RF", "*END STEP"))
    return SectionDeck(
        "\n".join(lines) + "\n",
        " + ".join(name for name, *_ in blocks),
        points,
        force,
        masks,
        float(nodal_volume.sum()),
        analysis_type=analysis_type,
    )


def _reference_forces(path, support_masks, node_count):
    forces = np.full((node_count, 3), np.nan)
    reading = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "forces (fx,fy,fz) for set SECTION_SUPPORTS" in line:
            reading = True
            forces[:] = np.nan  # Keep final increment forces
            continue
        columns = line.split()
        if reading and len(columns) == 4 and columns[0].isdigit():
            forces[int(columns[0]) - 1] = [float(value) for value in columns[1:]]
    supported = np.logical_or.reduce([mask.any(axis=1) for _, _, mask in support_masks])
    if not reading or not np.isfinite(forces[supported]).all():
        raise ValueError("CalculiX did not report valid support forces for the section model.")
    forces[~supported] = 0.0
    return forces


def section_result(deck, path, material, field, deformation_scale, warnings):
    req = ("DISP", "STRESS", "STRAIN")
    if deck.analysis_type == "Nonlinear (Plastic)" and material.get("plastic", True):
        req = req + ("PEEQ",)
    fields = read_frd(path, required_fields=req, read_section_elements=True)
    blocks = fields["cell_blocks"]
    if not blocks:
        raise ValueError("CalculiX did not output the expanded shell or beam elements.")
    mesh = ExpandedSectionMesh(fields["nodes"], blocks)
    displacement = fields["displacement"]
    stress = fields["von_mises"]
    if not (np.isfinite(displacement).all() and np.isfinite(stress).all()):
        raise ValueError("The section result contains non-finite stress or displacement.")
    peak_displacement = float(np.max(np.linalg.norm(displacement, axis=1)))
    peak_stress = float(stress.max())
    span = float(np.max(np.ptp(mesh.p, axis=1)))
    auto_scale = 0.08 * span / peak_displacement if peak_displacement > 1e-15 else 1.0
    actual_scale = _resolve_deformation_scale(deformation_scale, auto_scale, warnings)
    nodal_force = _reference_forces(path.with_suffix(".dat"), deck.support_masks, len(deck.points))
    reactions, reaction, _, constrained = compute_support_reactions(deck.points, nodal_force, deck.force, deck.support_masks)
    for row in reactions:
        for key in tuple(row):
            if key.startswith(("mx", "my", "mz", "resultant_moment")):
                del row[key]
    applied = deck.force.sum(axis=0)
    residual = applied + reaction
    reaction_scale = np.linalg.norm(np.where(constrained, nodal_force - deck.force, 0.0), axis=1).sum()
    force_error = float(np.linalg.norm(residual)) / max(
        float(np.linalg.norm(deck.force, axis=1).sum()), float(reaction_scale), 1e-8,
    ) * 100.0
    yield_strength = float(material.get("yield_strength") or 0.0)
    criterion = str(material.get("failure_criterion") or "Von Mises (Ductile)")
    safety_factor = min_safety = None
    composite_fi = None
    if criterion.endswith("(Brittle)"):
        safety_factor, min_safety = brittle_safety_factor(fields["stress"], material)
    elif criterion.endswith("(Composite)"):
        cname = criterion.replace(" (Composite)", "").strip()
        composite_fi, safety_factor = composite_failure_index(
            fields["stress"],
            material.get("composite_strengths") or {},
            criterion=cname,
            strain_tensor=fields.get("strain"),
        )
        peak_fi = float(np.max(composite_fi)) if composite_fi.size else 0.0
        min_safety = (1.0 / peak_fi) if peak_fi > 1e-12 else None
    elif yield_strength > 0.0 and peak_stress > 0.0:
        safety_factor = np.clip(yield_strength / np.maximum(stress, 1e-12), .01, 100.0)
        min_safety = yield_strength / peak_stress
    peeq = fields.get("peeq")
    peak_peeq = float(np.max(peeq)) if (peeq is not None and peeq.size) else None
    res = {
        "type": "fea", "mesh": mesh, "structural_elements": deck.element_type,
        "stress_location": "expanded_section", "stress": stress, "stress_tensor": fields["stress"],
        "strain_tensor": fields["strain"], "equiv_strain": fields["equiv_strain"],
        "plastic_strain": peeq if (peeq is not None and peeq.size) else None,
        "peak_plastic_strain": peak_peeq,
        "displacement": displacement.ravel(), "peak_displacement": peak_displacement,
        "peak_stress_nodal": peak_stress, "visualization_mode": field,
        "auto_deformation_scale": auto_scale, "deformation_scale": actual_scale,
        "volume": deck.volume, "yield_strength": yield_strength, "safety_factor": safety_factor,
        "min_safety_factor": min_safety, "safety_factor_basis": criterion,
        "applied_force": applied, "reaction_force": reaction, "residual_force": residual,
        "applied_magnitude": float(np.linalg.norm(applied)), "reaction_magnitude": float(np.linalg.norm(reaction)),
        "residual_magnitude": float(np.linalg.norm(residual)), "support_reactions": reactions,
        "equilibrium_error_pct": force_error, "equilibrium_balanced": force_error < 1.0,
        "increments": fields.get("increments", []),
    }
    if composite_fi is not None:
        res["composite_failure_index"] = composite_fi
        res["peak_composite_failure_index"] = float(np.max(composite_fi))
    return res
