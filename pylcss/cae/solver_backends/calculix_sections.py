# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Linear CalculiX shell and beam decks and their expanded results."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .base import SolverBackendError
from .calculix_deck import _aggregate_cload_lines, _material_block
from .calculix_results import _resolve_deformation_scale, brittle_safety_factor, compute_support_reactions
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


class ExpandedSectionMesh:
    def __init__(self, points, blocks):
        self.p = np.asarray(points, dtype=float).T
        self.cell_blocks = blocks
        width = max(cells.shape[1] for _, cells in blocks)
        # The typed blocks drive rendering, probing and export. t supplies a
        # common element count, including when shells contain both cell types.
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
    if width == 3:
        vector = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 6.0
        return np.repeat(np.linalg.norm(vector, axis=1)[:, None], 3, axis=1), np.repeat(vector[:, None], 3, axis=1)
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


def _section_geometry(mesh, beam_section, points):
    if beam_section is not None:
        width, height, axis = beam_section
        cells = mesh.t.T
        direction = np.eye(3)["XYZ".index(axis)]
        tangent = points[cells[:, 1]] - points[cells[:, 0]]
        lengths = np.linalg.norm(tangent, axis=1)
        if np.any(np.linalg.norm(np.cross(tangent, direction), axis=1) <= 1e-8 * lengths):
            raise SolverBackendError("The beam section direction is parallel to an element. Choose a transverse axis.")
        volume = np.repeat((lengths * width * height / 2.0)[:, None], 2, axis=1)
        section = [
            "*BEAM SECTION, ELSET=EALL, MATERIAL=MAT1, SECTION=RECT",
            f"{width:.12g}, {height:.12g}",
            ", ".join(str(int(v)) for v in direction),
        ]
        return [("B31", cells, volume, None)], section

    thickness = float(mesh.shell_thickness)
    quads = mesh.shell_quads
    triangular = np.ones(mesh.t.shape[1], dtype=bool)
    triangular[mesh.shell_quad_triangles.ravel()] = False
    blocks = []
    for name, cells in (("S3", mesh.t.T[triangular]), ("S4", quads)):
        if len(cells):
            area, vectors = _shell_integrals(points[cells])
            blocks.append((name, cells, area * thickness, vectors))
    return blocks, ["*SHELL SECTION, ELSET=EALL, MATERIAL=MAT1", f"{thickness:.12g}"]


def _force_weights(mesh, points, blocks, selected, entity):
    weights = np.zeros(len(points))
    membership = np.zeros(len(points), dtype=bool)
    membership[selected] = True
    if entity == "Edge":
        edges = np.concatenate([
            np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2)
            for _, cells, _, _ in blocks
        ])
        edges = np.unique(np.sort(edges[membership[edges].all(axis=1)], axis=1), axis=0)
        lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        np.add.at(weights, edges, lengths[:, None] / 2.0)
    elif entity == "Face":
        for _, cells, volume, _ in blocks:
            mask = membership[cells].all(axis=1)
            np.add.at(weights, cells[mask], volume[mask])
    if not np.any(weights):
        weights[selected] = 1.0
    return weights / weights.sum()


def _shell_pressure(mesh, points, blocks, load):
    from cadquery import Vector

    force = np.zeros((len(points), 3))
    for face in dict_geometries(load):
        nodes = nodes_matching_geometries(mesh, [face])
        selected = np.zeros(len(points), dtype=bool)
        selected[nodes] = True
        count = 0
        for _, cells, _, normals in blocks:
            mask = selected[cells].all(axis=1)
            scoped = cells[mask]
            count += len(scoped)
            vectors = normals[mask].copy()
            if len(scoped) and callable(getattr(face, "normalAt", None)):
                for index, cell in enumerate(scoped):
                    normal = np.asarray(face.normalAt(Vector(*points[cell].mean(axis=0))).toTuple())
                    if np.dot(vectors[index].sum(axis=0), normal) < 0.0:
                        vectors[index] *= -1.0
            np.add.at(force, scoped, -float(load["pressure"]) * vectors)
        if not count:
            raise SolverBackendError(f"{load.get('name') or 'Pressure'} matched no shell elements.")
    return force


def make_section_deck(mesh, material, constraints, loads, beam_section=None):
    from pylcss.cae.studies.conditions import AXIS_DIRECTIONS
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.asarray(mesh.p, dtype=float).T
    blocks, section = _section_geometry(mesh, beam_section, points)
    lines = ["*HEADING", "PyLCSS linear structural sections", "*NODE"]
    lines.extend(f"{idx}, {x:.12g}, {y:.12g}, {z:.12g}" for idx, (x, y, z) in enumerate(points, 1))
    first = 1
    edges = []
    nodal_volume = np.zeros(len(points))
    for name, cells, volume, _ in blocks:
        lines.append(f"*ELEMENT, TYPE={name}, ELSET=EALL")
        for index, conn in enumerate(cells, first):
            lines.append(f"{index}, " + ", ".join(str(int(node) + 1) for node in conn))
        first += len(cells)
        np.add.at(nodal_volume, cells, volume)
        edges.append(np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2))
    lines.extend(_material_block(material, include_solid_section=False))
    lines.extend(section)

    boundary = {}
    masks = []
    for constraint in constraints:
        selected = _scope_nodes(mesh, constraint)
        fixed = constraint.get("support_type") == "Fixed"
        if (constraint.get("support_type") not in {"Fixed", "Pinned", "Displacement"}
                or constraint.get("cartesian_axes") is not None):
            raise SolverBackendError("Use Fixed, Pinned or global Displacement supports for shell and beam analyses.")
        values = np.zeros(6)
        if constraint.get("displacement") is not None:
            values[:3] = constraint["displacement"]
        dofs = list(range(6)) if fixed else constraint["fixed_dofs"]
        mask = np.zeros((len(points), 3), dtype=bool)
        mask[np.ix_(selected, [dof for dof in dofs if dof < 3])] = True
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
    for load in loads:
        kind = load["type"]
        if kind == "gravity":
            density = float(material.get("rho") or 0.0)
            if density <= 0.0:
                raise SolverBackendError("Gravity needs a positive material density.")
            force += density * nodal_volume[:, None] * float(load["accel"]) * AXIS_DIRECTIONS[load["direction"]]
        elif kind == "pressure" and beam_section is None:
            force += _shell_pressure(mesh, points, blocks, load)
        elif kind in {"force", "moment"}:
            selected = _scope_nodes(mesh, load)
            weights = _force_weights(mesh, points, blocks, selected, load.get("selection_entity_type"))
            target = moment if kind == "moment" else force
            target += weights[:, None] * np.asarray(load["vector"], dtype=float)
        else:
            raise SolverBackendError(f"Load {kind!r} is unavailable for this element type.")
    load_records = {(int(node) + 1, int(dof) + 1 + offset): data[node, dof]
                    for data, offset in ((force, 0), (moment, 3)) for node, dof in zip(*np.nonzero(data))}
    if not load_records and not any(boundary.values()):
        raise SolverBackendError("The shell or beam study has no effective loads or prescribed displacements.")
    lines.append("*NSET, NSET=SECTION_SUPPORTS")
    lines.extend(id_lines(support_nodes))
    lines.extend(("*STEP", "*STATIC", "*BOUNDARY"))
    lines.extend(f"{node}, {dof}, {dof}, {value:.12g}" for (node, dof), value in sorted(boundary.items()))
    if load_records:
        lines.append("*CLOAD")
        lines.extend(_aggregate_cload_lines(load_records))
    lines.extend(("*NODE FILE, OUTPUT=3D", "U", "*EL FILE, OUTPUT=3D", "S, E",
                  "*NODE PRINT, NSET=SECTION_SUPPORTS", "RF", "*END STEP"))
    return SectionDeck("\n".join(lines) + "\n", " + ".join(name for name, *_ in blocks), points,
                       force, masks, float(nodal_volume.sum()))


def _reference_forces(path, support_masks, node_count):
    forces = np.full((node_count, 3), np.nan)
    reading = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "forces (fx,fy,fz) for set SECTION_SUPPORTS" in line:
            reading = True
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
    fields = read_frd(path, required_fields=("DISP", "STRESS", "STRAIN"), read_section_elements=True)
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
    # RF on the reference geometry supplies translations. Rotational reaction
    # moments have their own section representation and are not inferred here.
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
    if criterion.endswith("(Brittle)"):
        safety_factor, min_safety = brittle_safety_factor(fields["stress"], material)
    elif yield_strength > 0.0 and peak_stress > 0.0:
        safety_factor = np.clip(yield_strength / np.maximum(stress, 1e-12), .01, 100.0)
        min_safety = yield_strength / peak_stress
    return {
        "type": "fea", "mesh": mesh, "structural_elements": deck.element_type,
        "stress_location": "expanded_section", "stress": stress, "stress_tensor": fields["stress"],
        "strain_tensor": fields["strain"], "equiv_strain": fields["equiv_strain"],
        "displacement": displacement.ravel(), "peak_displacement": peak_displacement,
        "peak_stress_nodal": peak_stress, "visualization_mode": field,
        "auto_deformation_scale": auto_scale, "deformation_scale": actual_scale,
        "volume": deck.volume, "yield_strength": yield_strength, "safety_factor": safety_factor,
        "min_safety_factor": min_safety, "safety_factor_basis": criterion,
        "applied_force": applied, "reaction_force": reaction, "residual_force": residual,
        "applied_magnitude": float(np.linalg.norm(applied)), "reaction_magnitude": float(np.linalg.norm(reaction)),
        "residual_magnitude": float(np.linalg.norm(residual)), "support_reactions": reactions,
        "equilibrium_error_pct": force_error, "equilibrium_balanced": force_error < 1.0,
    }
