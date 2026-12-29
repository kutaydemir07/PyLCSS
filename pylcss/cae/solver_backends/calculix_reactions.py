# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Support reactions, and the balance of loads and reactions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_nodal_loads import equivalent_nodal_loads, load_nodes
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.calculix_study_supports import is_compression_only
from pylcss.cae.solver_backends.calculix_supports import (
    constraint_transform_spec,
    elastic_support_forces,
    is_elastic_support,
    node_local_basis_matrices,
)
from pylcss.cae.solver_backends.element_faces import exterior_faces
from pylcss.cae.solver_backends.plane_section import plane_section
from pylcss.cae.solver_backends.selection import dict_geometries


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


FORCE_KEYS = ("fx", "fy", "fz")
MOMENT_KEYS = ("mx", "my", "mz")
# Share of a held direction along the face above which a support resists sliding. The
# flat faces of a mesh turn by a few degrees from a round one.
_ALONG_FACE = 0.35


def reaction_row(
    name: Any, support_type: Any, coords: np.ndarray, forces: np.ndarray, node_count: int, centroid: np.ndarray,
    *, shared: bool = False,
) -> dict[str, Any]:
    """Force of one support and its moments about the global origin and about *centroid*."""
    force = forces.sum(axis=0)
    moment = np.cross(coords, forces).sum(axis=0)
    row = {
        "name": str(name or "Support"),
        "support_type": str(support_type or "Fixed"),
        "node_count": node_count,
        **dict(zip(FORCE_KEYS, force.tolist())),
        "resultant_n": float(np.linalg.norm(force)),
        "centroid": centroid.tolist(),
        "shared_dofs": shared,
    }
    _set_moment(row, moment)
    return row


def _set_moment(row: dict[str, Any], moment: np.ndarray) -> None:
    """Write the *moment* about the global origin, and the one about the centroid that follows."""
    central = moment - np.cross(row["centroid"], [row[key] for key in FORCE_KEYS])
    row.update(zip(MOMENT_KEYS, moment.tolist()))
    row.update(zip(("mx_centroid", "my_centroid", "mz_centroid"), central.tolist()))
    row["resultant_moment_nmm"] = float(np.linalg.norm(moment))
    row["resultant_moment_centroid_nmm"] = float(np.linalg.norm(central))


def compute_support_reactions(
    coords: np.ndarray,
    nodal_force: np.ndarray,
    external_nodal_force: np.ndarray | None,
    support_masks: list[tuple[Any, ...]],
    nodal_moment: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(per_support_rows, total_force, total_moment, nodal_reaction)``.

    Each entry in ``support_masks`` is either ``(name, stype, mask)`` (global
    Cartesian DOFs) or ``(name, stype, mask, local_frame)`` where
    ``local_frame = (nodes0, bases_Q, local_dofs)`` projects nodal reactions
    strictly onto the constrained local subspace (zeroing unconstrained local
    directions even when external loads act on the same or shared nodes).
    *nodal_moment* are the moments at the nodes of a shell or beam, which a
    fixed support and a symmetry plane carry.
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
    held = np.zeros(n_points, dtype=bool)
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

        row = reaction_row(name, stype, coords, local_rx, node_count, centroid, shared=shared)
        if nodal_moment is not None and str(stype).lower().startswith(("fixed", "symmetry")):
            holding = mask.any(axis=1)
            _set_moment(row, nodal_moment[holding].sum(axis=0) + [row[key] for key in MOMENT_KEYS])
            held |= holding
        rows.append(row)
    if nodal_moment is not None:
        total_moment = total_moment + nodal_moment[held].sum(axis=0)
    return rows, total_force, total_moment, net_nodal_rx


def loaded_support_nodes(mesh: Any, support_masks: list[tuple[Any, ...]], reaction: np.ndarray) -> dict[str, np.ndarray]:
    """Nodes of the supports that carry load, by what they hold.

    ``faces`` lie on supported faces, ``sliding`` are those of them that every
    support leaves free along the face, and ``lines`` belong to a support without
    a face, such as an edge or a point. *support_masks* and the nodal *reaction*
    are those of ``compute_support_reactions``.
    """
    points = np.asarray(mesh.p, dtype=float).T
    size = np.linalg.norm(reaction, axis=1)
    faces, fixed, lines = np.zeros((3, len(points)), dtype=bool)
    for entry in support_masks:
        held = entry[2].any(axis=1)
        if size[held].sum() <= 1e-4 * size.sum():
            continue  # It only stops a rigid motion.
        # Projection of every node's motion onto the held directions.
        projection = np.zeros((len(points), 3, 3))
        if len(entry) >= 4:
            nodes, bases, held_axes = entry[3]
            axes = bases[:, :, [axis for axis in held_axes if 0 <= axis <= 2]]
            projection[nodes] = axes @ axes.transpose(0, 2, 1)
        else:
            projection[:, range(3), range(3)] = entry[2]
        on_face = np.zeros(len(points), dtype=bool)
        for group in exterior_faces(mesh, held):
            corners = group.nodes[:, :group.corner_count]
            on_face[corners] = True
            normals = group.quadrature(points)[1].sum(axis=1)
            normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-30)[:, None]
            along = np.eye(3) - normals[:, :, None] * normals[:, None, :]
            size_along = np.abs(along[:, None] @ projection[corners]).max(axis=(2, 3))
            fixed[corners[size_along > _ALONG_FACE]] = True
        faces |= on_face
        if not on_face.any():
            lines |= held
    return {
        "faces": np.flatnonzero(faces), "sliding": np.flatnonzero(faces & ~fixed), "lines": np.flatnonzero(lines),
    }


def force_round_off(material: dict | None, strain: np.ndarray | None, volume: float) -> float:
    """Force (N) below which a sum of nodal forces is round-off.

    One millionth of the force that the largest strain needs across the part.
    A part that expands freely has strains but neither loads nor reactions:
    without this floor the balance divides one round-off sum by another.
    """
    if strain is None or not np.size(strain):
        return 0.0
    modulus = float((material or {}).get("E") or 0.0)
    return 1e-6 * modulus * float(np.max(np.abs(strain))) * max(float(volume), 0.0) ** (2.0 / 3.0)


def support_reaction_summary(
    mesh: Any,
    supports: list[dict[str, Any]],
    *,
    disp_xyz: np.ndarray,
    nodal_force: np.ndarray,
    nonlinear: bool,
    warnings: list[str],
    aux_nodes: np.ndarray | None = None,
    aux_force: np.ndarray | None = None,
    frd_coords: np.ndarray | None = None,
    external_nodal_force: np.ndarray,
    nodal_moment: np.ndarray | None = None,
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
    support_masks: list[tuple[Any, ...]] = []
    for number, support in enumerate(supports, start=1):
        if is_elastic_support(support) or is_compression_only(support):
            continue
        name = str(support.get("name") or f"Support {number}")
        geometries = dict_geometries(support)
        nodes = load_nodes(mesh, support, name) - 1
        directions, transform = constraint_transform_spec(support, geometries, name)
        mask = np.zeros((n_points, 3), dtype=bool)
        entry = (name, str(support.get("support_type") or support.get("type") or "Fixed"), mask)
        if transform is None:
            mask[np.ix_(nodes, [axis for axis in directions if axis < 3])] = True
        else:
            mask[nodes] = True
            entry += ((nodes, node_local_basis_matrices(transform, coords[nodes]), directions),)
        support_masks.append(entry)
    # The nodal force of CalculiX is the internal one, K u; without the load at a held node the reaction is left.
    support_reactions, reaction_force, reaction_moment, nodal_reaction = compute_support_reactions(
        eq_coords, nodal_force, external_nodal_force, support_masks, nodal_moment)

    for number, support in enumerate(supports, start=1):
        if not is_elastic_support(support):
            continue
        name = str(support.get("name") or f"Support {number}")
        spring_forces, spring_nodes = elastic_support_forces(
            mesh, load_nodes(mesh, support, name), dict_geometries(support), support, name, disp_xyz)
        row = reaction_row(
            name, "Elastic Support", eq_coords, spring_forces,
            int(spring_nodes.size), eq_coords[spring_nodes].mean(axis=0))
        support_reactions.append(row)
        reaction_force = reaction_force + [row[key] for key in FORCE_KEYS]
        reaction_moment = reaction_moment + [row[key] for key in MOMENT_KEYS]

    # Compression-only supports react through their gap elements; the fixed
    # backing node of each gap sits on its surface node and carries the force.
    for number, support in enumerate(supports, start=1):
        if not is_compression_only(support):
            continue
        name = str(support.get("name") or f"Support {number}")
        support_nodes = load_nodes(mesh, support, name) - 1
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
        row = reaction_row(
            name, "Compression-Only", eq_coords, gap_forces, int(gap_nodes.size), eq_coords[gap_nodes].mean(axis=0))
        support_reactions.append(row)
        reaction_force = reaction_force + [row[key] for key in FORCE_KEYS]
        reaction_moment = reaction_moment + [row[key] for key in MOMENT_KEYS]

    return {
        "support_reactions": support_reactions,
        "reaction_force": reaction_force,
        "reaction_moment": reaction_moment,
        "support_nodes": loaded_support_nodes(mesh, support_masks, nodal_reaction),
        "eq_coords": eq_coords,
    }


def _over_whole_turn(summary: dict[str, Any]) -> dict[str, Any]:
    """The reactions of an axisymmetric model: over the whole turn only the forces along the axis are left."""
    rows = []
    for row in summary["support_reactions"]:
        centre = np.array([[0.0, row["centroid"][1], 0.0]])
        rows.append(reaction_row(row["name"], row["support_type"], centre, np.array([[0.0, row["fy"], 0.0]]),
                                 row["node_count"], centre[0], shared=row["shared_dofs"]))
    return {**summary, "support_reactions": rows, "reaction_force": summary["reaction_force"] * (0.0, 1.0, 0.0),
            "reaction_moment": np.zeros(3), "eq_coords": summary["eq_coords"] * (0.0, 1.0, 0.0)}


# Steps whose nodal forces are in static balance, so a support reaction
# and the equilibrium of loads and reactions mean something.
REACTION_STEP_TYPES = frozenset({
    "Static", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical", "Submodel", "Slip Wear",
})

# The gap node of a bolt has no mass, so its force is that of the bolt in a dynamic step too.
BOLT_FORCE_STEP_TYPES = REACTION_STEP_TYPES | {"Dynamic"}


def _load_work_is_compliance(
    step: Any, materials: list[dict[str, Any]], supports: list[dict[str, Any]], loads: list[dict[str, Any]]
) -> bool:
    """Whether the nodal loads times their displacements are the compliance ``f·u = 2·U`` of a step.

    It takes a linear step without heat, imposed motion or bolt preload. The
    nodal forces of a rigid moment and of a spinning part give the work only
    approximately.
    """
    return (
        step.step_type == "Static" and not step.nonlinear and not step.pretension_actions and not step.thermal_blocks
        and not any(mat.get("plastic") or mat.get("elasticity_model") == "Hyperelastic" for mat in materials)
        and not any(np.any(np.asarray(sup.get("displacement") or 0.0, dtype=float)) for sup in supports)
        and not any(is_compression_only(sup) for sup in supports)
        and not any(
            ld["type"] in {"rotational_velocity", "body_temperature"}
            or (ld["type"] == "moment" and str(ld.get("behavior") or "") == "Rigid")
            for ld in loads
        )
    )


@dataclass
class _Balance:
    """Loads and reactions of one increment, summed over the parts."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    reaction: np.ndarray = field(default_factory=lambda: np.zeros(3))
    reaction_moment: np.ndarray = field(default_factory=lambda: np.zeros(3))
    applied: np.ndarray = field(default_factory=lambda: np.zeros(3))
    applied_moment: np.ndarray = field(default_factory=lambda: np.zeros(3))
    load_size: float = 0.0  # Sums of the sizes of the nodal loads and of their moments.
    moment_size: float = 0.0
    round_off: float = 0.0
    work: float = 0.0
    notes: list[str] = field(default_factory=list)
    support_nodes: list[dict[str, np.ndarray]] = field(default_factory=list)  # Of the solid parts.

    def add(self, summary: dict[str, Any], external: np.ndarray, moments: np.ndarray | float = 0.0) -> None:
        """Add the reactions of a part and its nodal loads, *external*, with their *moments*."""
        self.rows.extend(summary["support_reactions"])
        self.reaction += summary["reaction_force"]
        self.reaction_moment += summary["reaction_moment"]
        moments = np.cross(summary["eq_coords"], external) + moments
        self.applied += external.sum(axis=0)
        self.applied_moment += moments.sum(axis=0)
        self.load_size += float(np.linalg.norm(external, axis=1).sum())
        self.moment_size += float(np.linalg.norm(moments, axis=1).sum())

    def note_load_on_supports(self, label: str, nodal: np.ndarray, displacement: np.ndarray) -> None:
        """Say so when all the nodes that a load pushes stay where they are."""
        if nodal.any() and not (np.abs(nodal) * np.abs(displacement)).any():
            self.notes.append(f"{label} acts only on nodes that a support holds in its direction, so it has no effect.")

    def errors(self) -> dict[str, Any]:
        """What the loads and the reactions leave over, by force and by moment."""
        # Heat or imposed motion: the supports push against each other.
        size = self.load_size if self.load_size > 1e-9 else sum(row["resultant_n"] for row in self.rows)
        reference = max(size, float(np.linalg.norm(self.reaction)), self.round_off)
        moment_size = self.moment_size if self.moment_size > 1e-6 else sum(
            row["resultant_moment_nmm"] for row in self.rows)
        residual = float(np.linalg.norm(self.applied_moment + self.reaction_moment))
        return {
            "applied_force": self.applied,
            "equilibrium_error_pct": (
                float(np.linalg.norm(self.applied + self.reaction)) / reference * 100.0 if reference > 1e-9 else 0.0),
            "moment_residual_nmm": residual,
            "moment_equilibrium_error_pct": (
                residual / moment_size * 100.0 if moment_size > 1e-6 and np.isfinite(residual) else None),
        }


class _SectionNodes:
    """The solver nodes of one shell or beam part, which CalculiX expands into solids."""

    def __init__(self, res: dict[str, Any], part: DeckPart, number: int) -> None:
        self.points = part.points
        self._nodes = res["nodes"]
        # The part node every solver node belongs to: the nearest one of its element.
        self._owner = np.full(len(self._nodes), -1)
        self._laminate = False
        for _etype, cells in part.blocks:
            name = "wedge" if part.kind == "shell" and cells.shape[1] in (3, 6) else "hexahedron"
            bricks = np.concatenate([
                conn[np.asarray(owner) == number] for (kind, conn), owner in zip(res["cell_blocks"], res["cell_materials"])
                if kind.startswith(name)])
            parents = np.repeat(cells, len(bricks) // len(cells), axis=0)  # One brick per ply.
            self._laminate |= len(bricks) > len(cells)
            apart = np.linalg.norm(self._nodes[bricks][:, :, None] - self.points[parents][:, None], axis=3)
            self._owner[bricks] = np.take_along_axis(parents, apart.argmin(axis=2), axis=1)

    def deformed(self, displacement: np.ndarray) -> np.ndarray:
        """Positions of the part nodes in the deformed shape."""
        rows = np.flatnonzero(self._owner >= 0)
        moved = np.zeros_like(self.points)
        np.add.at(moved, self._owner[rows], displacement[rows])
        return self.points + moved / np.bincount(self._owner[rows], minlength=len(moved))[:, None]

    def moments(self, positions: np.ndarray, displacement: np.ndarray, force: np.ndarray) -> np.ndarray:
        """Internal moment at each part node, from the forces at its solver nodes.

        CalculiX 2.23 writes zeros for the forces at the nodes of the plies, so a laminate has no known moments.
        """
        if self._laminate:
            return np.full_like(self.points, np.nan)
        rows = np.flatnonzero(self._owner >= 0)
        owner = self._owner[rows]
        moment = np.zeros_like(self.points)
        np.add.at(moment, owner, np.cross(self._nodes[rows] + displacement[rows] - positions[owner], force[rows]))
        return moment


class StepReactions:
    """Support reactions and force balance of the static increments of a compiled study."""

    def __init__(
        self,
        res: dict[str, Any],
        *,
        steps: list[Any],
        basis_steps: int,
        parts: list[DeckPart],
        part_volumes: list[float],
        supports: list[StepFragment],
        loads: list[StepFragment],
        bolts: list[dict[str, Any]],
    ) -> None:
        """*basis_steps* counts the steps the deck runs before the first of *steps*."""
        self._res, self._steps, self._basis_steps = res, steps, basis_steps
        self._parts, self._part_volumes = parts, part_volumes
        self._supports, self._loads, self._bolts = supports, loads, bolts
        self._node_ids = np.asarray(res["node_ids"], dtype=np.int64)
        self._extra = self._node_ids > max(part.node_start + part.node_count for part in parts)
        self._solver_rows = [self._rows_of(part) if part.kind == "solid" else None for part in parts]
        self._sections = {
            index: _SectionNodes(res, part, index + 1) for index, part in enumerate(parts) if part.kind != "solid"
        }
        # The status file tells which increments end their step.
        self._converged = [
            (int(row["step"]), float(row["total_time"]), float(row.get("step_time") or 0.0))
            for row in res.get("step_summary") or []
            if row.get("converged") and row.get("total_time") is not None and row.get("step") is not None
        ]
        self._printed = res.get("printed_forces", {})

    def attach(self) -> None:
        """Give every static increment its reactions, and the result those of the last one."""
        last: dict[str, Any] | None = None
        for snap in self._res["increments"]:
            deck_step = int(snap.get("deck_step") or 1)
            number = deck_step - self._basis_steps
            if not 1 <= number <= len(self._steps):
                continue
            step = self._steps[number - 1]
            snap.update(analysis_step=number, step_name=step.name, step_share=self._step_share(snap, deck_step))
            if self._bolts and step.step_type in BOLT_FORCE_STEP_TYPES:
                snap["bolt_forces"] = self._res["bolt_forces"] = [
                    {"name": bolt["name"], "pretension_n": bolt["force"], "force_n": self._bolt_force(bolt, snap)}
                    for bolt in self._bolts]
            if step.step_type not in REACTION_STEP_TYPES or snap.get("nodal_force") is None or (
                    snap.get("displacement") is None):
                continue
            balance = self._balance(snap, number, snap["step_share"])
            if not balance.rows:
                continue
            self._store(snap, step, balance, snap["step_share"])
            self._res["support_nodes"] = {
                kind: np.concatenate([nodes[kind] for nodes in balance.support_nodes])
                for kind in ("faces", "sliding", "lines") if balance.support_nodes
            }
            last = snap
        self._start_time_after_preparation()
        if last is None:
            return
        for key in ("support_reactions", "reaction_force", "reaction_moment", "applied_force",
                    "equilibrium_error_pct", "moment_residual_nmm", "moment_equilibrium_error_pct"):
            if key in last:
                self._res[key] = last[key]
        if "equilibrium_error_pct" in last:
            self._res["equilibrium_balanced"] = bool(last["equilibrium_error_pct"] < 1.0)

    def _start_time_after_preparation(self) -> None:
        """Count the time from the end of the steps that only prepare the analysis."""
        prepared = [number for number, step in enumerate(self._steps, start=1) if step.preparation]
        if prepared:
            start = sum(float(self._res["deck_steps"][self._basis_steps + number - 1]["period"]) for number in prepared)
            for snap in self._res["increments"]:
                snap["time"] = max(0.0, float(snap["time"]) - start)

    def _bolt_force(self, bolt: dict[str, Any], snap: dict[str, Any]) -> float:
        """Force in a bolt from the node whose motion tightens it."""
        ((_node, force),) = self._printed_at(bolt["set"], snap)
        return -force[0]

    def _printed_at(self, node_set: str, snap: dict[str, Any]) -> list[tuple[int, list[float]]]:
        """The nodal forces of a set in the .dat file at the time of an increment."""
        entries = self._printed.get(node_set)
        if not entries:
            return []
        return min(entries, key=lambda entry: abs(entry["time"] - float(snap.get("time", 0.0))))["rows"]

    def _rows_of(self, part: DeckPart) -> np.ndarray | None:
        """Solver rows of a solid part's nodes."""
        wanted = np.arange(part.node_start + 1, part.node_start + part.node_count + 1)
        rows = np.minimum(np.searchsorted(self._node_ids, wanted), self._node_ids.size - 1)
        return rows if np.array_equal(self._node_ids[rows], wanted) else None

    def _step_share(self, snap: dict[str, Any], deck_step: int) -> float:
        """How much of its step an increment has covered: 1 at the end."""
        time = float(snap.get("time", 0.0))
        times = [(abs(total - time), local) for step, total, local in self._converged if step == deck_step]
        if not times:
            return 1.0
        share = min(times)[1] / (float(self._res["deck_steps"][deck_step - 1]["period"]) or 1.0)
        return 1.0 if abs(share - 1.0) <= 1e-4 else share

    def _balance(self, snap: dict[str, Any], number: int, share: float) -> _Balance:
        step = self._steps[number - 1]
        before = self._steps[number - 2].name if number > 1 else None
        balance = _Balance()
        for index, part in enumerate(self._parts):
            supports = [frag.condition for frag in self._supports if frag.part == index and frag.active_in(step.name)]
            # A load without a time curve grows over the step in which it first acts.
            loads = [
                (frag, frag.share_at(share * float(step.time_period), 1.0 if before and frag.active_in(before) else share))
                for frag in self._loads if frag.part in (None, index) and frag.active_in(step.name)
            ]
            # A loaded part may hang on another one that carries the support.
            if not supports and not loads:
                continue
            if part.kind != "solid":
                self._add_sections(balance, index, snap, supports, loads, bool(step.nlgeom))
            elif self._solver_rows[index] is not None:
                self._add_solid(balance, index, snap, supports, loads, bool(step.nlgeom))
        return balance

    def _add_solid(
        self, balance: _Balance, index: int, snap: dict[str, Any], supports: list[dict[str, Any]],
        loads: list[tuple[StepFragment, float]], nonlinear: bool,
    ) -> None:
        part, rows = self._parts[index], self._solver_rows[index]
        force, displacement, strain = snap["nodal_force"], snap["displacement"][rows], snap.get("strain")
        deformed = part.points + displacement if nonlinear else None
        external = np.zeros_like(displacement)
        for frag, share in loads:
            nodal = share * equivalent_nodal_loads(part.mesh, [frag.condition], part.material, deformed_coords=deformed)
            balance.note_load_on_supports(frag.label, nodal, displacement)
            external += nodal
        summary = support_reaction_summary(
            part.mesh, supports,
            disp_xyz=displacement, nodal_force=force[rows], nonlinear=nonlinear, warnings=balance.notes,
            aux_nodes=self._res["nodes"][self._extra], aux_force=force[self._extra],
            frd_coords=self._res["nodes"][rows], external_nodal_force=external,
        )
        section = plane_section(part.mesh)
        if section is not None and section.is_axisymmetric:
            summary = _over_whole_turn(summary)
            balance.add(summary, external * (0.0, 1.0, 0.0))
        else:
            balance.add(summary, external)
        balance.support_nodes.append(
            {kind: nodes + part.node_start for kind, nodes in summary["support_nodes"].items()})
        balance.round_off += force_round_off(
            part.material, None if strain is None else strain[rows], self._part_volumes[index])
        balance.work += float(np.sum(external * displacement))

    def _add_sections(
        self, balance: _Balance, index: int, snap: dict[str, Any], supports: list[dict[str, Any]],
        loads: list[tuple[StepFragment, float]], nonlinear: bool,
    ) -> None:
        part, sections, displacement = self._parts[index], self._sections[index], snap["displacement"]
        if not nonlinear:
            displacement = np.zeros_like(displacement)
        positions = sections.deformed(displacement)
        external = np.zeros((part.node_count, 6))
        moved = sections.deformed(snap["displacement"]) - sections.points
        for frag, share in loads:
            if index in frag.on_sections:
                nodal = share * frag.on_sections[index](positions)
                if not nodal[:, 3:].any():
                    balance.note_load_on_supports(frag.label, nodal[:, :3], moved)
                external += nodal
        # The .dat file holds the forces of the supported nodes with more digits than their sum here.
        force = np.zeros((part.node_count, 3))
        for number, frag in enumerate(self._supports, start=1):
            if frag.part == index:
                for node, values in self._printed_at(f"BC_{number}", snap):
                    force[node - 1 - part.node_start] = values
        summary = support_reaction_summary(
            part.mesh, supports, disp_xyz=positions - sections.points, nodal_force=force,
            nonlinear=True, warnings=balance.notes, external_nodal_force=external[:, :3],
            nodal_moment=sections.moments(positions, displacement, snap["nodal_force"]) - external[:, 3:],
        )
        balance.add(summary, external[:, :3], external[:, 3:])

    def _store(self, snap: dict[str, Any], step: Any, balance: _Balance, share: float) -> None:
        snap.update(
            support_reactions=balance.rows, reaction_force=balance.reaction, reaction_moment=balance.reaction_moment)
        for note in balance.notes:
            if note not in self._res.setdefault("warnings", []):
                self._res["warnings"].append(note)
        supports = [frag.condition for frag in self._supports if frag.active_in(step.name)]
        loads = [frag for frag in self._loads if frag.active_in(step.name)]
        if share < 1.0:
            return
        snap.update(balance.errors())
        if self._sections or any(frag.amplitude for frag in loads) or not _load_work_is_compliance(
                step, [part.material for part in self._parts], supports, [frag.condition for frag in loads]):
            return
        snap["compliance"] = balance.work
        # Springs would hold a share of the energy.
        if not any(is_elastic_support(sup) for sup in supports):
            snap["strain_energy"] = 0.5 * balance.work
