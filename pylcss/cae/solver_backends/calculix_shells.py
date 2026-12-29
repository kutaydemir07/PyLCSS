# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX shells: material directions, laminates, pressure, moments, and rotations held at a support."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.coordinate_axes import material_basis
from pylcss.cae.solver_backends.calculix_elements import calculix_element_type, emit_shell_section_cards
from pylcss.cae.solver_backends.calculix_materials import emit_orientation_card
from pylcss.cae.solver_backends.element_faces import element_blocks, face_quadrature, node_normals
from pylcss.cae.solver_backends.mesh import id_lines
from pylcss.cae.solver_backends.selection import dict_geometries, nodes_matching_geometries

# CalculiX takes the third axis where the first one is within 0.1 degrees of the normal.
_NORMAL_LIMIT = float(np.sin(np.radians(0.1)))
_OWN_MATERIAL = {"", "MAT1", "MAT_1"}
# CalculiX gives a shell node one normal if those of its elements lie within 20 degrees of each other.
_ONE_NORMAL = float(np.cos(np.radians(20.0)))
_ROTATIONS = frozenset({3, 4, 5})


def _shell_axes(points: np.ndarray, cells: np.ndarray, orientation: dict[str, Any] | None) -> np.ndarray:
    """Directions 1, 2 and normal of each shell element as columns, ``(elements, 3, 3)``.

    CalculiX projects the first axis of the orientation, or global X, onto the
    shell; direction 2 follows from the element normal.
    """
    corners = points[cells[:, : 3 if cells.shape[1] in (3, 6) else 4]]
    if corners.shape[1] == 3:
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    else:
        normal = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    basis = np.eye(3) if not orientation else material_basis(orientation, corners.mean(axis=1))
    basis = np.broadcast_to(basis, (len(cells), 3, 3))

    def project(axis: np.ndarray) -> np.ndarray:
        return axis - np.einsum("ei,ei->e", axis, normal)[:, None] * normal

    first = project(basis[:, :, 0])
    upright = np.linalg.norm(first, axis=1) <= _NORMAL_LIMIT
    first[upright] = project(basis[:, :, 2])[upright]
    first /= np.linalg.norm(first, axis=1)[:, None]
    return np.stack((first, np.cross(normal, first), normal), axis=2)


def shell_element_blocks(mesh: Any) -> list[tuple[str, np.ndarray]]:
    """``(CalculiX type, cells)`` of the shells or membranes of *mesh*."""
    names = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8"}
    membrane = bool(getattr(mesh, "shell_membrane", False))
    return [
        (calculix_element_type(names[cells.shape[1]], membrane=membrane), cells)
        for _family, cells in element_blocks(mesh)
    ]


def shell_sections(
    points: np.ndarray,
    blocks: list[tuple[str, np.ndarray]],
    material: dict[str, Any],
    *,
    elset: str,
    material_name: str,
    thickness: float,
    offset: float = 0.0,
    plies: list[dict[str, Any]] | None = None,
    membrane: bool = False,
    first_element: int = 1,
) -> tuple[list[str], list[np.ndarray]]:
    """Section cards of one shell part and the material directions they give.

    *blocks* are ``(CalculiX type, cells)`` numbered from *first_element*. The
    directions are one ``(elements, plies, 3, 3)`` array per block. A ply angle
    turns the fibre about the element normal, from the material direction 1.
    """
    orientation = material.get("orientation")
    if not plies:
        name = f"OR_{material_name}"[:72] if orientation else None  # Written with the material.
        cards = emit_shell_section_cards(
            elset, material_name, thickness=thickness, offset=offset, orientation=name, membrane=membrane,
        )
        return cards, [_shell_axes(points, cells, orientation)[:, None] for _, cells in blocks]

    if membrane:
        raise SolverBackendError("A membrane section cannot carry a ply stack. Turn Membrane only off.")
    unsupported = sorted({etype for etype, _ in blocks} - {"S6", "S8R"})
    if unsupported:
        raise SolverBackendError(
            f"CalculiX computes a ply stack with S6 and S8R shells only, not {', '.join(unsupported)}."
        )
    named = material.get("ply_orientations") or {}
    axes: list[np.ndarray] = []
    for _, cells in blocks:
        stack = np.empty((len(cells), len(plies), 3, 3))
        for index, ply in enumerate(plies):
            source = str(ply.get("material") or "")
            if source not in _OWN_MATERIAL | {material_name, str(material.get("name") or "")}:
                raise SolverBackendError(
                    f"Ply {index + 1} names the material {source!r}. All plies use the material of the "
                    "part; leave the ply material empty."
                )
            system = str(ply.get("orientation") or "").strip()
            if system and system not in named:
                raise SolverBackendError(f"Ply {index + 1}: coordinate system {system!r} does not exist.")
            frame = _shell_axes(points, cells, named[system] if system else orientation)
            try:
                angle = np.radians(float(ply.get("angle") or 0.0))
            except (TypeError, ValueError) as exc:
                raise SolverBackendError(f"Ply {index + 1}: the angle must be a number in degrees.") from exc
            fibre = np.cos(angle) * frame[:, :, 0] + np.sin(angle) * frame[:, :, 1]
            stack[:, index] = np.stack((fibre, np.cross(frame[:, :, 2], fibre), frame[:, :, 2]), axis=2)
        axes.append(stack)

    # CalculiX turns the axes of an orientation before it projects them onto
    # the shell, so every fibre direction is written as an orientation of its
    # own. Elements with the same directions share a section.
    fibres = np.round(np.concatenate(axes)[:, :, :, 0], 6) + 0.0
    directions, which = np.unique(fibres.reshape(-1, 3), axis=0, return_inverse=True)
    which = which.reshape(len(fibres), len(plies))
    lines: list[str] = []
    for number, direction in enumerate(directions, start=1):
        across = np.eye(3)[int(np.argmin(np.abs(direction)))]
        lines.extend(emit_orientation_card({"axis_a": direction, "axis_b": across}, f"PLY_{elset}_{number}"))
    groups, member = np.unique(which, axis=0, return_inverse=True)
    member = member.reshape(-1)
    for number, group in enumerate(groups):
        section_set = elset
        if len(groups) > 1:
            section_set = f"{elset}_LAY{number + 1}"
            lines.append(f"*ELSET, ELSET={section_set}")
            lines.extend(id_lines(np.flatnonzero(member == number) + first_element))
        lines.extend(emit_shell_section_cards(section_set, material_name, offset=offset, composite_plies=[
            {**ply, "material": material_name, "orientation": f"PLY_{elset}_{index + 1}"}
            for ply, index in zip(plies, group)
        ]))
    return lines, axes


def expanded_shell_axes(
    blocks: list[tuple[str, np.ndarray]], types: list[str], stacks: list[np.ndarray], count: int,
) -> np.ndarray:
    """Material directions at each node of the expanded shell, ``(nodes, 3, 3)``.

    *types* and *stacks* are the element types and directions of :func:`shell_sections`.
    CalculiX writes each ply of an element as a volume element of its own, in
    the order of the elements and of the plies, with nodes that belong to one ply.
    """
    axes = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    expanded = {("wedge" if name.startswith("wedge") else "hexahedron"): cells for name, cells in blocks}
    for name, stack in zip(types, stacks):
        cells = expanded.get("wedge" if name in {"S3", "S6", "M3D3", "M3D6"} else "hexahedron")
        frames = stack.reshape(-1, 3, 3)
        if cells is None or len(cells) != len(frames):
            raise ValueError("The expanded shell elements do not match the elements and plies of the section.")
        axes[cells] = frames[:, None]
    return axes


class ShellNodes:
    """The rotations and moments to write at the nodes of a shell part.

    CalculiX gives a shell node two rotations, those about axes in the shell.
    Written for global axes, they need the two corrections of :meth:`held` and
    :meth:`written_moment`. A node where the shell folds is a rigid knot with
    three rotations and takes every value as it is; so does every node with
    *knots* (direct dynamics).
    """

    def __init__(self, points: np.ndarray, blocks: list[tuple[str, np.ndarray]], *, knots: bool) -> None:
        total = np.zeros((len(points), 3))
        first = np.zeros_like(total)
        cells_normals = [(cells, node_normals(points[cells])) for _, cells in blocks]
        for cells, normals in cells_normals:
            np.add.at(total, cells, normals)
            first[cells] = normals
        length = np.linalg.norm(total, axis=1)
        self.normals = total / np.maximum(length, 1e-30)[:, None]
        self.is_knot = (length <= 1e-12) | knots
        for cells, normals in cells_normals:
            apart = np.einsum("enc,enc->en", normals, first[cells]) < _ONE_NORMAL
            self.is_knot[cells[apart]] = True

    def held(self, node: int, values: dict[int, float]) -> dict[int, float]:
        """The entries ``{dof: value}`` of a support to write at zero-based *node*.

        CalculiX projects each held rotation onto the shell. A symmetry plane
        x = 0 holds the rotations about Y and Z, and both project onto the
        tangent of the cut edge. Where the projections point in opposite
        directions, CalculiX (gen3dboun.f, 2.23) does not see that they are the
        same and also holds the free rotation about X, which makes a curved
        shell up to a hundred times too stiff. The manual (6.2.14) allows no
        rotation about the normal unless all three are zero. So of two held
        rotations the one that lies best in the shell is written.
        """
        held = sorted(_ROTATIONS & values.keys())
        if len(held) != 2 or self.is_knot[node]:
            return values
        normal = self.normals[node]
        free = next(iter(_ROTATIONS - set(held))) - 3
        if abs(normal[free]) > _ONE_NORMAL:  # Both held rotations lie in the shell.
            return values
        kept = min(held, key=lambda dof: abs(normal[dof - 3]))
        tangent = np.eye(3)[kept - 3] - normal[kept - 3] * normal
        value = sum(values[dof] * tangent[dof - 3] for dof in held) / float(tangent @ tangent)
        return {dof: number for dof, number in values.items() if dof not in held} | {kept: float(value)}

    def written_moment(self, node: int, moment: np.ndarray) -> np.ndarray:
        """The three moments to write at *node* for a *moment* about an axis in the shell.

        CalculiX (usermpc.f, MEANROT) turns a moment about a global axis into
        two forces at the thickness of the shell, each across its own distance
        from that axis. On an inclined shell the forces of three axes neither
        add up to the moment nor are they independent, and the result can be
        ten times too large or point the wrong way. The two axes farthest from
        the normal give any moment in the shell exactly.
        """
        if self.is_knot[node]:
            return moment
        normal = self.normals[node]
        axes = np.argsort(np.abs(normal), kind="stable")[:2]
        turned = (np.eye(3) - np.outer(normal, normal))[:, axes] / (1.0 - normal[axes] ** 2)
        written = np.zeros(3)
        written[axes] = np.linalg.lstsq(turned, moment, rcond=None)[0]
        return written


def shell_moment(
    mesh: Any, normals: np.ndarray, shares: dict[int, float], moment: np.ndarray, label: str,
) -> dict[int, np.ndarray]:
    """Nodal ``[fx, fy, fz, mx, my, mz]`` that carry *moment* into the selected shell nodes.

    The selection is loaded like the cut face of a solid: the traction grows
    linearly from its centre, over the length and through the thickness. A
    moment about an edge therefore bends the shell with nodal moments, and one
    about the normal turns it in its plane with forces.
    """
    picked = np.array(sorted(shares), dtype=int)
    weights = np.abs([shares[node] for node in picked.tolist()])
    weights /= weights.sum()
    points = np.asarray(mesh.p, dtype=float).T[picked]
    arms = points - weights @ points
    in_shell = np.eye(3) - normals[picked][:, :, None] * normals[picked][:, None, :]
    bending = float(mesh.shell_thickness) ** 2 / 12.0 * in_shell
    turning = np.sum(arms**2, axis=1)[:, None, None] * np.eye(3) - arms[:, :, None] * arms[:, None, :]
    inertia = np.einsum("n,nij->ij", weights, bending + turning)
    turn = np.linalg.lstsq(inertia, moment, rcond=1e-9)[0]
    if np.linalg.norm(inertia @ turn - moment) > 1e-6 * np.linalg.norm(moment):
        raise SolverBackendError(
            f"{label} acts about the normal of the shell at one point, which a shell cannot carry. Select an edge or a face."
        )
    forces = weights[:, None] * np.cross(turn, arms)
    moments = weights[:, None] * np.einsum("nij,j->ni", bending, turn)
    return dict(zip(picked.tolist(), np.hstack((forces, moments))))


def shell_integrals(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area and integral of the element normal that belong to each node of shell elements."""
    shapes, vectors = face_quadrature(points)
    return np.linalg.norm(vectors, axis=2) @ shapes, np.einsum("eqc,qk->ekc", vectors, shapes)


def _lies_in_face(geometry: Any, centres: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Whether each shell element lies in the CAD face, not across its rim."""
    from cadquery import Vector

    result = np.ones(len(centres), dtype=bool)
    if getattr(geometry, "ShapeType", lambda: "")() != "Face":
        return result
    units = normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-30)[:, None]
    for row, (centre, unit) in enumerate(zip(centres, units)):
        try:
            native = geometry.normalAt(Vector(*centre))
        except Exception:  # No direction at this point (a cone tip): keep the element.
            continue
        result[row] = abs(np.dot(native.toTuple(), unit)) >= np.sqrt(0.5)
    return result


def shell_pressure(
    mesh: Any, points: np.ndarray, blocks: list[tuple[str, np.ndarray]], load: dict[str, Any], label: str,
    *, first_element: int, name: str,
) -> tuple[Callable[[np.ndarray], np.ndarray], list[str], list[str]]:
    """A pressure on shells: its nodal forces at given node positions, its ``*ELSET`` and its ``*DLOAD`` lines.

    The pressure pushes against the outside of the selected CAD face, which may
    be either side of the shell elements.
    """
    from cadquery import Vector

    faces = dict_geometries(load)
    if not faces:
        raise SolverBackendError(f"{label}: a pressure on a shell needs a face of the CAD model, which tells its side.")
    pressure = float(load["pressure"])
    pushed: list[tuple[np.ndarray, float]] = []
    with_normal: set[int] = set()
    against_normal: set[int] = set()
    for face in faces:
        count = 0
        offset = first_element
        member = np.zeros(len(points), dtype=bool)
        member[nodes_matching_geometries(mesh, [face])] = True
        for _etype, cells in blocks:
            rows = np.flatnonzero(member[cells].all(axis=1))
            vectors = shell_integrals(points[cells[rows]])[1]
            inside = _lies_in_face(face, points[cells[rows]].mean(axis=1), vectors.sum(axis=1))
            rows, vectors = rows[inside], vectors[inside]
            count += len(rows)
            for row, cell, vector in zip(rows.tolist(), cells[rows], vectors):
                outward = 1.0
                if callable(getattr(face, "normalAt", None)):
                    normal = np.asarray(face.normalAt(Vector(*points[cell].mean(axis=0))).toTuple())
                    outward = 1.0 if vector.sum(axis=0) @ normal >= 0.0 else -1.0
                (against_normal if outward > 0.0 else with_normal).add(offset + row)
                pushed.append((cell, -pressure * outward))
            offset += len(cells)
        if not count:
            raise SolverBackendError(f"{label} matched no shell elements.")

    sets: list[str] = []
    dloads: list[str] = []
    for suffix, elements, value in (("N", against_normal, -pressure), ("P", with_normal, pressure)):
        if elements:
            sets.append(f"*ELSET, ELSET={name}_{suffix}")
            sets.extend(id_lines(np.asarray(sorted(elements), dtype=int)))
            dloads.append(f"{name}_{suffix}, P, {value:.12g}")

    def nodal_forces(positions: np.ndarray) -> np.ndarray:
        force = np.zeros((len(positions), 3))
        for size in {len(cell) for cell, _value in pushed}:
            cells = np.array([cell for cell, _value in pushed if len(cell) == size])
            values = np.array([value for cell, value in pushed if len(cell) == size])
            np.add.at(force, cells, values[:, None, None] * shell_integrals(positions[cells])[1])
        return force

    return nodal_forces, sets, dloads
