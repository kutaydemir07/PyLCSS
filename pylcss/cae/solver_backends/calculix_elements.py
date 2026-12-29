# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Element types and sections of CalculiX: solids, shells, beams, composites, masses and gaps."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.element_faces import exterior_faces
from pylcss.cae.solver_backends.mesh import mesh_to_tet4, mesh_to_tet10, tet10_connectivity
from pylcss.cae.solver_backends.plane_section import AXISYMMETRIC, PLANE_STRAIN, PLANE_STRESS, plane_section
from pylcss.cae.solver_backends.validation import material_value, positive_float


# The element CalculiX gets for each cell. The manual (6.2) recommends C3D10, S8R and B32R and
# advises against C3D8 in bending; C3D8I is its replacement. Reduced linear elements (C3D8R, S4R,
# B31R) have one integration point through the thickness and carry no bending at all.
_SOLID_ELEMENTS = {
    "tetra": "C3D4", "tetra10": "C3D10", "hexahedron": "C3D8I", "hexahedron20": "C3D20",
    "wedge": "C3D6", "wedge15": "C3D15",
}
_SHELL_ELEMENTS = {"triangle": "S3", "triangle6": "S6", "quad": "S4", "quad8": "S8R"}
_MEMBRANE_ELEMENTS = {"triangle": "M3D3", "triangle6": "M3D6", "quad": "M3D4", "quad8": "M3D8R"}
_PLANE_ELEMENTS = {"triangle": "3", "triangle6": "6", "quad": "4", "quad8": "8R"}
_PLANE_PREFIXES = {PLANE_STRESS: "CPS", PLANE_STRAIN: "CPE", AXISYMMETRIC: "CAX"}


def calculix_element_type(
    cell_type: str, *, plane: str = "", membrane: bool = False, isochoric: bool = False
) -> str:
    """The CalculiX element for a meshio cell name; a CalculiX name stays as it is. *plane* is the kind of a 2D model."""
    name = str(cell_type).strip()
    if name.upper().startswith(("C3D", "CPS", "CPE", "CAX")):
        return name.upper()
    cell = name.lower()
    if plane:
        if cell in _PLANE_ELEMENTS:
            return _PLANE_PREFIXES[plane] + _PLANE_ELEMENTS[cell]
        raise SolverBackendError(f"Cell type {cell_type!r} is unsupported in a 2D model.")
    element = {**_SOLID_ELEMENTS, **(_MEMBRANE_ELEMENTS if membrane else _SHELL_ELEMENTS)}.get(cell)
    if element == "C3D20" and isochoric:
        return "C3D20R"
    if element is None:
        raise SolverBackendError(f"Unsupported meshio cell type for CalculiX: {cell_type!r}.")
    return element


def solid_elements(
    mesh: Any, material: dict[str, Any], *, plastic: bool, warnings: list[str]
) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Points and ``(CalculiX type, cells)`` blocks of a solid or plane mesh."""
    blocks = getattr(mesh, "cell_blocks", None)
    if blocks:
        section = plane_section(mesh)
        # Full integration locks when a material deforms at constant volume.
        isochoric = (
            plastic or material.get("elasticity_model") == "Hyperelastic"
            or material_value(material, "nu") >= 0.45
        ) and not _has_single_bricks(mesh)
        return np.asarray(mesh.p, dtype=float).T, [
            (calculix_element_type(name, plane=section.model if section else "", isochoric=isochoric), np.asarray(cells, dtype=int))
            for name, cells in blocks
        ]
    if tet10_connectivity(mesh) is not None:
        points, cells = mesh_to_tet10(mesh, warnings, check_jacobians=True)
        return points, [("C3D10", cells)]
    points, cells = mesh_to_tet4(mesh, warnings)
    return points, [("C3D4", cells)]


def _has_single_bricks(mesh: Any) -> bool:
    """Whether a C3D20 has no neighbour across; C3D20R then bends without resistance."""
    if not any(name == "hexahedron20" for name, _ in mesh.cell_blocks):
        return False
    free = np.zeros((sum(len(cells) for _, cells in mesh.cell_blocks), 7), dtype=bool)
    for group in exterior_faces(mesh):
        free[group.elements, group.faces] = True
    # Opposite faces of a brick in CalculiX: 1 and 2, 3 and 5, 4 and 6.
    pairs = (free[:, [1, 3, 4]] & free[:, [2, 5, 6]]).sum(axis=1)
    return bool(np.any(pairs >= 2))


def emit_shell_section_cards(
    elset: str,
    material_name: str,
    *,
    thickness: float = 1.0,
    offset: float = 0.0,
    orientation: str | None = None,
    composite_plies: list[dict[str, Any]] | None = None,
    membrane: bool = False,
) -> list[str]:
    """Return ``*SHELL SECTION`` (homogeneous or ``COMPOSITE``) or ``*MEMBRANE SECTION``."""
    if membrane:
        hdr = f"*MEMBRANE SECTION, ELSET={elset}, MATERIAL={material_name}"
        if orientation:
            hdr += f", ORIENTATION={orientation}"
        return [hdr, f"{positive_float(thickness, label='Membrane thickness'):.12g}"]

    if composite_plies:
        hdr = f"*SHELL SECTION, ELSET={elset}, COMPOSITE"
        if abs(float(offset or 0.0)) > 1e-12:
            hdr += f", OFFSET={float(offset):.12g}"
        lines = [hdr]
        for idx, ply in enumerate(composite_plies, start=1):
            t_ply = positive_float(ply.get("thickness"), label=f"Ply {idx} thickness")
            nip = max(1, int(ply.get("integration_points", 3)))
            mat = str(ply.get("material") or material_name)
            orient = ply.get("orientation")
            if orient:
                lines.append(f"{t_ply:.12g}, {nip}, {mat}, {orient}")
            else:
                lines.append(f"{t_ply:.12g}, {nip}, {mat}")
        return lines

    hdr = f"*SHELL SECTION, ELSET={elset}, MATERIAL={material_name}"
    if abs(float(offset or 0.0)) > 1e-12:
        hdr += f", OFFSET={float(offset):.12g}"
    if orientation:
        hdr += f", ORIENTATION={orientation}"
    return [hdr, f"{positive_float(thickness, label='Shell thickness'):.12g}"]


def format_element_card_lines(elem_id: int, node_ids_1based: np.ndarray | list[int] | tuple[int, ...]) -> list[str]:
    """Return the ``*ELEMENT`` line of one element, with at most 16 values per line. Longer entries,
    such as the 21 values of a ``C3D20``, end with a comma and go on in the next line.
    """
    entries = [str(int(elem_id)), *(str(int(n)) for n in node_ids_1based)]
    if len(entries) <= 16:
        return [", ".join(entries)]
    lines: list[str] = []
    chunk = 16
    for start in range(0, len(entries), chunk):
        part = entries[start : start + chunk]
        suffix = "," if start + chunk < len(entries) else ""
        lines.append(", ".join(part) + suffix)
    return lines


def emit_gap_elements(
    node_ids_1based: list[int],
    normals: np.ndarray,
    *,
    elset: str,
    element_start: int,
    node_start: int,
    stiffness: np.ndarray,
    tension: np.ndarray,
    clearance: float = 0.0,
    coords: np.ndarray | None = None,
) -> tuple[list[str], list[str], int, int]:
    """Return the ``GAPUNI`` elements of a compression-only support and their fixed backing nodes.

    Each gap has its *stiffness* (N/mm) and the *tension* (N) that it carries when it is wide open.
    The gap direction and clearance come from the ``*GAP`` card, so a backing
    node may sit anywhere; given *coords* (one row per surface node) it sits
    on its surface node, which lets the results find the reaction there.

    Returns ``(model_lines, boundary_lines, next_element, next_node)``.
    """
    model_lines: list[str] = []
    boundary_lines: list[str] = []
    elem_id = int(element_start)
    nid_back = int(node_start)

    # Gaps with the same rounded normal, stiffness and tension share one *GAP card.
    groups: dict[tuple[float, float, float, str, str], list[tuple[int, int]]] = {}
    back_nodes_lines: list[str] = []
    back_nids: list[int] = []

    places = (
        np.zeros((len(node_ids_1based), 3)) if coords is None else np.asarray(coords, dtype=float).reshape(-1, 3)
    )
    for nid, nrm, xyz, stiff, pull in zip(node_ids_1based, np.asarray(normals, dtype=float), places, stiffness, tension):
        nvec = nrm / max(float(np.linalg.norm(nrm)), 1e-30)
        key = (*(round(float(value), 5) for value in nvec), f"{stiff:.6e}", f"{pull:.6e}")
        back_nodes_lines.append(f"{nid_back}, {xyz[0]:.12g}, {xyz[1]:.12g}, {xyz[2]:.12g}")
        back_nids.append(nid_back)
        groups.setdefault(key, []).append((int(nid), nid_back))
        nid_back += 1

    if back_nodes_lines:
        model_lines.append("*NODE")
        model_lines.extend(back_nodes_lines)
        bset = f"GAPB_{elset}"[:72]
        model_lines.append(f"*NSET, NSET={bset}")
        for i in range(0, len(back_nids), 10):
            model_lines.append(", ".join(str(v) for v in back_nids[i : i + 10]))
        boundary_lines.append(f"{bset}, 1, 3, 0.0")

    for g_idx, ((nx, ny, nz, stiff, pull), pairs) in enumerate(groups.items(), start=1):
        sub_elset = f"{elset}_{g_idx}"[:72]
        model_lines.append(f"*ELEMENT, TYPE=GAPUNI, ELSET={sub_elset}")
        for surf_n, back_n in pairs:
            model_lines.append(f"{elem_id}, {surf_n}, {back_n}")
            elem_id += 1
        model_lines.extend(
            [
                f"*GAP, ELSET={sub_elset}",
                f"{float(clearance):.12g}, {nx:.12g}, {ny:.12g}, {nz:.12g}, , {stiff}, {pull}",
            ]
        )

    return model_lines, boundary_lines, elem_id, nid_back
