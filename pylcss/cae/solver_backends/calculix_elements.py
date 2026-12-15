# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX element-type registry, pyramid conversion, 2D/3D/shell/beam/composite/mass/gap sections."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.validation import positive_float


MODEL_SPACES = ("3D", "Plane Stress", "Plane Strain", "Axisymmetric")

SOLID_ELEMENT_TYPES = (
    "C3D4", "C3D10", "C3D10T",
    "C3D8", "C3D8R", "C3D8I", "C3D20", "C3D20R",
    "C3D6", "C3D15",
)

SHELL_ELEMENT_TYPES = (
    "S3", "S4", "S4R", "S6", "S8", "S8R",
    "M3D3", "M3D4", "M3D6", "M3D8",
)

BEAM_ELEMENT_TYPES = ("B31", "B31R", "B32", "B32R", "T3D2", "T3D3")

PLANE_STRESS_TYPES = ("CPS3", "CPS4", "CPS4R", "CPS6", "CPS8", "CPS8R")
PLANE_STRAIN_TYPES = ("CPE3", "CPE4", "CPE4R", "CPE6", "CPE8", "CPE8R")
AXISYMMETRIC_TYPES = ("CAX3", "CAX4", "CAX4R", "CAX6", "CAX8", "CAX8R")

BEAM_PROFILES = ("Rect", "Circ", "Pipe", "Box", "I-Beam", "L-Section", "T-Section", "General")

# Meshio cell name -> default CalculiX element type per model space & order/reduced setting
def map_cell_type_to_calculix(
    meshio_type: str,
    *,
    model_space: str = "3D",
    reduced_integration: bool = False,
    incompatible_modes: bool = False,
    modified_tet: bool = False,
    membrane: bool = False,
    truss: bool = False,
) -> str:
    """Map a meshio cell name to the exact CalculiX element keyword."""
    cell = str(meshio_type).strip().lower()
    if model_space in {"Plane Stress", "Plane Strain", "Axisymmetric"}:
        prefix = {"Plane Stress": "CPS", "Plane Strain": "CPE", "Axisymmetric": "CAX"}[model_space]
        if cell == "triangle":
            return f"{prefix}3"
        if cell == "triangle6":
            return f"{prefix}6"
        if cell == "quad":
            return f"{prefix}4R" if reduced_integration else f"{prefix}4"
        if cell == "quad8":
            return f"{prefix}8R" if reduced_integration else f"{prefix}8"
        raise SolverBackendError(f"Cell type {meshio_type!r} is unsupported in {model_space}.")

    if cell == "tetra":
        return "C3D4"
    if cell == "tetra10":
        return "C3D10T" if modified_tet else "C3D10"
    if cell == "hexahedron":
        if incompatible_modes:
            return "C3D8I"
        return "C3D8R" if reduced_integration else "C3D8"
    if cell == "hexahedron20":
        return "C3D20R" if reduced_integration else "C3D20"
    if cell == "wedge":
        return "C3D6"
    if cell == "wedge15":
        return "C3D15"
    if cell == "triangle":
        return "M3D3" if membrane else "S3"
    if cell == "triangle6":
        return "M3D6" if membrane else "S6"
    if cell == "quad":
        if membrane:
            return "M3D4"
        return "S4R" if reduced_integration else "S4"
    if cell == "quad8":
        if membrane:
            return "M3D8"
        return "S8R" if reduced_integration else "S8"
    if cell == "line":
        if truss:
            return "T3D2"
        return "B31R" if reduced_integration else "B31"
    if cell == "line3":
        if truss:
            return "T3D3"
        return "B32R" if reduced_integration else "B32"
    raise SolverBackendError(f"Unsupported meshio cell type for CalculiX: {meshio_type!r}.")


def convert_pyramids_to_wedges(
    pyramid_conn: np.ndarray, *, quadratic: bool = False
) -> tuple[str, np.ndarray]:
    """Convert 5-node or 13-node pyramids into valid CalculiX degenerate wedges.

    CalculiX does not support C3D5 / C3D13 directly. Collapsing one triangle
    edge of a C3D6 (6-node) or C3D15 (15-node) wedge onto the apex produces
    an exact conforming transition element between hexes and tets.

    - Linear pyramid ``[n0, n1, n2, n3, apex]`` -> C3D6 ``[n0, n1, apex, n3, n2, apex]``
    - Quadratic pyramid (13 nodes: 4 base corners, apex, 4 base mids, 4 lateral mids)
      -> C3D15 with collapsed apex edge.
    """
    arr = np.asarray(pyramid_conn, dtype=int)
    if arr.size == 0:
        width = 15 if quadratic else 6
        return ("C3D15" if quadratic else "C3D6"), np.empty((0, width), dtype=int)
    if not quadratic:
        if arr.shape[1] != 5:
            raise SolverBackendError("Linear pyramids must have 5 nodes.")
        n0, n1, n2, n3, apex = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        wedges = np.column_stack((n0, n1, apex, n3, n2, apex))
        return "C3D6", wedges

    if arr.shape[1] != 13:
        raise SolverBackendError("Quadratic pyramids must have 13 nodes.")
    # Gmsh / meshio pyramid13 ordering:
    # 0..3 base corners, 4 apex, 5(0-1), 6(0-3), 7(0-4), 8(1-2), 9(1-4), 10(2-3), 11(2-4), 12(3-4)
    n0, n1, n2, n3, ap = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    m01, m03, m0a = arr[:, 5], arr[:, 6], arr[:, 7]
    m12, m1a, m23, m2a, m3a = arr[:, 8], arr[:, 9], arr[:, 10], arr[:, 11], arr[:, 12]
    # C3D15 node order:
    # bottom tri (0,1,2) = (n0, n1, ap); top tri (3,4,5) = (n3, n2, ap)
    # bottom mids (6,7,8) = (0-1, 1-2, 2-0) = (m01, m1a, m0a)
    # top mids (9,10,11) = (3-4, 4-5, 5-3) = (m23, m2a, m3a)
    # vertical mids (12,13,14) = (0-3, 1-4, 2-5) = (m03, m12, ap)
    wedges15 = np.column_stack(
        (n0, n1, ap, n3, n2, ap, m01, m1a, m0a, m23, m2a, m3a, m03, m12, ap)
    )
    return "C3D15", wedges15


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
    """Emit ``*SHELL SECTION`` (homogeneous or ``COMPOSITE``) or ``*MEMBRANE SECTION``."""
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


def _general_beam_properties(profile: str, params: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Compute ``(A, I11, I12, I22, J)`` for I-Beam, L-Section, T-Section, or General."""
    if profile == "General":
        a = positive_float(params.get("area", 100.0), label="Beam area")
        i11 = positive_float(params.get("i11", 833.33), label="Beam I11")
        i12 = float(params.get("i12", 0.0))
        i22 = positive_float(params.get("i22", 833.33), label="Beam I22")
        j = positive_float(params.get("j", 1400.0), label="Beam torsional constant J")
        return a, i11, i12, i22, j

    if profile == "I-Beam":
        h = positive_float(params.get("height", 40.0), label="I-Beam height")
        b = positive_float(params.get("width", 20.0), label="I-Beam flange width")
        tw = positive_float(params.get("web_thickness", 3.0), label="I-Beam web thickness")
        tf = positive_float(params.get("flange_thickness", 4.0), label="I-Beam flange thickness")
        if 2.0 * tf >= h or tw >= b:
            raise SolverBackendError("I-Beam thicknesses exceed overall dimensions.")
        hw = h - 2.0 * tf
        area = 2.0 * b * tf + hw * tw
        # Strong axis (about 2-axis -> I22 or 1-axis -> I11): width along dir 1, height along dir 2
        i11 = (b * (h**3) - (b - tw) * (hw**3)) / 12.0
        i22 = (2.0 * tf * (b**3) + hw * (tw**3)) / 12.0
        j = (2.0 * b * (tf**3) + hw * (tw**3)) / 3.0
        return area, i11, 0.0, i22, max(j, 1e-6)

    if profile == "T-Section":
        h = positive_float(params.get("height", 40.0), label="T-Section height")
        b = positive_float(params.get("width", 30.0), label="T-Section flange width")
        tw = positive_float(params.get("web_thickness", 4.0), label="T-Section web thickness")
        tf = positive_float(params.get("flange_thickness", 5.0), label="T-Section flange thickness")
        if tf >= h or tw >= b:
            raise SolverBackendError("T-Section thicknesses exceed overall dimensions.")
        hw = h - tf
        a_f = b * tf
        a_w = hw * tw
        area = a_f + a_w
        y_f = hw + 0.5 * tf
        y_w = 0.5 * hw
        yc = (a_f * y_f + a_w * y_w) / area
        i11 = (b * tf**3 / 12.0 + a_f * (y_f - yc) ** 2) + (tw * hw**3 / 12.0 + a_w * (y_w - yc) ** 2)
        i22 = (tf * b**3 + hw * tw**3) / 12.0
        j = (b * tf**3 + hw * tw**3) / 3.0
        return area, i11, 0.0, i22, max(j, 1e-6)

    if profile == "L-Section":
        h = positive_float(params.get("height", 40.0), label="L-Section height")
        b = positive_float(params.get("width", 40.0), label="L-Section width")
        t = positive_float(params.get("wall_thickness", 4.0), label="L-Section thickness")
        if t >= min(h, b):
            raise SolverBackendError("L-Section thickness must be smaller than leg lengths.")
        a1 = b * t
        a2 = (h - t) * t
        area = a1 + a2
        xc = (a1 * (0.5 * b) + a2 * (0.5 * t)) / area
        yc = (a1 * (0.5 * t) + a2 * (t + 0.5 * (h - t))) / area
        i11 = (b * t**3 / 12.0 + a1 * (0.5 * t - yc) ** 2) + (
            t * (h - t) ** 3 / 12.0 + a2 * (t + 0.5 * (h - t) - yc) ** 2
        )
        i22 = (t * b**3 / 12.0 + a1 * (0.5 * b - xc) ** 2) + (
            (h - t) * t**3 / 12.0 + a2 * (0.5 * t - xc) ** 2
        )
        i12 = a1 * (0.5 * b - xc) * (0.5 * t - yc) + a2 * (0.5 * t - xc) * (t + 0.5 * (h - t) - yc)
        j = ((b + h - t) * (t**3)) / 3.0
        return area, i11, i12, i22, max(j, 1e-6)

    raise SolverBackendError(f"Unsupported general beam profile: {profile!r}.")


def emit_beam_section_cards(
    elset: str,
    material_name: str,
    profile: str,
    params: dict[str, Any],
    direction: tuple[float, float, float],
    *,
    truss: bool = False,
) -> list[str]:
    """Emit CalculiX ``*BEAM SECTION`` or ``*SOLID SECTION`` (for truss)."""
    if truss:
        area = positive_float(params.get("area", params.get("width", 10.0) * params.get("height", 10.0)), label="Truss area")
        return [f"*SOLID SECTION, ELSET={elset}, MATERIAL={material_name}", f"{area:.12g}"]

    dir_line = ", ".join(f"{float(v):.12g}" for v in direction)
    prof = str(profile or "Rect").strip()

    if prof == "Rect":
        w = positive_float(params.get("width", 10.0), label="Beam width")
        h = positive_float(params.get("height", 10.0), label="Beam height")
        return [
            f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=RECT",
            f"{w:.12g}, {h:.12g}",
            dir_line,
        ]
    if prof == "Circ":
        r = positive_float(params.get("radius", 0.5 * float(params.get("width", 10.0))), label="Beam radius")
        return [
            f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=CIRC",
            f"{r:.12g}, {r:.12g}",
            dir_line,
        ]
    if prof == "Pipe":
        r_out = positive_float(params.get("radius", 0.5 * float(params.get("width", 20.0))), label="Pipe outer radius")
        t_wall = positive_float(params.get("wall_thickness", 2.0), label="Pipe wall thickness")
        if t_wall >= r_out:
            raise SolverBackendError("Pipe wall thickness must be smaller than outer radius.")
        return [
            f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=PIPE",
            f"{r_out:.12g}, {t_wall:.12g}",
            dir_line,
        ]
    if prof == "Box":
        a = positive_float(params.get("width", 20.0), label="Box width")
        b = positive_float(params.get("height", 20.0), label="Box height")
        t = positive_float(params.get("wall_thickness", 2.0), label="Box wall thickness")
        if 2.0 * t >= min(a, b):
            raise SolverBackendError("Box wall thickness must be less than half of width and height.")
        return [
            f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=BOX",
            f"{a:.12g}, {b:.12g}, {t:.12g}, {t:.12g}, {t:.12g}, {t:.12g}",
            dir_line,
        ]

    # I-Beam, L-Section, T-Section, General -> CalculiX SECTION=GENERAL
    area, i11, i12, i22, j = _general_beam_properties(prof, params)
    # CalculiX *BEAM GENERAL SECTION expects: A, I11, I12, I22, k_shear
    return [
        f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=GENERAL",
        f"{area:.12g}, {i11:.12g}, {i12:.12g}, {i22:.12g}, {j:.12g}",
        dir_line,
    ]


def format_element_card_lines(elem_id: int, node_ids_1based: np.ndarray | list[int] | tuple[int, ...]) -> list[str]:
    """Format one CalculiX ``*ELEMENT`` entry, wrapping at <=16 items per line (splitline limit).

    For elements with >15 nodes (such as ``C3D20``/``C3D20R`` with 20 nodes -> 21 entries),
    CalculiX requires a trailing comma on the first line and the remaining node IDs on
    continuation line(s).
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


def emit_point_mass_cards(
    node_ids_1based: list[int],
    total_mass: float,
    *,
    elset: str,
    element_start: int,
    weights: list[float] | None = None,
) -> tuple[list[str], int]:
    """Emit CalculiX ``*ELEMENT, TYPE=MASS`` + ``*MASS`` cards for point or surface mass."""
    m_tot = positive_float(total_mass, label="Point/Surface mass")
    if not node_ids_1based:
        raise SolverBackendError(f"Mass section {elset!r} has no target nodes.")
    if weights is None:
        per_node = [m_tot / len(node_ids_1based)] * len(node_ids_1based)
    else:
        w_arr = np.asarray(weights, dtype=float)
        w_sum = float(w_arr.sum())
        if w_sum <= 1e-16:
            per_node = [m_tot / len(node_ids_1based)] * len(node_ids_1based)
        else:
            per_node = (m_tot * (w_arr / w_sum)).tolist()

    lines: list[str] = []
    elem_id = int(element_start)
    groups: dict[str, list[int]] = {}
    for nid, m_val in zip(node_ids_1based, per_node):
        if m_val <= 1e-18:
            continue
        groups.setdefault(f"{m_val:.8g}", []).append(int(nid))
    for g_idx, (m_text, nids) in enumerate(groups.items(), start=1):
        sub_elset = f"{elset}_{g_idx}"[:72]
        lines.append(f"*ELEMENT, TYPE=MASS, ELSET={sub_elset}")
        for nid in nids:
            lines.append(f"{elem_id}, {nid}")
            elem_id += 1
        lines.extend([f"*MASS, ELSET={sub_elset}", m_text])
    return lines, elem_id


def emit_gap_elements(
    node_ids_1based: list[int],
    normals: np.ndarray,
    *,
    elset: str,
    element_start: int,
    node_start: int,
    clearance: float = 0.0,
    spring_stiffness: float = 1e8,
    coords: np.ndarray | None = None,
) -> tuple[list[str], list[str], int, int]:
    """Emit CalculiX ``GAPUNI`` compression-only support elements + fixed backing nodes.

    The gap direction and clearance come from the ``*GAP`` card, so a backing
    node may sit anywhere; given *coords* (one row per surface node) it sits
    on its surface node, which lets the results find the reaction there.

    Returns ``(model_lines, boundary_lines, next_element, next_node)``.
    """
    model_lines: list[str] = []
    boundary_lines: list[str] = []
    elem_id = int(element_start)
    nid_back = int(node_start)

    # Group by rounded normal direction so parallel faces share one *GAP card.
    groups: dict[tuple[float, float, float], list[tuple[int, int]]] = {}
    back_nodes_lines: list[str] = []
    back_nids: list[int] = []

    places = (
        np.zeros((len(node_ids_1based), 3)) if coords is None else np.asarray(coords, dtype=float).reshape(-1, 3)
    )
    for nid, nrm, xyz in zip(node_ids_1based, np.asarray(normals, dtype=float), places):
        nvec = nrm / max(float(np.linalg.norm(nrm)), 1e-30)
        key = (round(float(nvec[0]), 5), round(float(nvec[1]), 5), round(float(nvec[2]), 5))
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

    for g_idx, (n_key, pairs) in enumerate(groups.items(), start=1):
        sub_elset = f"{elset}_{g_idx}"[:72]
        model_lines.append(f"*ELEMENT, TYPE=GAPUNI, ELSET={sub_elset}")
        for surf_n, back_n in pairs:
            model_lines.append(f"{elem_id}, {surf_n}, {back_n}")
            elem_id += 1
        model_lines.extend(
            [
                f"*GAP, ELSET={sub_elset}",
                f"{float(clearance):.12g}, {n_key[0]:.12g}, {n_key[1]:.12g}, {n_key[2]:.12g}, , {float(spring_stiffness):.12g}, 1.0e-3",
            ]
        )

    return model_lines, boundary_lines, elem_id, nid_back
