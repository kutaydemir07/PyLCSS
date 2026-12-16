# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Direct lightweight FEA mesh export for lattices: 1-D Beams (B31/B32) and 2-D TPMS Shells (S3/S6).

Enables fast structural and thermal CalculiX solves of strut, conformal, Voronoi,
and thin-walled TPMS lattices without generating millions of 3-D solid tetrahedra.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from skimage.measure import marching_cubes

from .lattice_cad import BeamLattice


def _boundary_node_sets(nodes: np.ndarray, tol_frac: float = 0.02) -> dict[str, np.ndarray]:
    """Identify 1-based node IDs lying on each of the 6 bounding-box faces."""
    pts = np.asarray(nodes, dtype=float).reshape((-1, 3))
    if not len(pts):
        return {}
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    tol = np.maximum(span * float(tol_frac), 1e-4)
    return {
        "N_XMIN": np.flatnonzero(pts[:, 0] <= lo[0] + tol[0]) + 1,
        "N_XMAX": np.flatnonzero(pts[:, 0] >= hi[0] - tol[0]) + 1,
        "N_YMIN": np.flatnonzero(pts[:, 1] <= lo[1] + tol[1]) + 1,
        "N_YMAX": np.flatnonzero(pts[:, 1] >= hi[1] - tol[1]) + 1,
        "N_ZMIN": np.flatnonzero(pts[:, 2] <= lo[2] + tol[2]) + 1,
        "N_ZMAX": np.flatnonzero(pts[:, 2] >= hi[2] - tol[2]) + 1,
    }


def _emit_id_lines(ids: np.ndarray, per_line: int = 12) -> list[str]:
    vals = [int(v) for v in ids]
    return [
        ", ".join(str(v) for v in vals[i : i + per_line])
        for i in range(0, len(vals), per_line)
    ]


def _mesh_only_comments(include_material: bool, material_name: str) -> list[str]:
    if include_material:
        return []
    return [
        "** Mesh only: nodes, elements, node sets and section sizes. No material,",
        f"** step, load or support. Define *MATERIAL, NAME={material_name} in the",
        "** analysis deck before *INCLUDE-ing this file.",
    ]


def _emit_extra_sets(lines: list[str], node_sets: dict[str, np.ndarray] | None) -> None:
    for name, ids in (node_sets or {}).items():
        ids = np.unique(np.asarray(ids, dtype=np.int64).reshape(-1))
        if len(ids):
            lines.append(f"*NSET, NSET={name}")
            lines.extend(_emit_id_lines(ids + 1))


def beam_lattice_to_calculix_deck(
    lattice: BeamLattice,
    *,
    element_type: str = "B32R",
    young_mpa: float = 210000.0,
    poisson: float = 0.30,
    density_t_mm3: float = 7.85e-9,
    radius_bins: int = 12,
    include_compression_step: bool = False,
    compression_axis: str = "Z",
    compression_disp_mm: float = -0.1,
    output_path: str | Path | None = None,
    mid_nodes: np.ndarray | None = None,
    material_name: str = "MAT_LATTICE",
    include_material: bool = True,
    extra_node_sets: dict[str, np.ndarray] | None = None,
    heading: str | None = None,
) -> str:
    """Export a ``BeamLattice`` (strut, conformal, or Voronoi) to a CalculiX ``B32R``/``B32``/``B31`` deck.

    ``mid_nodes`` (one point per beam) places the quadratic middle node off
    the chord, so a curved member keeps its shape. ``include_material=False``
    writes a mesh-only file: sections refer to ``material_name``, which the
    including analysis deck defines. ``extra_node_sets`` holds 0-based node
    indices.

    CalculiX requires quadratic beam elements (``B32``/``B32R``) for circular
    cross-sections (``SECTION=CIRC``). When linear ``B31``/``B31R`` is
    explicitly requested, an area-equivalent square ``SECTION=RECT`` is emitted.
    Beams are grouped by quantized radius and orientation so every
    ``*BEAM SECTION`` local 1-axis normal is guaranteed non-parallel to the beam.
    """
    etype = str(element_type or "B32R").strip().upper()
    if etype not in {"B31", "B31R", "B32", "B32R"}:
        raise ValueError(f"Unsupported beam element type {etype!r}; choose B31, B31R, B32, or B32R.")
    quadratic = etype.startswith("B32")

    nodes = np.asarray(lattice.nodes, dtype=float).copy()
    beams = np.asarray(lattice.beams, dtype=np.int64)
    mean_r = np.mean(np.asarray(lattice.radii, dtype=float), axis=1)
    if not len(beams):
        raise ValueError("Cannot export an empty BeamLattice to CalculiX.")

    # Build quadratic mid-nodes if B32 / B32R requested
    if quadratic:
        mids = (np.asarray(mid_nodes, dtype=float).reshape((-1, 3)) if mid_nodes is not None
                else 0.5 * (nodes[beams[:, 0]] + nodes[beams[:, 1]]))
        if len(mids) != len(beams):
            raise ValueError("Give one middle node per beam.")
        n_orig = len(nodes)
        all_nodes = np.vstack([nodes, mids])
        mid_ids = np.arange(n_orig, n_orig + len(beams), dtype=np.int64)
    else:
        all_nodes = nodes
        mid_ids = None

    # Quantize beam radii into <= radius_bins sections for compact decks
    r_min, r_max = float(mean_r.min()), float(mean_r.max())
    n_bins = max(1, int(radius_bins))
    if r_max - r_min <= 1e-9 * max(r_max, 1.0) or n_bins == 1:
        bin_ids = np.zeros(len(beams), dtype=int)
        bin_radii = [0.5 * (r_min + r_max)]
    else:
        edges = np.linspace(r_min, r_max, n_bins + 1)
        bin_ids = np.clip(np.digitize(mean_r, edges[1:-1]), 0, n_bins - 1)
        bin_radii = [
            float(np.mean(mean_r[bin_ids == b])) if np.any(bin_ids == b) else 0.5 * (edges[b] + edges[b + 1])
            for b in range(n_bins)
        ]

    # Split each radius bin into horizontal/oblique (normal = 0,0,1) vs vertical (normal = 1,0,0)
    dirs = nodes[beams[:, 1]] - nodes[beams[:, 0]]
    lens = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    unit_dirs = dirs / lens
    is_vertical = np.abs(unit_dirs[:, 2]) >= 0.90

    lines: list[str] = [
        "*HEADING",
        heading or f"PyLCSS 1-D Beam Lattice Model ({lattice.family or 'strut'}, {len(beams)} {etype} elements)",
        *_mesh_only_comments(include_material, material_name),
        "*NODE, NSET=NALL",
    ]
    for idx, pt in enumerate(all_nodes, start=1):
        lines.append(f"{idx}, {pt[0]:.10g}, {pt[1]:.10g}, {pt[2]:.10g}")

    # Emit element groups and matching *BEAM SECTION cards
    section_cards: list[str] = []
    elem_id = 1
    elset_names: list[str] = []
    for b_idx, r_val in enumerate(bin_radii):
        for v_flag, tag, normal in ((False, "H", "0.0, 0.0, 1.0"), (True, "V", "1.0, 0.0, 0.0")):
            sel = np.flatnonzero((bin_ids == b_idx) & (is_vertical == v_flag))
            if not sel.size:
                continue
            elset = f"EL_B{b_idx + 1}_{tag}"
            elset_names.append(elset)
            lines.append(f"*ELEMENT, TYPE={etype}, ELSET={elset}")
            for i_beam in sel:
                n1 = int(beams[i_beam, 0]) + 1
                n2 = int(beams[i_beam, 1]) + 1
                if quadratic and mid_ids is not None:
                    nm = int(mid_ids[i_beam]) + 1
                    lines.append(f"{elem_id}, {n1}, {nm}, {n2}")
                else:
                    lines.append(f"{elem_id}, {n1}, {n2}")
                elem_id += 1
            if quadratic:
                section_cards.extend(
                    [
                        f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=CIRC",
                        f"{r_val:.10g}, {r_val:.10g}",
                        normal,
                    ]
                )
            else:
                # CalculiX prohibits SECTION=CIRC on linear B31 beams; use area-equivalent square
                eq_side = r_val * math.sqrt(math.pi)
                section_cards.extend(
                    [
                        f"*BEAM SECTION, ELSET={elset}, MATERIAL={material_name}, SECTION=RECT",
                        f"{eq_side:.10g}, {eq_side:.10g}",
                        normal,
                    ]
                )

    lines.append("*ELSET, ELSET=EALL")
    lines.extend(", ".join(elset_names[i : i + 8]) for i in range(0, len(elset_names), 8))

    # Boundary face node sets (on original beam corner nodes)
    bsets = _boundary_node_sets(nodes)
    for name, nids in bsets.items():
        if len(nids):
            lines.append(f"*NSET, NSET={name}")
            lines.extend(_emit_id_lines(nids))

    _emit_extra_sets(lines, extra_node_sets)
    if include_material:
        lines.extend(
            [
                f"*MATERIAL, NAME={material_name}",
                "*ELASTIC",
                f"{float(young_mpa):.10g}, {float(poisson):.10g}",
                "*DENSITY",
                f"{float(density_t_mm3):.10g}",
            ]
        )
    lines.extend(section_cards)

    if include_compression_step:
        ax = str(compression_axis or "Z").strip().upper()
        dof = {"X": 1, "Y": 2, "Z": 3}.get(ax, 3)
        fix_set = f"N_{ax}MIN"
        load_set = f"N_{ax}MAX"
        lines.extend(
            [
                "*STEP",
                "*STATIC",
                "*BOUNDARY",
                f"{fix_set}, 1, 6, 0.0",
                f"{load_set}, {dof}, {dof}, {float(compression_disp_mm):.10g}",
                "*NODE FILE",
                "U, RF",
                "*EL FILE",
                "S, E",
                "*END STEP",
            ]
        )

    deck = "\n".join(lines) + "\n"
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(deck, encoding="utf-8")
    return deck


def extract_tpms_midsurface(
    implicit_field: np.ndarray,
    envelope_sdf: np.ndarray,
    spacing: tuple[float, float, float] | np.ndarray,
    origin: tuple[float, float, float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the zero-isosurface ``f = 0`` TPMS midsurface clipped inside ``envelope_sdf > 0``.

    Returns ``(vertices, triangles)`` in model coordinates, suitable for direct
    2-D CalculiX shell analysis (``S3``/``S6``) or heat-transfer surface studies.
    """
    import trimesh

    f = np.asarray(implicit_field, dtype=np.float32)
    env = np.asarray(envelope_sdf, dtype=np.float32)
    if f.shape != env.shape or f.ndim != 3:
        raise ValueError("TPMS midsurface extraction requires matching 3-D implicit and envelope fields.")
    sp = tuple(float(s) for s in spacing)
    org = np.asarray(origin, dtype=np.float64)[:3]

    verts, faces, _, _ = marching_cubes(f, level=0.0, spacing=sp, allow_degenerate=False)
    verts_world = verts.astype(np.float64) + org[None, :]

    # Keep triangles whose centroids lie inside the closed CAD/STL envelope
    centroids_idx = np.rint(verts[faces].mean(axis=1) / np.asarray(sp, dtype=float)[None, :]).astype(int)
    for ax in range(3):
        centroids_idx[:, ax] = np.clip(centroids_idx[:, ax], 0, env.shape[ax] - 1)
    inside = env[centroids_idx[:, 0], centroids_idx[:, 1], centroids_idx[:, 2]] > 0.0
    kept_faces = faces[inside]
    if not len(kept_faces):
        raise ValueError("No TPMS midsurface triangles fall inside the closed envelope.")

    mesh = trimesh.Trimesh(verts_world, kept_faces, process=True)
    mesh.merge_vertices()
    f_arr = np.asarray(mesh.faces, dtype=np.int64)
    valid = (f_arr[:, 0] != f_arr[:, 1]) & (f_arr[:, 1] != f_arr[:, 2]) & (f_arr[:, 0] != f_arr[:, 2])
    mesh.update_faces(valid)
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64)


def tpms_midsurface_to_calculix_deck(
    vertices: np.ndarray,
    faces: np.ndarray,
    wall_thickness_mm: float,
    *,
    element_type: str = "S3",
    young_mpa: float = 210000.0,
    poisson: float = 0.30,
    density_t_mm3: float = 7.85e-9,
    include_compression_step: bool = False,
    compression_axis: str = "Z",
    compression_disp_mm: float = -0.1,
    output_path: str | Path | None = None,
    nodal_thickness: np.ndarray | None = None,
    material_name: str = "MAT_TPMS",
    include_material: bool = True,
    extra_node_sets: dict[str, np.ndarray] | None = None,
    heading: str | None = None,
) -> str:
    """Export a TPMS midsurface triangulation directly to a CalculiX ``S3``/``S6`` shell deck.

    ``nodal_thickness`` (one value per vertex) writes ``*NODAL THICKNESS`` for
    a graded wall; ``wall_thickness_mm`` is then only the section's nominal
    value. ``include_material=False`` writes a mesh-only file, as for beams.
    """
    etype = str(element_type or "S3").strip().upper()
    if etype not in {"S3", "S6"}:
        raise ValueError(f"Unsupported TPMS shell element type {etype!r}; choose S3 or S6.")
    t_val = float(wall_thickness_mm)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError("TPMS shell wall_thickness_mm must be positive.")

    verts = np.asarray(vertices, dtype=float).reshape((-1, 3))
    tris = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    if not len(tris):
        raise ValueError("Cannot export an empty TPMS midsurface to CalculiX.")

    if etype == "S6":
        # Create unique mid-edge nodes for quadratic 6-node shells (n1, n2, n3, m12, m23, m31)
        edge_to_mid: dict[tuple[int, int], int] = {}
        extra_nodes: list[np.ndarray] = []
        s6_elems = np.empty((len(tris), 6), dtype=np.int64)
        base_n = len(verts)
        for ei, (a, b, c) in enumerate(tris):
            ia, ib, ic = int(a), int(b), int(c)
            mids = []
            for u, v in ((ia, ib), (ib, ic), (ic, ia)):
                key = (min(u, v), max(u, v))
                mid_idx = edge_to_mid.get(key)
                if mid_idx is None:
                    mid_idx = base_n + len(extra_nodes)
                    edge_to_mid[key] = mid_idx
                    extra_nodes.append(0.5 * (verts[u] + verts[v]))
                mids.append(mid_idx)
            s6_elems[ei] = (ia, ib, ic, mids[0], mids[1], mids[2])
        all_nodes = np.vstack([verts, np.asarray(extra_nodes, dtype=float)]) if extra_nodes else verts
        elems = s6_elems
    else:
        all_nodes = verts
        elems = tris

    lines: list[str] = [
        "*HEADING",
        heading or f"PyLCSS 2-D TPMS Shell Model ({len(elems)} {etype} elements, t={t_val:.4g} mm)",
        *_mesh_only_comments(include_material, material_name),
        "*NODE, NSET=NALL",
    ]
    for idx, pt in enumerate(all_nodes, start=1):
        lines.append(f"{idx}, {pt[0]:.10g}, {pt[1]:.10g}, {pt[2]:.10g}")

    lines.append(f"*ELEMENT, TYPE={etype}, ELSET=EL_TPMS")
    for ei, row in enumerate(elems, start=1):
        node_str = ", ".join(str(int(n) + 1) for n in row)
        lines.append(f"{ei}, {node_str}")

    bsets = _boundary_node_sets(all_nodes)
    for name, nids in bsets.items():
        if len(nids):
            lines.append(f"*NSET, NSET={name}")
            lines.extend(_emit_id_lines(nids))

    _emit_extra_sets(lines, extra_node_sets)
    if include_material:
        lines.extend(
            [
                f"*MATERIAL, NAME={material_name}",
                "*ELASTIC",
                f"{float(young_mpa):.10g}, {float(poisson):.10g}",
                "*DENSITY",
                f"{float(density_t_mm3):.10g}",
            ]
        )
    nodal = None
    if nodal_thickness is not None:
        nodal = np.asarray(nodal_thickness, dtype=float).reshape(-1)
        if len(nodal) != len(verts) or not np.all(np.isfinite(nodal)) or np.any(nodal <= 0.0):
            raise ValueError("Give one positive shell thickness per midsurface vertex.")
        if etype == "S6":
            # A quadratic edge node takes the mean of its edge's end nodes.
            pairs = np.asarray(sorted(edge_to_mid, key=edge_to_mid.get), dtype=np.int64).reshape((-1, 2))
            nodal = np.concatenate([nodal, 0.5 * (nodal[pairs[:, 0]] + nodal[pairs[:, 1]])]) if len(pairs) else nodal
    lines.extend(
        [
            f"*SHELL SECTION, ELSET=EL_TPMS, MATERIAL={material_name}"
            + (", NODAL THICKNESS" if nodal is not None else ""),
            f"{t_val:.10g}",
        ]
    )
    if nodal is not None:
        lines.append("*NODAL THICKNESS")
        lines.extend(f"{index}, {value:.8g}" for index, value in enumerate(nodal, start=1))

    if include_compression_step:
        ax = str(compression_axis or "Z").strip().upper()
        dof = {"X": 1, "Y": 2, "Z": 3}.get(ax, 3)
        fix_set = f"N_{ax}MIN"
        load_set = f"N_{ax}MAX"
        lines.extend(
            [
                "*STEP",
                "*STATIC",
                "*BOUNDARY",
                f"{fix_set}, 1, 6, 0.0",
                f"{load_set}, {dof}, {dof}, {float(compression_disp_mm):.10g}",
                "*NODE FILE",
                "U, RF",
                "*EL FILE",
                "S, E",
                "*END STEP",
            ]
        )

    deck = "\n".join(lines) + "\n"
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(deck, encoding="utf-8")
    return deck


def export_lattice_mesh_formats(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Export a lattice surface triangulation to ``.stl``, ``.obj``, ``.ply``, or ``.vtu``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = target.suffix.lower()
    if ext == ".vtu":
        import meshio

        meshio.write(
            target,
            meshio.Mesh(np.asarray(vertices, dtype=float), [("triangle", np.asarray(faces, dtype=np.int64))]),
            file_format="vtu",
        )
        return target
    import trimesh

    mesh = trimesh.Trimesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64), process=False)
    mesh.export(str(target))
    return target


__all__ = [
    "beam_lattice_to_calculix_deck",
    "export_lattice_mesh_formats",
    "extract_tpms_midsurface",
    "tpms_midsurface_to_calculix_deck",
]
