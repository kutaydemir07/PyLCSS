# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Import external FEA meshes (.inp, .msh, .unv, .vtk, .vtu) with sets and surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_elements import convert_pyramids_to_wedges


_CCX_SOLID_TYPES = {
    "C3D4": "tetra",
    "C3D10": "tetra10",
    "C3D10T": "tetra10",
    "C3D8": "hexahedron",
    "C3D8R": "hexahedron",
    "C3D8I": "hexahedron",
    "C3D20": "hexahedron20",
    "C3D20R": "hexahedron20",
    "C3D6": "wedge",
    "C3D15": "wedge15",
}
_CCX_SHELL_TYPES = {
    "S3": "triangle",
    "S6": "triangle6",
    "S4": "quad",
    "S4R": "quad",
    "S8": "quad8",
    "S8R": "quad8",
    "M3D3": "triangle",
    "M3D4": "quad",
    "M3D6": "triangle6",
    "M3D8": "quad8",
}
_CCX_2D_TYPES = {
    "CPS3": "triangle", "CPS6": "triangle6", "CPS4": "quad", "CPS4R": "quad", "CPS8": "quad8", "CPS8R": "quad8",
    "CPE3": "triangle", "CPE6": "triangle6", "CPE4": "quad", "CPE4R": "quad", "CPE8": "quad8", "CPE8R": "quad8",
    "CAX3": "triangle", "CAX6": "triangle6", "CAX4": "quad", "CAX4R": "quad", "CAX8": "quad8", "CAX8R": "quad8",
}
_CCX_EXPECTED_NODES = {
    "C3D4": 4, "C3D10": 10, "C3D10T": 10,
    "C3D8": 8, "C3D8R": 8, "C3D8I": 8, "C3D20": 20, "C3D20R": 20,
    "C3D6": 6, "C3D15": 15,
    "S3": 3, "S4": 4, "S4R": 4, "S6": 6, "S8": 8, "S8R": 8,
    "M3D3": 3, "M3D4": 4, "M3D6": 6, "M3D8": 8,
    "CPS3": 3, "CPS4": 4, "CPS4R": 4, "CPS6": 6, "CPS8": 8, "CPS8R": 8,
    "CPE3": 3, "CPE4": 4, "CPE4R": 4, "CPE6": 6, "CPE8": 8, "CPE8R": 8,
    "CAX3": 3, "CAX4": 4, "CAX4R": 4, "CAX6": 6, "CAX8": 8, "CAX8R": 8,
    "B31": 2, "B31R": 2, "B32": 3, "B32R": 3, "T3D2": 2, "T3D3": 3,
}


def _parse_kw_params(header_line: str) -> tuple[str, dict[str, str]]:
    parts = [p.strip() for p in header_line.split(",") if p.strip()]
    kw = parts[0].upper()
    params: dict[str, str] = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            params[k.strip().upper()] = v.strip()
        else:
            params[p.upper()] = "TRUE"
    return kw, params


def _build_volume_or_shell_mesh(
    points: np.ndarray,
    cell_blocks: list[tuple[str, np.ndarray]],
    *,
    is_shell: bool = False,
    model_space: str = "3D",
    imported_nsets: dict[str, np.ndarray] | None = None,
    imported_elsets: dict[str, np.ndarray] | None = None,
    imported_surfaces: dict[str, list[tuple[int, int]]] | None = None,
    source_path: str = "",
) -> Any:
    """Wrap imported points & blocks into PyLCSS's ``VolumeSolidMesh`` or ``ShellSurfaceMesh``."""
    from pylcss.cae.studies.meshing import ShellSurfaceMesh, VolumeSolidMesh

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise SolverBackendError("Imported FEA mesh has invalid or empty node coordinates.")
    if not cell_blocks:
        raise SolverBackendError("Imported FEA mesh contains no supported elements.")

    if is_shell:
        # Build triangular surface connectivity for 3D viewer rendering
        tri_rows: list[np.ndarray] = []
        for ctype, conn in cell_blocks:
            arr = np.asarray(conn, dtype=int)
            cl = str(ctype).lower()
            if cl in ("triangle", "triangle6", "s3", "s6", "m3d3", "m3d6"):
                tri_rows.append(arr[:, :3])
            elif cl in ("quad", "quad8", "s4", "s4r", "s8", "s8r", "m3d4", "m3d8"):
                tri_rows.append(arr[:, [0, 1, 2]])
                tri_rows.append(arr[:, [0, 2, 3]])
        tris = np.vstack(tri_rows) if tri_rows else np.zeros((0, 3), dtype=int)
        mesh = ShellSurfaceMesh(pts.T, tris.T)
        mesh.cell_blocks = cell_blocks
        mesh.shell_thickness = 1.0
    else:
        mesh = VolumeSolidMesh(pts, cell_blocks, model_space=model_space)

    mesh.imported_nsets = imported_nsets or {}
    mesh.imported_elsets = imported_elsets or {}
    mesh.imported_surfaces = imported_surfaces or {}
    mesh.imported_source_path = str(source_path)
    return mesh


def import_calculix_inp_mesh(path: str | Path) -> Any:
    """Parse a CalculiX ``.inp`` mesh file (``*NODE``, ``*ELEMENT``, ``*NSET``, ``*ELSET``, ``*SURFACE``)."""
    src = Path(path)
    if not src.is_file():
        raise SolverBackendError(f"FEA mesh file not found: {src}")

    raw_lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    node_map: dict[int, tuple[float, float, float]] = {}
    raw_elem_blocks: list[tuple[str, list[tuple[int, list[int]]]]] = []
    nsets: dict[str, list[int]] = {}
    elsets: dict[str, list[int]] = {}
    surfaces: dict[str, list[tuple[int, int]]] = {}

    mode = ""
    params: dict[str, str] = {}
    pending_elem_id: int | None = None
    pending_elem_nodes: list[int] = []
    cur_elem_list: list[tuple[int, list[int]]] = []
    cur_etype = ""
    expected_nodes = 0

    def _flush_pending_elem() -> None:
        nonlocal pending_elem_id, pending_elem_nodes
        if pending_elem_id is not None and pending_elem_nodes:
            cur_elem_list.append((pending_elem_id, list(pending_elem_nodes)))
            elset_name = params.get("ELSET")
            if elset_name:
                elsets.setdefault(elset_name, []).append(pending_elem_id)
        pending_elem_id = None
        pending_elem_nodes = []

    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("**"):
            continue
        if stripped.startswith("*"):
            _flush_pending_elem()
            kw, params = _parse_kw_params(stripped)
            mode = kw
            if kw == "*ELEMENT":
                cur_etype = params.get("TYPE", "").upper()
                expected_nodes = _CCX_EXPECTED_NODES.get(cur_etype, 0)
                cur_elem_list = []
                raw_elem_blocks.append((cur_etype, cur_elem_list))
            continue

        toks = [t.strip() for t in stripped.split(",") if t.strip()]
        if not toks:
            continue

        if mode == "*NODE":
            if len(toks) >= 3:
                try:
                    nid = int(toks[0])
                    x = float(toks[1])
                    y = float(toks[2])
                    z = float(toks[3]) if len(toks) >= 4 else 0.0
                    node_map[nid] = (x, y, z)
                    nset_name = params.get("NSET")
                    if nset_name:
                        nsets.setdefault(nset_name, []).append(nid)
                except ValueError:
                    continue
        elif mode == "*ELEMENT":
            try:
                nums = [int(t) for t in toks]
            except ValueError:
                continue
            if pending_elem_id is None:
                pending_elem_id = nums[0]
                pending_elem_nodes = nums[1:]
            else:
                pending_elem_nodes.extend(nums)
            if not stripped.endswith(",") and (expected_nodes == 0 or len(pending_elem_nodes) >= expected_nodes):
                _flush_pending_elem()
        elif mode == "*NSET":
            name = params.get("NSET", "")
            if not name:
                continue
            if "GENERATE" in params and len(toks) >= 2:
                start, stop = int(toks[0]), int(toks[1])
                step = int(toks[2]) if len(toks) >= 3 else 1
                nsets.setdefault(name, []).extend(range(start, stop + 1, step))
            else:
                for t in toks:
                    if t.isdigit():
                        nsets.setdefault(name, []).append(int(t))
        elif mode == "*ELSET":
            name = params.get("ELSET", "")
            if not name:
                continue
            if "GENERATE" in params and len(toks) >= 2:
                start, stop = int(toks[0]), int(toks[1])
                step = int(toks[2]) if len(toks) >= 3 else 1
                elsets.setdefault(name, []).extend(range(start, stop + 1, step))
            else:
                for t in toks:
                    if t.isdigit():
                        elsets.setdefault(name, []).append(int(t))
        elif mode == "*SURFACE":
            sname = params.get("NAME", "")
            if sname and len(toks) >= 2 and toks[0].isdigit() and toks[1].upper().startswith("S"):
                try:
                    surfaces.setdefault(sname, []).append((int(toks[0]), int(toks[1][1:])))
                except ValueError:
                    continue

    _flush_pending_elem()
    if not node_map:
        raise SolverBackendError(f"No *NODE records found in {src.name}.")

    sorted_nids = sorted(node_map)
    nid_to_idx = {nid: idx for idx, nid in enumerate(sorted_nids)}
    points = np.asarray([node_map[nid] for nid in sorted_nids], dtype=float)

    cell_blocks: list[tuple[str, np.ndarray]] = []
    is_shell = False
    model_space = "3D"
    for etype, elist in raw_elem_blocks:
        if not elist:
            continue
        if etype in _CCX_SOLID_TYPES or etype in _CCX_SHELL_TYPES or etype in _CCX_2D_TYPES:
            rows = []
            for _eid, nlist in elist:
                if all(n in nid_to_idx for n in nlist):
                    rows.append([nid_to_idx[n] for n in nlist])
            if rows:
                cell_blocks.append((etype, np.asarray(rows, dtype=int)))
                if etype in _CCX_SHELL_TYPES:
                    is_shell = True
                elif etype.startswith("CPS"):
                    model_space = "Plane Stress"
                elif etype.startswith("CPE"):
                    model_space = "Plane Strain"
                elif etype.startswith("CAX"):
                    model_space = "Axisymmetric"

    nsets_0based = {
        name: np.asarray([nid_to_idx[n] for n in vals if n in nid_to_idx], dtype=int)
        for name, vals in nsets.items()
    }
    elsets_arr = {name: np.asarray(vals, dtype=int) for name, vals in elsets.items()}
    return _build_volume_or_shell_mesh(
        points,
        cell_blocks,
        is_shell=is_shell,
        model_space=model_space,
        imported_nsets=nsets_0based,
        imported_elsets=elsets_arr,
        imported_surfaces=surfaces,
        source_path=str(src),
    )


def import_fea_mesh(path: str | Path) -> Any:
    """Import an FEA mesh from ``.inp``, ``.msh``, ``.unv``, ``.vtk``, or ``.vtu``."""
    src = Path(path)
    if not src.is_file():
        raise SolverBackendError(f"FEA mesh file not found: {src}")
    suffix = src.suffix.lower()
    if suffix == ".inp":
        return import_calculix_inp_mesh(src)

    try:
        import meshio
    except ImportError as exc:
        raise SolverBackendError("Importing .msh/.unv/.vtk meshes requires meshio.") from exc

    m = meshio.read(str(src))
    pts = np.asarray(m.points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise SolverBackendError(f"Imported mesh {src.name} contains no nodes.")
    if pts.shape[1] == 2:
        pts = np.column_stack((pts, np.zeros(len(pts), dtype=float)))

    solid_types = {"tetra", "tetra10", "hexahedron", "hexahedron20", "wedge", "wedge15", "pyramid", "pyramid13"}
    shell_types = {"triangle", "triangle6", "quad", "quad8"}
    solid_blocks: list[tuple[str, np.ndarray]] = []
    shell_blocks: list[tuple[str, np.ndarray]] = []

    for blk in m.cells:
        ctype = str(blk.type).lower()
        data = np.asarray(blk.data, dtype=int)
        if data.size == 0:
            continue
        if ctype == "pyramid":
            wtype, wconn = convert_pyramids_to_wedges(data, quadratic=False)
            solid_blocks.append((wtype, wconn))
        elif ctype == "pyramid13":
            wtype, wconn = convert_pyramids_to_wedges(data, quadratic=True)
            solid_blocks.append((wtype, wconn))
        elif ctype in solid_types:
            solid_blocks.append((ctype, data))
        elif ctype in shell_types:
            shell_blocks.append((ctype, data))

    nsets = {
        str(k): np.asarray(v, dtype=int).reshape(-1)
        for k, v in (getattr(m, "point_sets", None) or {}).items()
    }
    if solid_blocks:
        return _build_volume_or_shell_mesh(
            pts, solid_blocks, is_shell=False, imported_nsets=nsets, source_path=str(src)
        )
    if shell_blocks:
        return _build_volume_or_shell_mesh(
            pts, shell_blocks, is_shell=True, imported_nsets=nsets, source_path=str(src)
        )
    raise SolverBackendError(f"No supported 3D solid or shell elements found in {src.name}.")


__all__ = [
    "import_calculix_inp_mesh",
    "import_fea_mesh",
]
