# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Meshes from other programs: Abaqus and CalculiX, Gmsh, UNV, Nastran and VTK files."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError

_SOLIDS = {"tetra": 4, "tetra10": 10, "hexahedron": 8, "hexahedron20": 20, "wedge": 6, "wedge15": 15}
# CalculiX has no pyramids: each becomes a wedge with one edge collapsed onto the apex.
_PYRAMID_AS_WEDGE = (1, 0, 4, 2, 3, 4)
_SHELLS = {"triangle": 3, "triangle6": 6, "quad": 4, "quad8": 8}
_SHELL_CELLS = {3: "triangles", 4: "quads", 6: "triangles6", 8: "quads8"}

# Element types of Abaqus and CalculiX. Suffixes such as R, I, H, T only change how the solver integrates.
_INP_SOLIDS = {"C3D4": "tetra", "C3D10": "tetra10", "C3D8": "hexahedron", "C3D20": "hexahedron20",
               "C3D6": "wedge", "C3D15": "wedge15"}
# Mesh generators write the faces of a sheet as shells, membranes or 2D elements. The study says which they are.
_INP_SHELLS = {f"{family}{nodes}": cell for family in ("S", "M3D", "CPS", "CPE", "CAX")
               for nodes, cell in ((3, "triangle"), (4, "quad"), (6, "triangle6"), (8, "quad8"))}
_INP_SUFFIXES = "RIHMT"

# Formats that Gmsh reads and meshio does not, or only in part.
_READ_BY_GMSH = frozenset({".unv", ".bdf", ".nas"})

Cells = list[tuple[str, np.ndarray]]


def import_fea_mesh(path: str | Path) -> Any:
    """The mesh of an ``.inp``, ``.msh``, ``.unv``, ``.bdf``, ``.nas``, ``.vtk`` or ``.vtu`` file.

    Of a file with solids and the faces around them, the solids are the mesh.
    """
    source = Path(path)
    if not source.is_file():
        raise SolverBackendError(f"FEA mesh file not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".inp":
        return _read_inp(source)
    points, cells = _read_through_gmsh(source) if suffix in _READ_BY_GMSH else _read_with_meshio(source)
    solids: Cells = []
    for kind, nodes in cells:
        if kind == "pyramid":
            solids.append(("wedge", nodes[:, _PYRAMID_AS_WEDGE]))
        elif kind in _SOLIDS:
            solids.append((kind, nodes))
    if solids:
        return _solid_mesh(points, solids)
    shells = [(kind, nodes) for kind, nodes in cells if kind in _SHELLS]
    if shells:
        return _shell_mesh(points, shells)
    raise SolverBackendError(f"No supported solid or shell elements found in {source.name}.")


# Readers -------------------------------------------------------------------------------------


def _read_with_meshio(source: Path) -> tuple[np.ndarray, Cells]:
    import meshio

    try:
        data = meshio.read(str(source))
    except KeyError as exc:  # The name of an element type that meshio does not know
        raise SolverBackendError(f"{source.name}: elements of type {exc.args[0]} are not supported.") from None
    points = np.asarray(data.points, dtype=float)
    if points.ndim == 2 and points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    return points, [(str(block.type), np.asarray(block.data, dtype=int)) for block in data.cells if len(block.data)]


def _read_through_gmsh(source: Path) -> tuple[np.ndarray, Cells]:
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_gmsh_cli import resolve_gmsh_executable
    from pylcss.cae.solver_backends.execution import run_process

    executable = resolve_gmsh_executable()
    if executable is None:
        raise SolverBackendError(f"Gmsh reads {source.suffix} files, but it was not found.")
    with tempfile.TemporaryDirectory(prefix="pylcss_mesh_import_") as folder:
        target = Path(folder) / "mesh.msh"
        run_process([str(executable), str(source.resolve()), "-save", "-save_all", "-format", "msh2", "-o", str(target)],
                    cwd=Path(folder), timeout_s=600.0)
        if not target.is_file():
            raise SolverBackendError(f"Gmsh could not read {source.name}.")
        return _read_with_meshio(target)


def _inp_cell(element_type: str) -> tuple[str, str] | None:
    """Family ("solid" or "shell") and meshio cell of an Abaqus element type."""
    name = element_type.upper()
    while name:
        if name in _INP_SOLIDS:
            return "solid", _INP_SOLIDS[name]
        if name in _INP_SHELLS:
            return "shell", _INP_SHELLS[name]
        if name[-1] not in _INP_SUFFIXES:
            return None
        name = name[:-1]
    return None


def _inp_blocks(source: Path) -> tuple[dict[int, tuple[float, ...]], dict[str, list[list[int]]]]:
    """Coordinates by node number, and the numbers of all data lines of each element type."""
    nodes: dict[int, tuple[float, ...]] = {}
    elements: dict[str, list[list[int]]] = {}
    keyword, rows = "", []
    continued = False
    for raw in source.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            keyword, *options = (part.strip() for part in line.split(","))
            keyword, continued = keyword.upper(), False
            if keyword == "*ELEMENT":
                kind = next((value.strip().upper() for name, _, value in (option.partition("=") for option in options)
                             if name.strip().upper() == "TYPE"), "")
                rows = elements.setdefault(kind, [])
            continue
        values = [value for value in (part.strip() for part in line.split(",")) if value]
        if keyword == "*NODE":
            x, y, z = (*(float(value) for value in values[1:4]), 0.0, 0.0)[:3]
            nodes[int(values[0])] = (x, y, z)
        elif keyword == "*ELEMENT":
            numbers = [int(value) for value in values]
            if continued:
                rows[-1].extend(numbers)
            else:
                rows.append(numbers)
            # An element continues on the next line after a comma at the end of this one.
            continued = line.endswith(",")
    return nodes, elements


def _read_inp(source: Path) -> Any:
    try:
        nodes, elements = _inp_blocks(source)
    except (ValueError, IndexError):
        raise SolverBackendError(f"{source.name}: a line below *NODE or *ELEMENT is not a list of numbers.") from None
    if not nodes:
        raise SolverBackendError(f"No *NODE records found in {source.name}.")
    index = {number: position for position, number in enumerate(sorted(nodes))}
    points = np.asarray([nodes[number] for number in index], dtype=float)
    families: dict[str, Cells] = {}
    for element_type, rows in elements.items():
        known = _inp_cell(element_type)
        if known is None:
            continue
        family, cell = known
        width = {**_SOLIDS, **_SHELLS}[cell]
        if any(len(row) != width + 1 for row in rows):
            raise SolverBackendError(f"{source.name}: an element of type {element_type} does not have {width} nodes.")
        try:
            connectivity = np.asarray([[index[node] for node in row[1:]] for row in rows], dtype=int)
        except KeyError as exc:
            raise SolverBackendError(
                f"{source.name}: an element of type {element_type} uses node {exc.args[0]}, which has no "
                "*NODE record.") from None
        families.setdefault(family, []).append((cell, connectivity))
    if "solid" in families:
        # Gmsh and other mesh generators also write the faces of the solid.
        return _solid_mesh(points, families["solid"])
    if "shell" in families:
        return _shell_mesh(points, families["shell"])
    raise SolverBackendError(f"No supported elements found in {source.name}: "
                             f"it has {', '.join(name or 'no type' for name in elements) or 'no *ELEMENT records'}.")


# Meshes --------------------------------------------------------------------------------------


def _used(points: np.ndarray, cells: Cells) -> tuple[np.ndarray, Cells]:
    """Without the nodes that belong to no element, such as reference points."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise SolverBackendError("The mesh file has invalid node coordinates.")
    used = np.unique(np.concatenate([nodes.ravel() for _kind, nodes in cells]))
    position = np.full(len(points), -1)
    position[used] = np.arange(len(used))
    return points[used], [(kind, position[nodes]) for kind, nodes in cells]


def _solid_mesh(points: np.ndarray, cells: Cells) -> Any:
    from pylcss.cae.studies.meshing import VolumeSolidMesh

    points, cells = _used(points, cells)
    return VolumeSolidMesh(points, cells)


def _shell_mesh(points: np.ndarray, shells: Sequence[tuple[str, np.ndarray]]) -> Any:
    from pylcss.cae.studies.shell_mesh import ShellSurfaceMesh

    points, blocks = _used(points, list(shells))
    rows: dict[str, list[np.ndarray]] = {}
    for _kind, nodes in blocks:
        rows.setdefault(_SHELL_CELLS[nodes.shape[1]], []).append(nodes)
    cells = {name: np.vstack(parts) for name, parts in rows.items()}
    if {"triangles6", "quads8"} & set(cells) and {"triangles", "quads"} & set(cells):
        raise SolverBackendError(
            "The shell mesh mixes linear and quadratic elements. Export it with one element order.")
    return ShellSurfaceMesh(points, cells.pop("triangles", np.empty((0, 3), dtype=int)), **cells)


__all__ = ["import_fea_mesh"]
