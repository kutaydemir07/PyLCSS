# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Tetrahedra for the FEA of a lattice or of the recovered surface of a design.

The surface is made for the export: its triangles are much smaller than the walls and struts. The FEA
gets a copy with edges of about the size of a wall, and Gmsh fills it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .cad_gmsh_cli import (
    ElementLimitError, TooCoarseError, _closed_volume, _filled_volume, _mesh_arrays, resolve_gmsh_executable,
)
from .mesh_untangling import untangled
from .surface_mesh import decimate_surface, remesh_surface

#: Quadratic tetrahedra follow the bending of a wall with edges of this many wall thicknesses.
EDGE_PER_THICKNESS = 1.0
#: Tetrahedra per triangle of the surface, for walls and struts with one or two elements through them.
TETRAHEDRA_PER_TRIANGLE = 2.5
#: Share of the allowed elements that an automatic mesh uses, so that a refined mesh fits as well.
AUTOMATIC_SHARE = 0.2
#: The copy stays this close to the lattice: a share of the thinnest member and of the edges.
DEVIATION_PER_THICKNESS = 0.2
DEVIATION_PER_EDGE = 0.07
#: Angle between two triangles that counts as an edge of the part.
CREASE_ANGLE_DEG = 30.0
_LARGEST_VOLUME_CHANGE = 0.01


def _area(points, faces) -> float:
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return 0.5 * float(np.linalg.norm(normals, axis=1).sum())


def _triangles(area: float, edge: float) -> float:
    """Number of equilateral triangles with this edge length."""
    return area / (0.25 * math.sqrt(3.0) * edge**2)


def automatic_edge_length(surface, thickness: float, max_elements: int) -> float:
    """Edges of one wall or strut thickness, or longer ones if the elements would become too many."""
    area = _area(np.asarray(surface["vertices"], dtype=float), np.asarray(surface["faces"]))
    allowed = AUTOMATIC_SHARE * max_elements / TETRAHEDRA_PER_TRIANGLE
    return max(EDGE_PER_THICKNESS * thickness, math.sqrt(_triangles(area, 1.0) / allowed))


def analysis_surface(points, faces, edge: float, deviation: float):
    """A copy of the surface with edges near ``edge`` that stays within ``deviation`` and does not cross itself."""
    points, faces = decimate_surface(points, faces, round(3 * _triangles(_area(points, faces), edge)))
    points, faces = remesh_surface(points, faces, edge, crease_angle=CREASE_ANGLE_DEG, maximum_deviation=deviation)
    points, faces = untangled(points, faces)
    used, faces = np.unique(faces, return_inverse=True)
    return points[used], faces.reshape(-1, 3)


@dataclass
class _Shells:
    """The closed surfaces of the lattice: one tag per triangle, and the cavities in each body."""

    tags: np.ndarray
    cavities: dict[int, list[int]]


def _shells(points, faces) -> _Shells:
    import trimesh

    mesh = trimesh.Trimesh(points, faces, process=False)
    tags = np.empty(len(faces), dtype=np.int32)
    shells = {}
    for tag, ids in enumerate(trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(faces))), 1):
        tags[ids] = tag
        shells[tag] = trimesh.Trimesh(points, faces[ids], process=False)
        shells[tag].remove_unreferenced_vertices()
    bodies = {tag: shell for tag, shell in shells.items() if shell.volume > 0.0}
    cavities = {tag: [] for tag in bodies}
    for tag in shells.keys() - bodies.keys():
        around = [body for body, shell in bodies.items() if shell.contains(shells[tag].vertices[:1])[0]]
        if not around:
            raise ValueError("A cavity of the surface lies outside of its material.")
        cavities[min(around, key=lambda body: bodies[body].volume)].append(tag)
    return _Shells(tags, cavities)


def _geometry_file(shells: _Shells, largest_edge: float) -> str:
    """Gmsh commands that fill the bodies and leave the surface as it is."""
    lines = ["General.AbortOnError=4;", "General.NoPopup=1;", "Mesh.Algorithm3D=1;",
             "Mesh.AngleToleranceFacetOverlap=.000001;", "Mesh.MeshOnlyEmpty=1;", "Mesh.SaveAll=1;",
             "Mesh.MshFileVersion=2.2;", "Mesh.Binary=0;", f"Mesh.MeshSizeMax={largest_edge:.17g};",
             'Merge "surface.msh";']
    lines.extend(f"Surface Loop({1000 + tag})={{{tag}}};" for tag in map(int, np.unique(shells.tags)))
    for body, cavities in shells.cavities.items():
        lines.append(f"Volume({1000 + body})={{{','.join(str(1000 + tag) for tag in (body, *cavities))}}};")
    return "\n".join([*lines, "Mesh 3;", 'Save "volume.msh";', ""])


def fill_surface(points, faces, folder: Path, *, largest_edge: float, timeout_s: float, cancel_callback=None):
    """Return the nodes and tetrahedra inside a closed surface, whose triangles stay the same, and the volume."""
    import meshio

    from pylcss.cae.solver_backends.execution import run_process

    executable = resolve_gmsh_executable()
    if executable is None:
        raise ValueError("Meshing the surface needs Gmsh.")
    shells = _shells(points, faces)
    folder.mkdir(parents=True, exist_ok=True)
    meshio.write(folder / "surface.msh", meshio.Mesh(points, [("triangle", faces)], cell_data={
        "gmsh:geometrical": [shells.tags], "gmsh:physical": [shells.tags]}), file_format="gmsh22", binary=False)
    (folder / "mesh.geo").write_text(_geometry_file(shells, largest_edge), encoding="ascii")
    volume_file = folder / "volume.msh"
    volume_file.unlink(missing_ok=True)
    result = run_process([executable, "mesh.geo", "-parse_and_exit", "-nopopup", "-v", "4"], cwd=folder,
                         timeout_s=timeout_s, stdout_file=folder / "gmsh.log", cancel_callback=cancel_callback)
    if result.returncode != 0 or not volume_file.is_file():
        raise ValueError(f"Gmsh could not mesh the surface (exit {result.returncode}).")
    nodes, triangles, tetrahedra = _mesh_arrays(volume_file, volume=True)
    if len(triangles) != len(faces):
        raise ValueError("Gmsh changed the surface during the meshing.")
    return nodes, tetrahedra, _filled_volume(nodes, triangles, tetrahedra)


def lattice_tet_mesh(surface, element_size: float, directory, *, thinnest: float, element_order: str = "C3D10",
                     max_elements: int = 500_000, timeout_s: float = 600.0, cancel_callback=None, **_):
    """Mesh the lattice with edges of ``element_size`` on its surface.

    ``thinnest`` is the thinnest wall or strut in mm. Between the walls of thick regions the elements can be
    larger.
    """
    from skfem import MeshTet, MeshTet2

    from pylcss.cae.studies.mesh_quality import attach_mesh_quality

    points, faces = np.asarray(surface["vertices"], dtype=float), np.asarray(surface["faces"], dtype=np.int64)
    volume = _closed_volume(points, faces)
    deviation = min(DEVIATION_PER_EDGE * element_size, DEVIATION_PER_THICKNESS * thinnest)
    points, faces = analysis_surface(points, faces, element_size, deviation)
    expected = TETRAHEDRA_PER_TRIANGLE * len(faces)
    if expected > 1.5 * max_elements:
        raise ElementLimitError(f"The mesh would have about {expected:,.0f} elements, more than the limit of "
                                f"{max_elements:,}.")
    nodes, tetrahedra, filled = fill_surface(
        points, faces, Path(directory) / f"lattice_{element_size:.4g}", largest_edge=4.0 * element_size,
        timeout_s=timeout_s, cancel_callback=cancel_callback)
    if len(tetrahedra) > max_elements:
        raise ElementLimitError(
            f"The mesh has {len(tetrahedra):,} elements, more than the limit of {max_elements:,}.")
    change = filled / volume - 1.0
    if abs(change) > _LARGEST_VOLUME_CHANGE:
        raise TooCoarseError(f"The volume of the FEA mesh differs by {change:+.1%} from that of the surface. Use a smaller element size.")
    mesh = MeshTet(nodes.T, tetrahedra.T)
    if element_order == "C3D10":
        mesh = MeshTet2.from_mesh(mesh)
    quality = attach_mesh_quality(mesh)
    if not quality["solver_ready"]:
        raise ValueError("The FEA mesh has collapsed elements.")
    mesh.surface_meshing_report = {
        "passed": True, "element_order": element_order, "element_count": len(tetrahedra), "quality": quality,
        "material_volume_mm3": filled, "volume_change": change, "surface_deviation_mm": deviation,
    }
    mesh.boundary_selection_nodes = mesh.dofs.get_facet_dofs(mesh.boundary_facets()).all()
    return mesh


__all__ = ["analysis_surface", "automatic_edge_length", "fill_surface",
           "lattice_tet_mesh"]
