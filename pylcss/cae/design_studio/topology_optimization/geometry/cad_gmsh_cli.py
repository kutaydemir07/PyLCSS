# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Mesh a CAD body with the Gmsh program, which reads a STEP file and writes MSH files."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from pylcss.cae.solver_backends.execution import resolve_executable, run_process

from .cad_body.brep import solid_volume
from .self_intersection import crossing_faces
from .short_edges import FLAT, clean_tetrahedra, quadratic_mesh

logger = logging.getLogger(__name__)

# Edges at the surface as a share of the largest ones inside
SURFACE_SHARE = 1.0 / 3.0
# Gmsh takes two faces at an angle below 0.1 degrees for overlapping ones and stops. The edges of an
# optimized body can be sharper.
_SMALLEST_ANGLE_DEGREES = 0.01
# Largest difference between the volumes of the mesh and of the CAD body
_LARGEST_VOLUME_ERROR = 0.01


class ElementLimitError(ValueError):
    """The mesh has more elements than the user allows."""


class TooCoarseError(ValueError):
    """The mesh failed, or it does not follow the curved surface. Smaller elements can help."""


def resolve_gmsh_executable(explicit=None):
    """Find the Gmsh program, like the solvers."""
    root = Path(__file__).resolve().parents[5] / "external_solvers" / "gmsh"
    candidates = [root / "gmsh.exe", root / "gmsh"]
    if root.is_dir():
        candidates.extend(sorted(root.glob("*/gmsh.exe")))
        candidates.extend(sorted(root.glob("*/bin/gmsh")))
    return resolve_executable(explicit, ("PYLCSS_GMSH_EXE",), (*candidates, "gmsh"))


def cad_tet_mesh_cli(shape, element_size: float, directory, *, minimum_size: float = 0.0, grading: float = 0.3,
                     element_order: str = "C3D10", max_elements: int = 500_000, timeout_s: float = 300.0,
                     cancel_callback=None):
    """Tetrahedra in a CAD body, with edges of up to *element_size* inside and a third of it at the surface.

    From the surface inward the size grows by *grading* mm per mm.
    """
    import meshio
    from skfem import MeshTet
    from skfem.io import from_meshio

    from pylcss.cae.solver_backends.mesh import tet10_connectivity
    from pylcss.cae.solver_backends.tet10_geometry import straighten_folded_tet10, tet10_volumes
    from pylcss.cae.studies.mesh_quality import attach_mesh_quality

    program = resolve_gmsh_executable()
    if program is None:
        raise ValueError("Gmsh was not found. Install it or set PYLCSS_GMSH_EXE.")
    folder = Path(directory).resolve() / f"cad_{element_size:.4g}"
    folder.mkdir(parents=True, exist_ok=True)
    shape.copy(mesh=False).exportStep(str(folder / "body.step"))
    quadratic = element_order == "C3D10"
    (folder / "mesh.geo").write_text(
        _commands(element_size, minimum_size, grading, quadratic), encoding="ascii")
    process = run_process([program, "mesh.geo", "-parse_and_exit", "-nopopup", "-v", "4"], cwd=folder,
                          timeout_s=timeout_s, stdout_file=folder / "gmsh.log", cancel_callback=cancel_callback)
    if process.returncode != 0 or not (folder / "volume.msh").is_file():
        _explain_failure(folder, process.returncode)

    data = meshio.read(folder / "volume.msh")
    points, faces, tetrahedra = _mesh_arrays(data, volume=True, quadratic=quadratic)
    if len(tetrahedra) > max_elements:
        raise ElementLimitError(
            f"The mesh has {len(tetrahedra):,} elements, more than the limit of {max_elements:,}.")
    volume = _filled_volume(points, faces, tetrahedra)
    surface, cleaned = clean_tetrahedra(points, faces, tetrahedra)
    changed = len(cleaned) != len(tetrahedra)
    if changed:
        volume = _filled_volume(points, surface, cleaned)
        if len(crossing_faces(points, surface)):
            raise TooCoarseError("The surface mesh of the CAD body crosses itself. Use smaller elements.")
        logger.info("Removed %d tetrahedra by collapsing short edges.", len(tetrahedra) - len(cleaned))
    if quadratic:
        mesh = quadratic_mesh(points, cleaned, data.cells_dict["tetra10"]) if changed else from_meshio(data)
        straightened, _ = straighten_folded_tet10(mesh.doflocs.T, tet10_connectivity(mesh).T)
        if straightened:
            logger.info("%s of %s curved elements were folded. Their edges are straight now.",
                         straightened, len(cleaned))
        volume = float(tet10_volumes(mesh.p.T, tet10_connectivity(mesh).T).sum())
    else:
        mesh = MeshTet(points.T, cleaned.T).remove_unused_nodes()
    report = attach_mesh_quality(mesh)
    if not report["solver_ready"] or report["min_mean_ratio"] < FLAT:
        raise TooCoarseError("The mesh of the CAD body has collapsed elements. Use smaller elements.")
    change = volume / solid_volume(shape.wrapped, 1e-4) - 1.0
    if abs(change) > _LARGEST_VOLUME_ERROR:
        raise TooCoarseError(f"The volume of the mesh differs from that of the CAD body by {change:+.1%}. "
                             "Use smaller elements.")
    return mesh


def _commands(largest: float, smallest: float, grading: float, quadratic: bool) -> str:
    """Commands for Gmsh. The file names are fixed, so no path has to be escaped."""
    at_surface = max(smallest, SURFACE_SHARE * largest)
    settings = {
        "General.AbortOnError": 4, "General.NoPopup": 1, "General.NumThreads": 4, "General.Terminal": 1,
        "Geometry.OCCAutoFix": 0, "Geometry.OCCAutoEmbed": 0,
        # With several threads for the faces, Gmsh crashes when two of them split the edge between them.
        "Mesh.MaxNumThreads1D": 4, "Mesh.MaxNumThreads2D": 1, "Mesh.MaxNumThreads3D": 4,
        "Mesh.Algorithm": 6, "Mesh.Algorithm3D": 1,
        "Mesh.AngleToleranceFacetOverlap": _SMALLEST_ANGLE_DEGREES,
        "Mesh.MeshSizeFromCurvature": 0, "Mesh.MeshSizeMin": smallest, "Mesh.MeshSizeMax": at_surface,
        "Mesh.MeshOnlyEmpty": 1, "Mesh.MshFileVersion": 2.2, "Mesh.Binary": 0, "Mesh.SaveAll": 1,
    }
    lines = [f"{name} = {value:.17g};" for name, value in settings.items()]
    lines += ['SetFactory("OpenCASCADE");', 'body() = ShapeFromFile("body.step");', "SyncModel;",
              "Mesh 2;", 'Save "surface.msh";', f"Mesh.MeshSizeMax = {largest:.17g};"]
    if at_surface < largest:
        # From the size of the triangles at the surface to the largest size
        lines += ["surfaces[] = Surface{:};", "Field[1] = Extend;", "Field[1].SurfacesList = {surfaces[]};",
                  f"Field[1].SizeMax = {largest:.17g};", f"Field[1].DistMax = {(largest - at_surface) / grading:.17g};",
                  "Field[1].Power = 1;", "Background Field = 1;",
                  "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.MeshSizeFromPoints = 0;"]
    lines.append("Mesh 3;")
    if quadratic:
        lines += ["Mesh.SecondOrderLinear = 0;", "SetOrder 2;"]
    return "\n".join([*lines, 'Save "volume.msh";', ""])


def _explain_failure(folder: Path, exit_code: int) -> None:
    log = folder / "gmsh.log"
    if log.is_file():
        logger.error("Gmsh could not mesh the CAD body:\n%s", log.read_text(encoding="utf-8", errors="replace")[-6000:])
    if (folder / "surface.msh").is_file():
        points, faces, _ = _mesh_arrays(folder / "surface.msh")
        if len(crossing_faces(points, faces)):
            raise TooCoarseError("The surface mesh of the CAD body crosses itself. Use smaller elements.")
    raise TooCoarseError(f"Gmsh could not mesh the CAD body (exit {exit_code}).")


def _mesh_arrays(data, *, volume=False, quadratic=False):
    """Nodes, triangles and tetrahedra of a Gmsh file; of quadratic elements only the corners."""
    if isinstance(data, (str, Path)):
        import meshio
        data = meshio.read(data)

    def corners(name: str, count: int) -> np.ndarray:
        blocks = [block.data[:, :count] for block in data.cells if block.type == name]
        return np.concatenate([np.empty((0, count), dtype=np.int64), *blocks]).astype(np.int64)

    triangles, tetrahedra = corners("triangle6" if quadratic else "triangle", 3), corners(
        "tetra10" if quadratic else "tetra", 4)
    if not len(triangles) or (volume and not len(tetrahedra)):
        raise TooCoarseError("Gmsh returned no elements.")
    return np.asarray(data.points[:, :3], dtype=float), triangles, tetrahedra


def _closed_volume(points, triangles) -> float:
    """The volume inside a closed surface."""
    import trimesh

    boundary = trimesh.Trimesh(points, triangles, process=False)
    if not boundary.is_watertight or not boundary.is_winding_consistent or not boundary.volume > 0.0:
        raise TooCoarseError("The surface mesh is not closed.")
    return float(boundary.volume)


def _filled_volume(points, triangles, tetrahedra) -> float:
    """The volume of the elements. Without gaps and overlaps it is that inside the closed surface."""
    corners = points[tetrahedra]
    volumes = np.einsum("ij,ij->i", corners[:, 1] - corners[:, 0],
                        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0])) / 6.0
    if not (volumes > 0.0).all():
        raise TooCoarseError("Gmsh returned inverted or collapsed tetrahedra.")
    volume = float(volumes.sum())
    if not math.isclose(volume, _closed_volume(points, triangles), rel_tol=1e-6):
        raise TooCoarseError("The tetrahedra do not fill the surface mesh.")
    return volume


__all__ = ["ElementLimitError", "cad_tet_mesh_cli", "resolve_gmsh_executable"]
