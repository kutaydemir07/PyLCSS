# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Finite-element meshes for FEA and crash studies.

Solid parts get linear (C3D4) or quadratic (C3D10) tetrahedra. Thin-walled
crash parts get a triangle shell mesh with an assigned thickness, the usual
practice for sheet structures. For a solid input the shell is its boundary
surface, not an extracted mid-surface.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .settings import SettingsBlock, StudyError, require_number

logger = logging.getLogger(__name__)

MESH_TYPES = ("Tet", "Tet10", "Shell")


class MeshSettings(SettingsBlock):
    """Element type and size of the analysis mesh."""

    KIND = "mesh"
    TITLE = "Mesh"

    def declare(self) -> None:
        self.create_property("mesh_type", "Tet10", widget_type="combo", items=MESH_TYPES)
        self.create_property("element_size", 5.0, widget_type="float")
        self.create_property("refinement_size", 0.0, widget_type="float")


class ShellSectionSettings(SettingsBlock):
    """Shell section of a part (LS-DYNA *SECTION_SHELL): thickness and NIP."""

    KIND = "shell_section"
    TITLE = "Shell Section"

    def declare(self) -> None:
        self.create_property("shell_thickness", 1.5, widget_type="float")
        self.create_property("shell_nip", 5, widget_type="int")


class ShellSurfaceMesh:
    """A triangle shell mesh in 3-D with ``p``/``t`` arrays like scikit-fem."""

    def __init__(
        self,
        points_3d: ArrayLike,
        triangles: ArrayLike,
        *,
        shell_thickness: float,
        shell_nip: int,
    ) -> None:
        self.p = np.ascontiguousarray(np.asarray(points_3d, dtype=float).T)
        self.t = np.ascontiguousarray(np.asarray(triangles, dtype=int).T)
        self.shell_thickness = float(shell_thickness)
        self.shell_nip = int(shell_nip)


def _shell_parameters(section: ShellSectionSettings | None) -> tuple[float, int]:
    if section is None:
        section = ShellSectionSettings()
    thickness = require_number(
        section.get_property("shell_thickness"), "Shell thickness", positive=True
    )
    nip = int(section.get_property("shell_nip") or 0)
    if nip < 1:
        raise StudyError("Shell integration points must be at least 1.")
    return thickness, nip


def apply_shell_section(mesh: Any, section: ShellSectionSettings) -> None:
    """Give a shell mesh the thickness and integration points of its part."""
    if isinstance(mesh, ShellSurfaceMesh):
        mesh.shell_thickness, mesh.shell_nip = _shell_parameters(section)


def load_shell_mesh_npz(path: Path) -> ShellSurfaceMesh:
    """Load a deterministic shell mesh archive with ``points`` and ``triangles``.

    The part's shell section supplies thickness and integration points.
    """
    from .mesh_quality import attach_mesh_quality

    if path.suffix.lower() != ".npz":
        raise StudyError("Shell mesh files must use the .npz format.")
    thickness, nip = _shell_parameters(None)
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "points" not in archive or "triangles" not in archive:
                raise ValueError("the archive must contain 'points' and 'triangles'")
            points = np.asarray(archive["points"], dtype=float)
            triangles = np.asarray(archive["triangles"])
    except Exception as exc:
        raise StudyError(f"Shell mesh import failed: {exc}") from exc

    if points.ndim != 2 or 3 not in points.shape:
        raise StudyError("Shell mesh points must have shape (N, 3) or (3, N).")
    if points.shape[1] != 3:
        points = points.T
    if points.shape[0] < 3 or not np.all(np.isfinite(points)):
        raise StudyError("Shell mesh needs at least three finite nodes.")
    if triangles.ndim != 2 or 3 not in triangles.shape:
        raise StudyError("Shell triangles must have shape (M, 3) or (3, M).")
    if triangles.shape[1] != 3:
        triangles = triangles.T
    if not np.issubdtype(triangles.dtype, np.integer):
        rounded = np.rint(triangles)
        if not np.all(np.isfinite(triangles)) or not np.allclose(triangles, rounded):
            raise StudyError("Shell connectivity must contain integer node ids.")
        triangles = rounded
    triangles = np.asarray(triangles, dtype=int)
    if triangles.shape[0] < 1:
        raise StudyError("The shell mesh contains no triangles.")
    if np.any(triangles < 0) or np.any(triangles >= points.shape[0]):
        raise StudyError("Shell connectivity references a missing node.")
    if np.any(
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 0] == triangles[:, 2])
    ):
        raise StudyError("Shell connectivity contains repeated-node triangles.")

    mesh = ShellSurfaceMesh(points, triangles, shell_thickness=thickness, shell_nip=nip)
    if not attach_mesh_quality(mesh)["solver_ready"]:
        raise StudyError("The shell mesh contains collapsed or invalid elements.")
    logger.info("Loaded shell mesh %s (%d nodes, %d triangles)", path, mesh.p.shape[1], mesh.t.shape[1])
    return mesh


def _temporary_directory() -> str:
    """Prefer a RAM disk when one is writable; fall back to the system temp."""
    for path in ("R:\\", "Z:\\", "/dev/shm/", tempfile.gettempdir()):
        if not os.path.isdir(path):
            continue
        try:
            with tempfile.NamedTemporaryFile(prefix=".pylcss_probe_", dir=path):
                pass
            return path
        except OSError:
            continue
    raise StudyError("No writable temporary directory is available for CAD meshing.")


def generate_mesh(
    shape: Any,
    settings: MeshSettings,
    *,
    refinement_faces: Any = None,
    extra_refinements: list[tuple[Any, float]] | None = None,
    cancel_callback: Any = None,
) -> Any:
    """Generate an analysis mesh while preserving native CAD boundary nodes."""
    from .cad_meshing import mesh_with_gmsh
    from pylcss.cae.solver_backends.selection import normalize_geometries
    from .mesh_quality import attach_mesh_quality

    if shape is None:
        raise StudyError("The part has no CAD geometry to mesh.")
    size = require_number(settings.get_property("element_size"), "Element size", positive=True)
    mesh_type = str(settings.get_property("mesh_type") or "Tet")
    if mesh_type not in MESH_TYPES:
        raise StudyError(f"Unsupported mesh type {mesh_type!r}.")
    refinement_size = require_number(settings.get_property("refinement_size"), "Local refinement size", minimum=0.)
    if refinement_faces is not None:
        if refinement_size == 0.0:
            raise StudyError("Local refinement needs a refinement size greater than zero.")
        if refinement_size >= size:
            raise StudyError("Local refinement size must be smaller than the element size.")

    if hasattr(shape, "toCompound"):
        shape = shape.toCompound()
    base = shape.val() if hasattr(shape, "val") else shape
    selected = normalize_geometries(refinement_faces)
    part_faces = base.Faces() if (refinement_faces is not None or extra_refinements) else ()
    if refinement_faces is not None:
        if not selected or any(
            not callable(getattr(face, "isSame", None)) or not any(face.isSame(other) for other in part_faces)
            for face in selected
        ):
            raise StudyError("The refinement faces do not belong to the meshed part.")
    normalized_extras: list[tuple[list[Any], float]] = []
    min_local_size = refinement_size if (selected and refinement_size > 0.0) else size
    for raw_faces, raw_sz in (extra_refinements or ()):
        local_sz = require_number(raw_sz, "Face sizing", positive=True)
        if local_sz >= size:
            raise StudyError(f"Face sizing ({local_sz:g} mm) must be smaller than global element size ({size:g} mm).")
        grp = normalize_geometries(raw_faces)
        if not grp or any(
            not callable(getattr(face, "isSame", None)) or not any(face.isSame(other) for other in part_faces)
            for face in grp
        ):
            raise StudyError("A local face sizing control references face(s) not on the meshed part.")
        normalized_extras.append((grp, local_sz))
        min_local_size = min(min_local_size, local_sz)
    try:
        with tempfile.TemporaryDirectory(dir=_temporary_directory(), prefix="pylcss_mesh_") as tmp:
            folder = Path(tmp)
            base.exportStep(str(folder / "part.step"))
            data = mesh_with_gmsh(
                folder,
                mesh_type,
                size,
                selected,
                refinement_size,
                extra_refinements=normalized_extras or None,
                cancel_callback=cancel_callback,
            )
            mesh = _load_generated_mesh(data, mesh_type, settings)
        report = attach_mesh_quality(mesh)
        if not report["solver_ready"]:
            raise StudyError(f"{report['assessment']}. Refine the mesh or repair the CAD geometry.")
        effective_size = min(size, min_local_size)
        _attach_cad_selection_metadata(mesh, effective_size)
        logger.info("Gmsh: %d nodes, %d elements (%s); quality min=%.4f mean=%.4f",
                    mesh.p.shape[1], mesh.t.shape[1], mesh_type,
                    report["min_mean_ratio"], report["mean_mean_ratio"])
        return mesh
    except StudyError:
        raise
    except Exception as exc:
        raise StudyError(f"Mesh generation failed: {exc}") from exc


def _attach_cad_selection_metadata(mesh: Any, effective_size: float) -> None:
    """Attach native CAD boundary ownership and scaled tolerances to a generated mesh.

    Prevents the fallback 1.5 mm volume-node search band from grabbing interior
    nodes, adjacent walls, or opposite faces on fine meshes and thin parts.
    """
    points = np.asarray(mesh.p, dtype=float)
    spans = np.ptp(points, axis=1) if points.size else np.zeros(3, dtype=float)
    max_span = max(float(np.max(spans)), 1.0)
    positive_spans = spans[spans > 1e-9]
    min_span = float(np.min(positive_spans)) if positive_spans.size else max_span
    corner_tol = max(max_span * 1e-6, 1e-5)
    # Scaled tolerance for edge/vertex selections (or curved straightened midside nodes).
    geom_tol = max(min(float(effective_size) * 0.05, min_span * 0.25), corner_tol)
    mesh.enable_geometry_selection_cache = True
    mesh.geometry_selection_tolerance_mm = float(geom_tol)
    if callable(getattr(mesh, "boundary_facets", None)) and hasattr(mesh, "facets"):
        boundary_facets = mesh.boundary_facets()
        dofs = getattr(mesh, "dofs", None)
        if dofs is not None and callable(getattr(dofs, "get_facet_dofs", None)):
            boundary_nodes = np.unique(dofs.get_facet_dofs(boundary_facets).all()).astype(int)
        else:
            boundary_nodes = np.unique(mesh.facets[:, boundary_facets]).astype(int)
        mesh.boundary_selection_nodes = boundary_nodes
        mesh.cad_face_selection_by_facets = True
        mesh.cad_face_corner_tolerance_mm = float(corner_tol)


def _load_generated_mesh(data, mesh_type: str, settings: MeshSettings):
    if mesh_type == "Shell":
        triangles = data.cells_dict.get("triangle")
        if triangles is None or not len(triangles):
            raise StudyError("The mesher produced no surface triangles.")
        # The part's shell section is applied when the study runs.
        thickness, nip = _shell_parameters(None)
        return ShellSurfaceMesh(data.points, triangles, shell_thickness=thickness, shell_nip=nip)

    from skfem import MeshTet2
    from skfem.io import from_meshio

    mesh = from_meshio(data)
    if mesh.t.ndim != 2 or mesh.t.shape[0] != 4 or not mesh.t.shape[1]:
        raise StudyError("The mesher did not produce a tetrahedral volume mesh.")
    if mesh_type == "Tet10" and not isinstance(mesh, MeshTet2):
        raise StudyError("The mesher did not produce native quadratic tetrahedra.")
    if mesh_type == "Tet10":
        from pylcss.cae.solver_backends.mesh import tet10_connectivity
        from pylcss.cae.solver_backends.tet10_geometry import straighten_folded_tet10

        elements, nodes = straighten_folded_tet10(mesh.doflocs.T, tet10_connectivity(mesh).T)
        if elements:
            logger.warning("%d curved midside nodes of %d folded Tet10 elements were moved to their "
                           "straight edge midpoints to keep every Jacobian positive.", nodes, elements)
    return mesh
