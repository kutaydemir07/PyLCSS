# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Finite-element meshes for FEA and crash studies.

Solid parts get linear (C3D4) or quadratic (C3D10) tetrahedra. Thin-walled
crash parts get a quad-dominant (or all-triangle) shell mesh with an assigned
thickness, the usual practice for sheet structures. A surface model is meshed
as it is. A thin solid of constant wall thickness is reduced to its
midsurface (see :mod:`.midsurface`); a bulky solid can instead give its outer
skin, which models a closed hollow shell.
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

MESH_TYPES = ("Tet", "Tet10", "Tet10T", "Hex", "Hex20", "Shell", "Shell2", "Beam", "Beam2", "Truss")
SECTION_MESH_TYPES = frozenset({"Shell", "Shell2", "Beam", "Beam2", "Truss"})
HEX_MESH_TYPES = frozenset({"Hex", "Hex20"})
# Shell element shapes. Quad-dominant meshes give four-node/eight-node shells,
# which bend and fold with far less artificial stiffness than three-node triangles.
SHELL_ELEMENT_SHAPES = ("Quad-dominant", "Triangles")
# Which surface of a solid part carries the shells.
SHELL_SURFACES = ("Automatic", "Midsurface", "Outer skin")
# Gmsh Mesh.Algorithm3D codes of the volume mesher choices.
MESH_ALGORITHMS = ("Delaunay", "Frontal", "HXT", "Transfinite", "Sweep")
BEAM_PROFILES = ("Rect", "Circ", "Pipe", "Box", "I-Beam", "L-Section", "T-Section", "General")


class MeshSettings(SettingsBlock):
    """Element type and size of the analysis mesh."""

    KIND = "mesh"
    TITLE = "Mesh"

    def declare(self) -> None:
        self.create_property("mesh_type", "Tet10", widget_type="combo", items=MESH_TYPES)
        self.create_property("element_size", 5.0, widget_type="float")
        self.create_property("refinement_size", 0.0, widget_type="float")
        # Zero keeps the Gmsh default for each control, so old meshes stay identical.
        self.create_property("curvature_elements", 0, widget_type="int")
        self.create_property("min_element_size", 0.0, widget_type="float")
        self.create_property("growth_rate", 0.0, widget_type="float")
        self.create_property("mesh_algorithm", "Delaunay", widget_type="combo", items=MESH_ALGORITHMS)
        self.create_property("shell_elements", "Quad-dominant", widget_type="combo",
                             items=SHELL_ELEMENT_SHAPES)
        self.create_property("shell_surface", "Automatic", widget_type="combo",
                             items=SHELL_SURFACES)
        self.create_property("reduced_integration", False, widget_type="bool")
        self.create_property("incompatible_modes", False, widget_type="bool")
        self.create_property("optimize_high_order", False, widget_type="bool")
        self.create_property("compound_parts", False, widget_type="bool")
        self.create_property("sweep_layers", 0, widget_type="int")


def mesh_controls(settings: SettingsBlock, size: float, min_local_size: float) -> dict[str, Any]:
    """Validated curvature, minimum size, growth rate and algorithm of *settings*."""
    curvature = int(settings.get_property("curvature_elements") or 0)
    if curvature < 0 or 0 < curvature < 3:
        raise StudyError("Elements per circle must be zero (off) or at least 3.")
    min_size = require_number(settings.get_property("min_element_size") or 0.0,
                              "Minimum element size", minimum=0.0)
    if min_size >= size:
        raise StudyError(
            f"Minimum element size ({min_size:g} mm) must be smaller than the element size ({size:g} mm)."
        )
    if min_size > min_local_size:
        raise StudyError(
            f"Minimum element size ({min_size:g} mm) must not exceed the smallest local "
            f"face size ({min_local_size:g} mm)."
        )
    growth = require_number(settings.get_property("growth_rate") or 0.0, "Growth rate", minimum=0.0)
    if growth and not 1.0 < growth <= 5.0:
        raise StudyError("Growth rate must be zero (default) or between 1 and 5.")
    algorithm = str(settings.get_property("mesh_algorithm") or "Delaunay")
    if algorithm not in MESH_ALGORITHMS:
        raise StudyError(f"Unsupported mesh algorithm {algorithm!r}.")
    return {
        "curvature_elements": curvature,
        "min_size": min_size,
        "growth_rate": growth,
        "algorithm": algorithm,
    }


class ShellSectionSettings(SettingsBlock):
    """Shell, membrane, or composite laminate section of a part."""

    KIND = "shell_section"
    TITLE = "Shell Section"

    def declare(self) -> None:
        self.create_property("shell_thickness", 1.5, widget_type="float")
        self.create_property("shell_nip", 5, widget_type="int")
        self.create_property("shell_offset", 0.0, widget_type="float")
        self.create_property("reduced_integration", False, widget_type="bool")
        self.create_property("membrane", False, widget_type="bool")
        # Optional composite ply stack: [{"thickness": t, "integration_points": 3, "material": "MAT1", "angle": 0.0}, ...]
        self.create_property("composite_plies", [], widget_type="curve")


class BeamSectionSettings(SettingsBlock):
    KIND = "beam_section"
    TITLE = "Beam Section"

    def declare(self) -> None:
        self.create_property("profile", "Rect", widget_type="combo", items=BEAM_PROFILES)
        self.create_property("width", 10.0, widget_type="float")
        self.create_property("height", 10.0, widget_type="float")
        self.create_property("radius", 10.0, widget_type="float")
        self.create_property("wall_thickness", 2.0, widget_type="float")
        self.create_property("web_thickness", 3.0, widget_type="float")
        self.create_property("flange_thickness", 4.0, widget_type="float")
        self.create_property("area", 100.0, widget_type="float")
        self.create_property("i11", 833.33, widget_type="float")
        self.create_property("i12", 0.0, widget_type="float")
        self.create_property("i22", 833.33, widget_type="float")
        self.create_property("j", 1400.0, widget_type="float")
        self.create_property("orientation", "Y", widget_type="combo", items=["X", "Y", "Z"])
        self.create_property("reduced_integration", False, widget_type="bool")

    def rectangular_section(self) -> tuple[float, float, str]:
        width = require_number(self.get_property("width"), "Beam width", positive=True)
        height = require_number(self.get_property("height"), "Beam height", positive=True)
        axis = str(self.get_property("orientation"))
        if axis not in ("X", "Y", "Z"):
            raise StudyError("Choose X, Y, or Z for the beam section direction.")
        return width, height, axis

    def section_payload(self, *, truss: bool = False) -> dict[str, Any] | tuple[float, float, str]:
        profile = str(self.get_property("profile") or "Rect")
        reduced = bool(self.get_property("reduced_integration"))
        if profile == "Rect" and not truss and not reduced:
            return self.rectangular_section()
        axis = str(self.get_property("orientation") or "Y")
        if axis not in ("X", "Y", "Z"):
            raise StudyError("Choose X, Y, or Z for the beam section direction.")
        return {
            "profile": profile,
            "width": float(self.get_property("width") or 10.0),
            "height": float(self.get_property("height") or 10.0),
            "radius": float(self.get_property("radius") or 10.0),
            "wall_thickness": float(self.get_property("wall_thickness") or 2.0),
            "web_thickness": float(self.get_property("web_thickness") or 3.0),
            "flange_thickness": float(self.get_property("flange_thickness") or 4.0),
            "area": float(self.get_property("area") or 100.0),
            "i11": float(self.get_property("i11") or 833.33),
            "i12": float(self.get_property("i12") or 0.0),
            "i22": float(self.get_property("i22") or 833.33),
            "j": float(self.get_property("j") or 1400.0),
            "orientation": axis,
            "reduced_integration": reduced,
            "truss": truss,
        }


class BeamLineMesh:
    def __init__(self, points, lines) -> None:
        arr = np.asarray(lines, dtype=int)
        width = arr.shape[1]
        used, indices = np.unique(arr, return_inverse=True)
        self.p = np.ascontiguousarray(np.asarray(points, dtype=float)[used].T)
        self.t = indices.reshape(-1, width).T
        self.cell_blocks = [("line3" if width == 3 else "line", self.t.T)]


class VolumeSolidMesh:
    """Multi-element 3D/2D FEA mesh container (Hex8, Hex20, Wedge6, Wedge15, Tet4, Tet10, 2D)."""

    def __init__(
        self,
        points_3d: ArrayLike,
        cell_blocks: list[tuple[str, np.ndarray]],
        *,
        node_sets: dict[str, np.ndarray] | None = None,
        element_sets: dict[str, np.ndarray] | None = None,
        surfaces: dict[str, list[tuple[int, int]]] | None = None,
        model_space: str = "3D",
    ) -> None:
        pts = np.asarray(points_3d, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise StudyError("Volume mesh points must have shape (N, 3).")
        self.p = np.ascontiguousarray(pts.T)
        self.cell_blocks: list[tuple[str, np.ndarray]] = [
            (str(ctype), np.asarray(conn, dtype=int))
            for ctype, conn in cell_blocks
            if len(conn)
        ]
        if not self.cell_blocks:
            raise StudyError("Volume mesh contains no elements.")
        width = max(conn.shape[1] for _, conn in self.cell_blocks)
        self.t = np.ascontiguousarray(
            np.concatenate(
                [
                    np.pad(conn, ((0, 0), (0, width - conn.shape[1])), mode="edge")
                    for _, conn in self.cell_blocks
                ]
            ).T
        )
        self.node_sets = dict(node_sets or {})
        self.element_sets = dict(element_sets or {})
        self.surfaces = dict(surfaces or {})
        self.model_space = str(model_space or "3D")


class ShellSurfaceMesh:
    """A shell mesh in 3-D with ``p``/``t`` arrays like scikit-fem.

    ``t`` always holds triangles, so selection, display and the implicit
    solvers see one element type.  Quadrilaterals are stored as the triangle
    pairs ``(a, b, c)``/``(a, c, d)`` listed in ``shell_quad_triangles``.
    Optional quadratic connectivity (``triangles6`` / ``quads8``) is preserved
    for CalculiX ``S6`` / ``S8`` / ``S8R`` decks.
    """

    def __init__(
        self,
        points_3d: ArrayLike,
        triangles: ArrayLike,
        *,
        shell_thickness: float,
        shell_nip: int,
        quads: ArrayLike | None = None,
        triangles6: ArrayLike | None = None,
        quads8: ArrayLike | None = None,
    ) -> None:
        self.p = np.ascontiguousarray(np.asarray(points_3d, dtype=float).T)
        triangle_rows = np.asarray(triangles, dtype=int).reshape(-1, 3)
        quad_rows = (np.empty((0, 4), dtype=int) if quads is None
                     else np.asarray(quads, dtype=int).reshape(-1, 4))
        self.shell_triangles6 = (
            np.empty((0, 6), dtype=int)
            if triangles6 is None
            else np.asarray(triangles6, dtype=int).reshape(-1, 6)
        )
        self.shell_quads8 = (
            np.empty((0, 8), dtype=int)
            if quads8 is None
            else np.asarray(quads8, dtype=int).reshape(-1, 8)
        )
        if self.shell_triangles6.size and not triangle_rows.size:
            triangle_rows = self.shell_triangles6[:, :3].copy()
        if self.shell_quads8.size and not quad_rows.size:
            quad_rows = self.shell_quads8[:, :4].copy()
        pairs = np.empty((0, 2), dtype=int)
        if quad_rows.size:
            xyz = self.p.T
            ac = np.linalg.norm(xyz[quad_rows[:, 2]] - xyz[quad_rows[:, 0]], axis=1)
            bd = np.linalg.norm(xyz[quad_rows[:, 3]] - xyz[quad_rows[:, 1]], axis=1)
            shift = bd < ac
            quad_rows = quad_rows.copy()
            quad_rows[shift] = np.roll(quad_rows[shift], -1, axis=1)
            split = np.empty((2 * quad_rows.shape[0], 3), dtype=int)
            split[0::2] = quad_rows[:, [0, 1, 2]]
            split[1::2] = quad_rows[:, [0, 2, 3]]
            start = triangle_rows.shape[0]
            first = start + np.arange(0, split.shape[0], 2)
            pairs = np.column_stack([first, first + 1])
            triangle_rows = np.vstack([triangle_rows, split])
        self.t = np.ascontiguousarray(triangle_rows.T)
        self.shell_quad_triangles = pairs
        self.shell_thickness = float(shell_thickness)
        self.shell_nip = int(shell_nip)
        self.shell_offset = 0.0
        self.shell_reduced_integration = False
        self.shell_membrane = False
        self.shell_composite_plies: list[dict[str, Any]] = []

    @property
    def shell_quads(self) -> np.ndarray:
        """Four-node connectivity ``(Nq, 4)`` of the stored quadrilaterals."""
        if not self.shell_quad_triangles.size:
            return np.empty((0, 4), dtype=int)
        first = self.t[:, self.shell_quad_triangles[:, 0]].T
        second = self.t[:, self.shell_quad_triangles[:, 1]].T
        return np.column_stack([first, second[:, 2]])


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


def apply_shell_section(mesh: Any, section: ShellSectionSettings, *, for_crash: bool = True) -> None:
    """Give a shell mesh the thickness and integration points of its part.

    A section thickness of zero takes the measured wall thickness of a
    midsurface mesh.
    """
    if not isinstance(mesh, ShellSurfaceMesh):
        return
    measured = float(getattr(mesh, "midsurface_thickness_mm", 0.0) or 0.0)
    raw = section.get_property("shell_thickness")
    try:
        from_geometry = float(raw) == 0.0
    except (TypeError, ValueError):
        from_geometry = False
    if from_geometry:
        if measured <= 0.0:
            raise StudyError(
                "Shell thickness \"From geometry\" needs a midsurface mesh of a thin solid. "
                "Enter the thickness, or mesh a thin solid with the midsurface."
            )
        nip = int(section.get_property("shell_nip") or 0) if for_crash else mesh.shell_nip
        if nip < 1:
            raise StudyError("Shell integration points must be at least 1.")
        mesh.shell_thickness, mesh.shell_nip = measured, nip
    elif for_crash:
        mesh.shell_thickness, mesh.shell_nip = _shell_parameters(section)
    else:
        mesh.shell_thickness = require_number(raw, "Shell thickness", positive=True)
    if not for_crash:
        mesh.shell_offset = float(section.get_property("shell_offset") or 0.0) if section.has_property("shell_offset") else 0.0
        mesh.shell_reduced_integration = bool(section.get_property("reduced_integration")) if section.has_property("reduced_integration") else False
        mesh.shell_membrane = bool(section.get_property("membrane")) if section.has_property("membrane") else False
        mesh.shell_composite_plies = list(section.get_property("composite_plies") or []) if section.has_property("composite_plies") else []


def shell_thickness_warning(mesh: Any) -> str | None:
    """Warn when the section thickness differs from the measured midsurface wall."""
    measured = float(getattr(mesh, "midsurface_thickness_mm", 0.0) or 0.0)
    used = float(getattr(mesh, "shell_thickness", 0.0) or 0.0)
    if measured <= 0.0 or used <= 0.0 or abs(used / measured - 1.0) <= 0.02:
        return None
    return (
        f"The shell thickness ({used:g} mm) differs from the measured wall thickness of the "
        f"solid ({measured:.3g} mm); the shells' mass and stiffness follow {used:g} mm. Set "
        "the thickness to zero (From geometry) to use the measured wall."
    )


def _connectivity_rows(values: Any, width: int, label: str, node_count: int) -> np.ndarray:
    """Validate an ``(M, width)`` or ``(width, M)`` integer connectivity array."""
    rows = np.asarray(values)
    if rows.size == 0:
        return np.empty((0, width), dtype=int)
    if rows.ndim != 2 or width not in rows.shape:
        raise StudyError(f"Shell {label} must have shape (M, {width}) or ({width}, M).")
    if rows.shape[1] != width:
        rows = rows.T
    if not np.issubdtype(rows.dtype, np.integer):
        rounded = np.rint(rows)
        if not np.all(np.isfinite(rows)) or not np.allclose(rows, rounded):
            raise StudyError("Shell connectivity must contain integer node ids.")
        rows = rounded
    rows = np.asarray(rows, dtype=int)
    if np.any(rows < 0) or np.any(rows >= node_count):
        raise StudyError("Shell connectivity references a missing node.")
    if any(np.any(rows[:, i] == rows[:, j]) for i in range(width) for j in range(i + 1, width)):
        raise StudyError(f"Shell connectivity contains repeated-node {label}.")
    return rows


def load_shell_mesh_npz(path: Path) -> ShellSurfaceMesh:
    """Load a deterministic shell mesh archive with ``points`` and ``triangles``
    and/or ``quads`` (four nodes in cyclic order).

    The part's shell section supplies thickness and integration points.
    """
    from .mesh_quality import attach_mesh_quality

    if path.suffix.lower() != ".npz":
        raise StudyError("Shell mesh files must use the .npz format.")
    thickness, nip = _shell_parameters(None)
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "points" not in archive or ("triangles" not in archive and "quads" not in archive):
                raise ValueError("the archive must contain 'points' and 'triangles' or 'quads'")
            points = np.asarray(archive["points"], dtype=float)
            triangles = np.asarray(archive["triangles"]) if "triangles" in archive else np.empty((0, 3))
            quads = np.asarray(archive["quads"]) if "quads" in archive else np.empty((0, 4))
    except Exception as exc:
        raise StudyError(f"Shell mesh import failed: {exc}") from exc

    if points.ndim != 2 or 3 not in points.shape:
        raise StudyError("Shell mesh points must have shape (N, 3) or (3, N).")
    if points.shape[1] != 3:
        points = points.T
    if points.shape[0] < 3 or not np.all(np.isfinite(points)):
        raise StudyError("Shell mesh needs at least three finite nodes.")
    triangles = _connectivity_rows(triangles, 3, "triangles", points.shape[0])
    quads = _connectivity_rows(quads, 4, "quads", points.shape[0])
    if triangles.shape[0] + quads.shape[0] < 1:
        raise StudyError("The shell mesh contains no elements.")

    mesh = ShellSurfaceMesh(points, triangles, shell_thickness=thickness, shell_nip=nip, quads=quads)
    if not attach_mesh_quality(mesh)["solver_ready"]:
        raise StudyError("The shell mesh contains collapsed or invalid elements.")
    logger.info("Loaded shell mesh %s (%d nodes, %d quads, %d triangles)", path, mesh.p.shape[1],
                quads.shape[0], triangles.shape[0])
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
    if mesh_type in {"Beam", "Beam2", "Truss"}:
        if not base.Edges() or base.Faces():
            raise StudyError("Beam/Truss elements need centerline geometry. Use Beam Centerline or import CAD edges.")
        if refinement_faces is not None or extra_refinements:
            raise StudyError("Use the global element size for a beam mesh.")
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
    controls = mesh_controls(settings, size, min_local_size)
    shell_elements = str(settings.get_property("shell_elements") or "Quad-dominant")
    if shell_elements not in SHELL_ELEMENT_SHAPES:
        raise StudyError(f"Unsupported shell element shape {shell_elements!r}.")
    shell_surface = str(settings.get_property("shell_surface") or "Automatic")
    if shell_surface not in SHELL_SURFACES:
        raise StudyError(f"Unsupported shell surface {shell_surface!r}.")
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
                quad_dominant=mesh_type in {"Shell", "Shell2"} and shell_elements == "Quad-dominant",
                optimize_high_order=bool(settings.get_property("optimize_high_order"))
                if settings.has_property("optimize_high_order")
                else False,
                sweep_layers=int(settings.get_property("sweep_layers") or 0)
                if settings.has_property("sweep_layers")
                else 0,
                **controls,
            )
            if mesh_type in {"Shell", "Shell2"}:
                mesh = _shell_mesh(data, base, shell_surface, quadratic=(mesh_type == "Shell2"))
            elif mesh_type in {"Beam", "Beam2", "Truss"}:
                key = "line3" if mesh_type == "Beam2" else "line"
                lines = data.cells_dict.get(key)
                if lines is None or not len(lines):
                    raise StudyError("The mesher produced no beam/truss elements.")
                mesh = BeamLineMesh(data.points, lines)
            else:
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


def generate_contact_meshes(solids, settings: MeshSettings, cancel_callback=None):
    """Mesh touching CAD solids together but keep separate displacement DOFs."""
    import meshio
    from .cad_meshing import mesh_compound_parts_with_gmsh
    from .mesh_quality import attach_mesh_quality
    from pylcss.cae.solver_backends.tet10_geometry import straighten_folded_tet10

    size = require_number(settings.get_property("element_size"), "Element size", positive=True)
    mesh_type = settings.get_property("mesh_type")
    controls = mesh_controls(settings, size, size)
    # Growth rate only applies to the transition from a local refinement.
    controls.pop("growth_rate")
    data = mesh_compound_parts_with_gmsh(
        [(str(i), solid) for i, solid in enumerate(solids)],
        size=size, mesh_type=mesh_type, cancel_callback=cancel_callback,
        optimize_high_order=bool(settings.get_property("optimize_high_order")), **controls,
    )
    points = data["points"]
    kind = "tetra" if mesh_type == "Tet" else "tetra10"
    if any(key != kind for key, _ in data["cell_blocks"]):
        raise StudyError("Unexpected element type in the contact mesh.")
    if kind == "tetra10":
        # meshio already puts Gmsh's last two edge nodes in CalculiX order.
        # Repair a folded edge once, on BOTH sides of the interface.
        straighten_folded_tet10(points, np.vstack([c for _, c in data["cell_blocks"]]))

    group = object()
    meshes = []
    for i in range(len(solids)):
        cells = np.vstack([c for _, c in data["parts"][str(i)]])
        ids, local = np.unique(cells, return_inverse=True)
        part = meshio.Mesh(points[ids], [(kind, local.reshape(cells.shape))])
        mesh = _load_generated_mesh(part, mesh_type, settings)
        report = attach_mesh_quality(mesh)
        if not report["solver_ready"]:
            raise StudyError(report["assessment"])
        _attach_cad_selection_metadata(mesh, size)
        mesh.contact_mesh_group = group
        meshes.append(mesh)
    return meshes


def _solid_volume(base: Any) -> float:
    """Volume of the closed solids of a CAD shape; zero for a surface model."""
    try:
        solids = list(base.Solids()) if callable(getattr(base, "Solids", None)) else []
        return float(sum(abs(float(solid.Volume())) for solid in solids))
    except Exception:
        return 0.0


def _shell_mesh(
    data: Any, base: Any, shell_surface: str, *, quadratic: bool = False
) -> "ShellSurfaceMesh":
    """Shells on a surface model, the midsurface of a thin solid, or a solid's skin."""
    from .midsurface import MidsurfaceError, midsurface_from_meshio

    volume = _solid_volume(base)
    reason = None
    if volume > 0.0 and shell_surface != "Outer skin" and not quadratic:
        try:
            mid = midsurface_from_meshio(data)
        except MidsurfaceError as exc:
            if shell_surface == "Midsurface":
                raise StudyError(f"No midsurface: {exc}") from exc
            reason = str(exc)
            logger.info("Shell mesh keeps the outer skin: %s", reason)
        else:
            thickness, nip = _shell_parameters(None)
            mesh = ShellSurfaceMesh(mid.points, mid.triangles, shell_thickness=thickness,
                                    shell_nip=nip, quads=mid.quads)
            mesh.midsurface_thickness_mm = mid.thickness
            mesh.midsurface_thickness_scatter = mid.thickness_scatter
            mesh.midsurface_mass_ratio = mid.area * mid.thickness / volume
            mesh.midsurface_sheet_count = mid.sheet_count
            mesh.geometry_selection_offset_mm = 0.5 * mid.thickness
            return mesh
    mesh = _load_generated_mesh(data, "Shell2" if quadratic else "Shell", None)
    if volume > 0.0:
        if shell_surface == "Outer skin":
            mesh.shell_outer_skin = True
        else:
            mesh.shell_source_solid_volume_mm3 = volume
            mesh.midsurface_refusal = reason
    return mesh


def solid_skin_warning(mesh: Any) -> str | None:
    """Warn when Automatic fell back to the skin of a closed solid, with the mass error."""
    volume = float(getattr(mesh, "shell_source_solid_volume_mm3", 0.0) or 0.0)
    if volume <= 0.0:
        return None
    points = np.asarray(mesh.p, dtype=float).T
    triangles = np.asarray(mesh.t, dtype=int).T
    area = 0.5 * float(np.sum(np.linalg.norm(np.cross(
        points[triangles[:, 1]] - points[triangles[:, 0]],
        points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1)))
    ratio = area * float(getattr(mesh, "shell_thickness", 0.0) or 0.0) / volume
    reason = getattr(mesh, "midsurface_refusal", None)
    return (
        (f"No midsurface: {reason} " if reason else "")
        + "The shell mesh is the outer skin of the solid, a closed hollow shell: every face "
        f"carries shells. At this thickness the shells hold {ratio:.2g} × the solid's mass. "
        "Choose Outer skin if that is intended, or mesh a solid part with tetrahedra."
    )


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


def _load_generated_mesh(data, mesh_type: str, settings: MeshSettings | None):
    if mesh_type == "Shell2":
        tris6 = data.cells_dict.get("triangle6")
        quads8 = data.cells_dict.get("quad8")
        tris6 = np.empty((0, 6), dtype=int) if tris6 is None else np.asarray(tris6, dtype=int)
        quads8 = np.empty((0, 8), dtype=int) if quads8 is None else np.asarray(quads8, dtype=int)
        if not len(tris6) and not len(quads8):
            raise StudyError("The mesher produced no quadratic surface elements.")
        thickness, nip = _shell_parameters(None)
        return ShellSurfaceMesh(
            data.points,
            np.empty((0, 3), dtype=int),
            shell_thickness=thickness,
            shell_nip=nip,
            triangles6=tris6,
            quads8=quads8,
        )

    if mesh_type == "Shell":
        triangles = data.cells_dict.get("triangle")
        quads = data.cells_dict.get("quad")
        triangles = np.empty((0, 3), dtype=int) if triangles is None else np.asarray(triangles)
        quads = np.empty((0, 4), dtype=int) if quads is None else np.asarray(quads)
        if not len(triangles) and not len(quads):
            raise StudyError("The mesher produced no surface elements.")
        thickness, nip = _shell_parameters(None)
        return ShellSurfaceMesh(data.points, triangles, shell_thickness=thickness,
                                shell_nip=nip, quads=quads)

    if mesh_type in {"Hex", "Hex20"}:
        from pylcss.cae.solver_backends.calculix_elements import convert_pyramids_to_wedges

        blocks: list[tuple[str, np.ndarray]] = []
        target_keys = (
            ("hexahedron20", "wedge15", "tetra10")
            if mesh_type == "Hex20"
            else ("hexahedron", "wedge", "tetra")
        )
        for key in target_keys:
            conn = data.cells_dict.get(key)
            if conn is not None and len(conn):
                blocks.append((key, np.asarray(conn, dtype=int)))
        pyr_key = "pyramid13" if mesh_type == "Hex20" else "pyramid"
        pyr_conn = data.cells_dict.get(pyr_key)
        if pyr_conn is not None and len(pyr_conn):
            _w_type, w_conn = convert_pyramids_to_wedges(pyr_conn, quadratic=(mesh_type == "Hex20"))
            blocks.append(("wedge15" if mesh_type == "Hex20" else "wedge", w_conn))
        if not blocks:
            raise StudyError(f"The mesher did not produce any 3D elements for {mesh_type}.")
        return VolumeSolidMesh(data.points, blocks)

    from skfem import MeshTet2
    from skfem.io import from_meshio

    mesh = from_meshio(data)
    if mesh.t.ndim != 2 or mesh.t.shape[0] != 4 or not mesh.t.shape[1]:
        raise StudyError("The mesher did not produce a tetrahedral volume mesh.")
    if mesh_type in {"Tet10", "Tet10T"} and not isinstance(mesh, MeshTet2):
        raise StudyError("The mesher did not produce native quadratic tetrahedra.")
    if mesh_type in {"Tet10", "Tet10T"}:
        from pylcss.cae.solver_backends.mesh import tet10_connectivity
        from pylcss.cae.solver_backends.tet10_geometry import straighten_folded_tet10

        elements, nodes = straighten_folded_tet10(mesh.doflocs.T, tet10_connectivity(mesh).T)
        if elements:
            logger.warning("%d curved midside nodes of %d folded Tet10 elements were moved to their "
                           "straight edge midpoints to keep every Jacobian positive.", nodes, elements)
        if mesh_type == "Tet10T":
            mesh.calculix_element_type = "C3D10T"
    return mesh
