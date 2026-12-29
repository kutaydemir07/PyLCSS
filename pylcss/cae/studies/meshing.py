# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Finite-element meshes for FEA and crash studies.

Solid parts get tetrahedra or hexahedra of first or second order. Thin-walled
parts get shells (see :mod:`.shell_mesh`), frames get beams.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pylcss.cae.solver_backends.plane_section import PLANE_MODELS

from .settings import SettingsBlock, StudyError, require_number
from .shell_mesh import shell_mesh_from_gmsh

logger = logging.getLogger(__name__)

MESH_TYPES = ("Tet10", "Tet", "Hex", "Hex20", "Shell", "Beam", "Truss", *PLANE_MODELS)
CRASH_MESH_TYPES = ("Shell", "Tet")
SECTION_MESH_TYPES = frozenset({"Shell", "Beam", "Truss"})
# Meshes of surfaces: shells and 2D models.
SURFACE_MESH_TYPES = frozenset({"Shell", *PLANE_MODELS})
# Element types of older files, and the type that computes them now.
_FORMER_MESH_TYPES = {"Tet10T": "Tet10", "Shell2": "Shell", "Beam2": "Beam"}
# Shell element shapes. Crash shells with four nodes fold with far less artificial
# stiffness than three-node triangles.
SHELL_ELEMENT_SHAPES = ("Quad-dominant", "Triangles")
# Which surface of a solid part carries the shells: "Automatic" is its midsurface.
SHELL_SURFACES = ("Automatic", "Outer skin")
# Gmsh Mesh.Algorithm3D codes of the volume mesher choices.
MESH_ALGORITHMS = ("Delaunay", "Frontal", "HXT", "Transfinite", "Sweep")
# The sections CalculiX computes for beams. A truss only needs an area.
BEAM_PROFILES = ("Rect", "Circ", "Pipe", "Box", "General")


class MeshSettings(SettingsBlock):
    """Element type and size of the analysis mesh."""

    KIND = "mesh"
    TITLE = "Mesh"

    def declare(self) -> None:
        self.create_property("mesh_type", "Tet10", widget_type="combo", items=MESH_TYPES)
        self.create_property("element_size", 5.0, widget_type="float")
        # Zero keeps the Gmsh default for each control, so old meshes stay identical.
        self.create_property("curvature_elements", 0, widget_type="int")
        self.create_property("min_element_size", 0.0, widget_type="float")
        self.create_property("growth_rate", 0.0, widget_type="float")
        self.create_property("mesh_algorithm", "Delaunay", widget_type="combo", items=MESH_ALGORITHMS)
        self.create_property("shell_elements", "Quad-dominant", widget_type="combo",
                             items=SHELL_ELEMENT_SHAPES)
        self.create_property("shell_surface", "Automatic", widget_type="combo",
                             items=SHELL_SURFACES)
        # Second-order shells and beams for CalculiX, whose first-order ones are far too
        # stiff in bending. The crash solver needs first-order shells.
        self.create_property("section_order", 2, widget_type="int")
        self.create_property("optimize_high_order", False, widget_type="bool")
        self.create_property("compound_parts", False, widget_type="bool")
        self.create_property("sweep_layers", 0, widget_type="int")

    def set_property(self, name: str, value: Any, push_undo: bool = True) -> None:
        if name == "mesh_type":
            value = _FORMER_MESH_TYPES.get(value, value)
        elif name == "shell_surface" and value == "Midsurface":  # A second name of older files.
            value = "Automatic"
        super().set_property(name, value, push_undo)


_SIZE_STEPS = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def suggested_element_size(shapes: Sequence[Any]) -> float | None:
    """A round element size in mm for the first mesh of these CAD bodies, None without any.

    It is the mean wall of the thinnest body, 2 V/A, between 1/80 and 1/25 of the diagonal of
    the model: one quadratic element across a wall, and a mesh that solves in seconds.
    """
    bodies = [body for shape in shapes for body in (shape.vals() if hasattr(shape, "vals") else [shape])
              if callable(getattr(body, "BoundingBox", None))]
    if not bodies:
        return None
    boxes = [body.BoundingBox() for body in bodies]
    diagonal = float(np.linalg.norm([
        max(getattr(box, f"{axis}max") for box in boxes) - min(getattr(box, f"{axis}min") for box in boxes)
        for axis in "xyz"]))
    if not np.isfinite(diagonal) or diagonal <= 0.0:
        return None
    walls = [2.0 * body.Volume() / body.Area() for body in bodies if body.Solids() and body.Area() > 0.0]
    size = float(np.clip(min(walls, default=diagonal / 40.0), diagonal / 80.0, diagonal / 25.0))
    decade = 10.0 ** np.floor(np.log10(size))
    return float(f"{min((step * decade for step in _SIZE_STEPS), key=lambda step: abs(np.log(step / size))):.6g}")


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
    if curvature and not min_size:
        min_size = 0.05 * min_local_size  # a tiny fillet of a CAD model must not fill the mesh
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
    TITLE = "Shell section"

    def declare(self) -> None:
        self.create_property("shell_thickness", 1.5, widget_type="float")
        self.create_property("shell_nip", 5, widget_type="int")
        self.create_property("shell_offset", 0.0, widget_type="float")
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
        self.create_property("area", 100.0, widget_type="float")
        self.create_property("orientation", "Y", widget_type="combo", items=["X", "Y", "Z"])

    def section_payload(self, *, truss: bool = False) -> dict[str, Any]:
        """The cross-section as plain numbers; *truss* members only use its area."""
        profile = str(self.get_property("profile") or "Rect")
        if profile not in BEAM_PROFILES or (profile == "General" and not truss):
            raise StudyError(
                f"CalculiX has no beam section for the {profile} profile. Choose a rectangle, circle, "
                "pipe or box, or mesh the member with shell or solid elements."
            )
        used = {"Rect": ("width", "height"), "Circ": ("radius",), "Pipe": ("radius", "wall_thickness"),
                "Box": ("width", "height", "wall_thickness"), "General": ("area",)}[profile]
        sizes = {name: require_number(self.get_property(name), f"Beam {name.replace('_', ' ')}", positive=True)
                 for name in used}
        wall = sizes.get("wall_thickness", 0.0)
        if (profile == "Pipe" and wall >= sizes["radius"]) or (
                profile == "Box" and 2.0 * wall >= min(sizes["width"], sizes["height"])):
            raise StudyError("The beam wall is thicker than the section allows.")
        axis = str(self.get_property("orientation") or "Y")
        if axis not in ("X", "Y", "Z"):
            raise StudyError("Choose X, Y, or Z for the beam section direction.")
        direction = tuple(float(axis == name) for name in "XYZ")
        return {"profile": profile, **sizes, "direction": direction, "truss": truss}


class BeamLineMesh:
    def __init__(self, points, lines) -> None:
        from scipy.spatial import cKDTree

        arr = np.asarray(lines, dtype=int)
        width = arr.shape[1]
        points = np.asarray(points, dtype=float)
        # STEP keeps no shared end points of separate lines: members that meet
        # at a joint arrive with a node each and would hang unconnected.
        pairs = cKDTree(points).query_pairs(1e-6 * float(np.max(np.ptp(points, axis=0))), output_type="ndarray")
        if len(pairs):
            joint = np.arange(len(points))
            np.minimum.at(joint, pairs[:, 1], pairs[:, 0])
            arr = joint[arr]
        used, indices = np.unique(arr, return_inverse=True)
        self.p = np.ascontiguousarray(points[used].T)
        self.t = indices.reshape(-1, width).T
        self.cell_blocks = [("line3" if width == 3 else "line", self.t.T)]


class VolumeSolidMesh:
    """FEA mesh with several element types (Hex8, Hex20, Wedge6, Wedge15, Tet4, Tet10, 2D)."""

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


def _temporary_directory() -> str:
    """Return a RAM disk if there is one, else the temporary folder."""
    for path in ("R:\\", "Z:\\", "/dev/shm/", tempfile.gettempdir()):
        if not os.path.isdir(path):
            continue
        try:
            with tempfile.NamedTemporaryFile(prefix=".pylcss_probe_", dir=path):
                pass
            return path
        except OSError:
            continue
    raise StudyError("No temporary folder for meshing can be written to.")


def generate_mesh(
    shape: Any,
    settings: MeshSettings,
    *,
    face_sizes: Sequence[tuple[Any, float]] = (),
    cancel_callback: Any = None,
) -> Any:
    """Create the mesh and keep track of which nodes lie on which CAD face.

    *face_sizes* pairs faces of the shape with the element size on them.
    """
    from .cad_meshing import mesh_with_gmsh
    from pylcss.cae.solver_backends.selection import normalize_geometries
    from .mesh_quality import attach_mesh_quality

    if shape is None:
        raise StudyError("The part has no CAD geometry to mesh.")
    size = require_number(settings.get_property("element_size"), "Element size", positive=True)
    mesh_type = str(settings.get_property("mesh_type") or "Tet")
    if mesh_type not in MESH_TYPES:
        raise StudyError(f"Unsupported mesh type {mesh_type!r}.")

    if hasattr(shape, "toCompound"):
        shape = shape.toCompound()
    base = shape.val() if hasattr(shape, "val") else shape
    if mesh_type in {"Beam", "Truss"}:
        if not base.Edges() or base.Faces():
            raise StudyError("Beam and truss elements need a centerline. Use the beam centerline "
                             "geometry or import CAD edges.")
        if face_sizes:
            raise StudyError("A beam mesh can only use the global element size.")
        if mesh_type == "Truss" and any(edge.geomType() != "LINE" for edge in base.Edges()):
            raise StudyError("Truss members are straight between their joints. Use beam elements for curved lines.")
    if mesh_type in PLANE_MODELS and (base.Solids() or not base.Faces()):
        raise StudyError("A 2D model is a flat face in the XY plane. Use a plate surface, or a sketch in a CAD file or script.")
    part_faces = base.Faces() if face_sizes else ()
    refinements: list[tuple[list[Any], float]] = []
    for raw_faces, raw_size in face_sizes:
        local = require_number(raw_size, "Local mesh size", positive=True)
        if local >= size:
            raise StudyError(f"The local mesh size ({local:g} mm) must be smaller than the element size ({size:g} mm).")
        faces = normalize_geometries(raw_faces)
        if not faces or any(
            not callable(getattr(face, "isSame", None)) or not any(face.isSame(other) for other in part_faces)
            for face in faces
        ):
            raise StudyError("A local mesh size uses faces that are not on the meshed part.")
        refinements.append((faces, local))
    min_local_size = min([size, *(local for _faces, local in refinements)])
    controls = mesh_controls(settings, size, min_local_size)
    second_order = mesh_type in {"Tet10", "Hex20"} or (
        mesh_type in SURFACE_MESH_TYPES | {"Beam"} and int(settings.get_property("section_order")) == 2)
    shell_elements = str(settings.get_property("shell_elements") or "Quad-dominant")
    if shell_elements not in SHELL_ELEMENT_SHAPES:
        raise StudyError(f"Unsupported shell element shape {shell_elements!r}.")
    shell_surface = str(settings.get_property("shell_surface") or "Automatic")
    if shell_surface not in SHELL_SURFACES:
        raise StudyError(f"Unsupported shell surface {shell_surface!r}.")
    try:
        with tempfile.TemporaryDirectory(dir=_temporary_directory(), prefix="pylcss_mesh_") as tmp:
            folder = Path(tmp)
            data = mesh_with_gmsh(
                folder,
                base,
                mesh_type,
                size,
                second_order=second_order,
                refinements=refinements,
                cancel_callback=cancel_callback,
                quad_dominant=mesh_type in SURFACE_MESH_TYPES and shell_elements == "Quad-dominant",
                optimize_high_order=bool(settings.get_property("optimize_high_order"))
                if settings.has_property("optimize_high_order")
                else False,
                sweep_layers=int(settings.get_property("sweep_layers") or 0)
                if settings.has_property("sweep_layers")
                else 0,
                **controls,
            )
            if mesh_type in SURFACE_MESH_TYPES:
                mesh = shell_mesh_from_gmsh(data, base, shell_surface)
            elif mesh_type in {"Beam", "Truss"}:
                lines = data.cells_dict.get("line3" if second_order else "line")
                if lines is None or not len(lines):
                    raise StudyError("The mesher produced no beam/truss elements.")
                mesh = BeamLineMesh(data.points, lines)
            else:
                mesh = _load_generated_mesh(data, mesh_type)
        report = attach_mesh_quality(mesh)
        if not report["solver_ready"]:
            advice = ("Use quadratic tetrahedra for this part." if mesh_type in {"Hex", "Hex20"}
                      else "Refine the mesh or repair the CAD geometry.")
            raise StudyError(f"{report['assessment']} {advice}")
        _attach_cad_selection_metadata(mesh, min_local_size)
        logger.info("Gmsh: %d nodes, %d elements (%s); lowest quality %s",
                    mesh.p.shape[1], mesh.t.shape[1], mesh_type, report.get("min_mean_ratio", "-"))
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
        mesh = _load_generated_mesh(part, mesh_type)
        report = attach_mesh_quality(mesh)
        if not report["solver_ready"]:
            raise StudyError(report["assessment"])
        _attach_cad_selection_metadata(mesh, size)
        mesh.contact_mesh_group = group
        meshes.append(mesh)
    return meshes


def _attach_cad_selection_metadata(mesh: Any, effective_size: float) -> None:
    """Store in the mesh which nodes lie on which CAD face, and a tolerance that fits the element
    size. With a fixed tolerance, nodes inside the part or on the opposite face could be selected on
    fine meshes and thin parts.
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


def _load_generated_mesh(data, mesh_type: str):
    """The solid mesh in the form the solvers read."""
    if mesh_type in {"Hex", "Hex20"}:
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
        if not blocks:
            raise StudyError(f"The mesher did not produce any 3D elements for {mesh_type}.")
        return VolumeSolidMesh(data.points, blocks)

    from skfem import MeshTet2
    from skfem.io import from_meshio

    mesh = from_meshio(data)
    if mesh.t.ndim != 2 or mesh.t.shape[0] != 4 or not mesh.t.shape[1]:
        raise StudyError("The mesher did not produce a tetrahedral volume mesh.")
    if mesh_type == "Tet10":
        if not isinstance(mesh, MeshTet2):
            raise StudyError("The mesher produced no quadratic tetrahedra.")
        from pylcss.cae.solver_backends.mesh import tet10_connectivity
        from pylcss.cae.solver_backends.tet10_geometry import straighten_folded_tet10

        elements, nodes = straighten_folded_tet10(mesh.doflocs.T, tet10_connectivity(mesh).T)
        if elements:
            logger.warning("%d curved midside nodes of %d folded Tet10 elements were moved to their "
                           "straight edge midpoints to keep every Jacobian positive.", nodes, elements)
    return mesh
