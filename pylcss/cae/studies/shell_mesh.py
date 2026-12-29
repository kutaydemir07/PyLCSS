# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shell meshes: their connectivity, their section, and how they come from Gmsh or an NPZ file.

A surface model is meshed as it is. A thin solid of constant wall thickness is reduced to its
midsurface (see :mod:`.midsurface`); a bulky solid can instead give its outer skin, which models
a closed hollow shell.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from .layup import ply_values
from .mesh_quality import quad_jacobian_ratios
from .settings import StudyError, require_number

if TYPE_CHECKING:
    from .meshing import ShellSectionSettings
    from .model import Part

logger = logging.getLogger(__name__)

# Two triangles are the better shape below this ratio of the smallest to the largest corner determinant.
_SMALLEST_JACOBIAN_RATIO = 0.2


class ShellSurfaceMesh:
    """A shell mesh in 3D with ``p``/``t`` arrays like scikit-fem.

    ``t`` always holds triangles, so selection, display and the implicit
    solvers see one element type.  Quadrilaterals are stored as the triangle
    pairs ``(a, b, c)``/``(a, c, d)`` listed in ``shell_quad_triangles``.
    Second-order connectivity is kept in ``shell_triangles6`` and ``shell_quads8``.
    """

    def __init__(
        self,
        points_3d: ArrayLike,
        triangles: ArrayLike,
        *,
        quads: ArrayLike | None = None,
        triangles6: ArrayLike | None = None,
        quads8: ArrayLike | None = None,
        shell_thickness: float = 1.0,  # The part's section sets both before a run.
        shell_nip: int = 5,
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


def element_count(mesh: Any) -> int:
    """Elements of any mesh. A shell mesh stores a four-node shell as two triangles for the display."""
    return int(np.shape(mesh.t)[1]) - len(getattr(mesh, "shell_quad_triangles", ()))


def second_order_shells(mesh: ShellSurfaceMesh) -> ShellSurfaceMesh:
    """*mesh* with a node in the middle of every element side, if it has none."""
    if mesh.shell_triangles6.size or mesh.shell_quads8.size:
        return mesh
    alone = np.ones(mesh.t.shape[1], dtype=bool)
    alone[mesh.shell_quad_triangles.ravel()] = False
    blocks = [np.asarray(cells, dtype=int) for cells in (mesh.t.T[alone], mesh.shell_quads)]
    sides = [np.stack((cells, np.roll(cells, -1, axis=1)), axis=2) for cells in blocks]
    ends, index = np.unique(np.sort(np.concatenate([s.reshape(-1, 2) for s in sides]), axis=1),
                            axis=0, return_inverse=True)
    points = mesh.p.T
    middles = index.reshape(-1) + len(points)
    cut = blocks[0].size
    return split_single_rows(_like(
        mesh, np.vstack((points, points[ends].mean(axis=1))),
        quads8=np.hstack((blocks[1], middles[cut:].reshape(-1, 4))),
        triangles6=np.hstack((blocks[0], middles[:cut].reshape(-1, 3))),
    ))


def split_distorted_quads(mesh: ShellSurfaceMesh) -> ShellSurfaceMesh:
    """*mesh* with two triangles in place of every quad that is concave or nearly a triangle.

    One quad across a tight bend becomes concave when it moves from the skin to the midsurface.
    """
    second_order = bool(mesh.shell_quads8.size)
    quads = mesh.shell_quads8 if second_order else mesh.shell_quads
    if not len(quads):
        return mesh
    distorted = quad_jacobian_ratios(mesh.p.T[quads[:, :4]]) < _SMALLEST_JACOBIAN_RATIO
    if not distorted.any():
        return mesh
    if second_order:
        return _split_quads8(mesh, distorted)
    a, b, c, d = quads[distorted].T
    single = np.ones(mesh.t.shape[1], dtype=bool)
    single[mesh.shell_quad_triangles.ravel()] = False
    triangles = np.vstack((mesh.t.T[single], np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    return _like(mesh, mesh.p.T, triangles, quads=quads[~distorted])


def split_single_rows(mesh: ShellSurfaceMesh) -> ShellSurfaceMesh:
    """*mesh* with triangles in place of every S8R that is alone between two free edges.

    S8R has four integration points. In a strip one element wide nothing stops its spurious
    mode, and the strip deflects several times too far under a load it carries correctly.
    """
    quads = mesh.shell_quads8
    if not len(quads):
        return mesh
    sides = [np.sort(np.stack((cells, np.roll(cells, -1, axis=1)), axis=2), axis=2).reshape(-1, 2)
             for cells in (quads[:, :4], mesh.shell_triangles6[:, :3])]
    _, index, uses = np.unique(np.concatenate(sides), axis=0, return_inverse=True, return_counts=True)
    free = (uses[index.reshape(-1)] == 1)[:4 * len(quads)].reshape(-1, 4)
    alone = (free[:, 0] & free[:, 2]) | (free[:, 1] & free[:, 3])
    return _split_quads8(mesh, alone) if alone.any() else mesh


def _split_quads8(mesh: ShellSurfaceMesh, chosen: np.ndarray) -> ShellSurfaceMesh:
    """*mesh* with two six-node triangles in place of each chosen eight-node quad."""
    quads, points = mesh.shell_quads8, mesh.p.T
    a, b, c, d, ab, bc, cd, da = quads[chosen].T
    centre = len(points) + np.arange(len(a))
    middles = 0.5 * points[quads[chosen, 4:]].sum(axis=1) - 0.25 * points[quads[chosen, :4]].sum(axis=1)
    return _like(mesh, np.vstack((points, middles)), quads8=quads[~chosen], triangles6=np.vstack((
        mesh.shell_triangles6,
        np.column_stack((a, b, c, ab, bc, centre)), np.column_stack((a, c, d, centre, cd, da)),
    )))


def _like(mesh: ShellSurfaceMesh, points: np.ndarray, triangles: ArrayLike = (), **cells: np.ndarray) -> ShellSurfaceMesh:
    """Another mesh with the section and the measured wall of *mesh*."""
    result = ShellSurfaceMesh(
        points, triangles, shell_thickness=mesh.shell_thickness, shell_nip=mesh.shell_nip, **cells)
    for name, value in vars(mesh).items():
        if not hasattr(result, name):
            setattr(result, name, value)
    return result


def check_shell_thickness(part: Part) -> None:
    """Zero takes the measured wall of a midsurface mesh, and a plane surface has no wall."""
    thickness = require_number(part.section.get_property("shell_thickness"), "Shell thickness", minimum=0.0)
    if thickness == 0.0 and part.geometry.source == "Plate Surface":
        raise StudyError("Enter the shell thickness. A surface has no wall to measure.")


def apply_shell_section(mesh: Any, section: ShellSectionSettings, *, for_crash: bool = True) -> None:
    """Give a shell mesh the section of its part; thickness zero takes the measured wall."""
    if not isinstance(mesh, ShellSurfaceMesh):
        return
    plies = [] if for_crash else list(section.get_property("composite_plies") or [])
    thickness = sum(ply_thickness for _angle, ply_thickness in ply_values(plies)) if plies else require_number(
        section.get_property("shell_thickness"), "Shell thickness", minimum=0.0)
    if thickness == 0.0:
        thickness = float(getattr(mesh, "midsurface_thickness_mm", 0.0) or 0.0)
        if thickness <= 0.0:
            raise StudyError(
                "Shell thickness \"From geometry\" needs a midsurface mesh of a thin solid. "
                "Enter the thickness, or mesh a thin solid with the midsurface."
            )
    mesh.shell_thickness = thickness
    if for_crash:
        mesh.shell_nip = int(section.get_property("shell_nip") or 0)
        if mesh.shell_nip < 1:
            raise StudyError("Shell integration points must be at least 1.")
        return
    mesh.shell_offset = float(section.get_property("shell_offset") or 0.0)
    mesh.shell_membrane = bool(section.get_property("membrane"))
    mesh.shell_composite_plies = plies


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
    """Load a shell mesh from an NPZ file with ``points`` and ``triangles`` and/or ``quads`` (four
    nodes in cyclic order).

    The part's shell section supplies thickness and integration points.
    """
    from .mesh_quality import attach_mesh_quality

    if path.suffix.lower() != ".npz":
        raise StudyError("Shell mesh files must use the .npz format.")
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

    mesh = ShellSurfaceMesh(points, triangles, quads=quads)
    if not attach_mesh_quality(mesh)["solver_ready"]:
        raise StudyError("The shell mesh contains collapsed or invalid elements.")
    logger.info("Loaded shell mesh %s (%d nodes, %d quads, %d triangles)", path, mesh.p.shape[1],
                quads.shape[0], triangles.shape[0])
    return mesh


def _solid_volume(base: Any) -> float:
    """Volume of the closed solids of a CAD shape; zero for a surface model."""
    solids = base.Solids() if callable(getattr(base, "Solids", None)) else ()
    return float(sum(abs(float(solid.Volume())) for solid in solids))


def shell_mesh_from_gmsh(data: Any, base: Any, shell_surface: str) -> ShellSurfaceMesh:
    """Shells on a surface model, the midsurface of a thin solid, or a solid's skin.

    A solid gets its midsurface. Its outer skin is a closed hollow shell with
    another mass and stiffness, so only the user can ask for it.
    """
    from .midsurface import MidsurfaceError, midsurface_from_meshio

    volume = _solid_volume(base)
    if volume <= 0.0 or shell_surface == "Outer skin":
        cells = {kind: data.cells_dict.get(kind) for kind in ("triangle", "quad", "triangle6", "quad8")}
        if all(rows is None or not len(rows) for rows in cells.values()):
            raise StudyError("The mesher produced no surface elements.")
        mesh = _shell_surface(data.points, *cells.values())
        mesh.shell_outer_skin = volume > 0.0
        return mesh
    try:
        mid = midsurface_from_meshio(data)
    except MidsurfaceError as exc:
        raise StudyError(
            f'No midsurface: {exc} Mesh the solid with tetrahedra, or choose shells on every face if the '
            "part really is a closed hollow shell."
        ) from exc
    mesh = _shell_surface(mid.points, mid.triangles, mid.quads, mid.triangles6, mid.quads8)
    mesh.midsurface_thickness_mm = mid.thickness
    mesh.midsurface_mass_ratio = mid.area * mid.thickness / volume
    mesh.midsurface_sheet_count = mid.sheet_count
    mesh.geometry_selection_offset_mm = 0.5 * mid.thickness
    return mesh


def _shell_surface(points: Any, triangles: Any, quads: Any, triangles6: Any, quads8: Any) -> ShellSurfaceMesh:
    """Shells of either order."""
    if triangles is None or (triangles6 is not None and len(triangles6)):
        triangles = np.empty((0, 3), dtype=int)
    if quads8 is not None and len(quads8):
        quads = None
    return split_single_rows(split_distorted_quads(ShellSurfaceMesh(
        points, triangles, quads=quads, triangles6=triangles6, quads8=quads8)))
