# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Mesh validation and connectivity conversion for external solver decks."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from pylcss.cae.solver_backends.base import SolverBackendError


FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int_]


def _points(mesh: Any, *, label: str) -> FloatArray:
    if mesh is None or not hasattr(mesh, "p"):
        raise SolverBackendError(f"{label} expected a mesh with node coordinates.")
    try:
        points = np.asarray(mesh.p, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(f"{label} node coordinates are not numeric.") from exc
    if points.ndim != 2 or points.shape[0] != 3 or points.shape[1] == 0:
        raise SolverBackendError(
            f"{label} mesh.p must have shape (3, N) with N > 0; got {points.shape!r}."
        )
    if not np.all(np.isfinite(points)):
        raise SolverBackendError(f"{label} mesh contains non-finite node coordinates.")
    return points.T


def _connectivity(mesh: Any, *, rows: int, label: str) -> IntArray:
    if mesh is None or not hasattr(mesh, "t"):
        raise SolverBackendError(f"{label} expected a mesh with element connectivity.")
    try:
        numeric = np.asarray(mesh.t, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(
            f"{label} element connectivity is not integral."
        ) from exc
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
        raise SolverBackendError(
            f"{label} element connectivity must contain finite integer indices."
        )
    connectivity = numeric.astype(int)
    if (
        connectivity.ndim != 2
        or connectivity.shape[0] < rows
        or connectivity.shape[1] == 0
    ):
        raise SolverBackendError(
            f"{label} mesh.t must have at least {rows} rows and one element; "
            f"got {connectivity.shape!r}."
        )
    return connectivity


def _validate_indices(
    cells: IntArray,
    *,
    node_count: int,
    label: str,
) -> None:
    if np.any(cells < 0) or np.any(cells >= node_count):
        raise SolverBackendError(
            f"{label} connectivity contains a node index outside [0, {node_count - 1}]."
        )


def _element_tolerance(
    points: FloatArray, cells: IntArray, *, dimension: int
) -> FloatArray:
    """Scale degeneracy checks to each element, independent of distant nodes."""
    diagonal = np.linalg.norm(np.ptp(points[cells], axis=1), axis=1)
    scale = np.maximum(diagonal, np.finfo(float).tiny)
    return 128.0 * np.finfo(float).eps * scale**dimension


def mesh_to_tet4(
    mesh: Any,
    warnings: list[str],
) -> tuple[FloatArray, IntArray]:
    """Return validated, positively oriented four-node tetrahedra."""
    points = _points(mesh, label="Tetrahedral deck writer")
    connectivity = _connectivity(
        mesh,
        rows=4,
        label="Tetrahedral deck writer",
    )
    cells = connectivity[:4].T.copy()
    _validate_indices(
        cells,
        node_count=points.shape[0],
        label="Tetrahedral mesh",
    )
    if connectivity.shape[0] > 4:
        warnings.append(
            "Higher-order tetrahedra were downgraded to their four corner "
            "nodes for this external deck."
        )

    v0, v1, v2, v3 = (points[cells[:, index]] for index in range(4))
    signed_six_volume = np.einsum(
        "ij,ij->i",
        np.cross(v1 - v0, v2 - v0),
        v3 - v0,
    )
    degenerate = np.abs(signed_six_volume) <= _element_tolerance(
        points, cells, dimension=3
    )
    if np.any(degenerate):
        raise SolverBackendError(
            f"Tetrahedral mesh contains {int(np.count_nonzero(degenerate))} "
            "degenerate element(s); repair or remesh before solving."
        )

    flipped = signed_six_volume < 0.0
    if np.any(flipped):
        cells[flipped, 0], cells[flipped, 1] = (
            cells[flipped, 1],
            cells[flipped, 0].copy(),
        )
    return points, cells


def compact_tet4_mesh(
    mesh: Any,
    warnings: list[str],
) -> tuple[Any, dict[int, int] | None]:
    """Return a corner-only linear tetrahedron mesh free of orphan midside nodes.

    Returns ``(mesh, None)`` unchanged for shells or already-compact Tet4 meshes.
    For higher-order tetrahedral meshes (e.g. Tet10) whose midside nodes are
    unused by linear elements, returns a new ``skfem.MeshTet`` containing only
    referenced corner vertices along with the ``old_index -> new_index`` map.
    """
    if is_shell_mesh(mesh):
        return mesh, None
    points = _points(mesh, label="Tetrahedral mesh")
    connectivity = _connectivity(mesh, rows=4, label="Tetrahedral mesh")
    corners = connectivity[:4]
    used = np.unique(corners)
    if connectivity.shape[0] == 4 and used.size == points.shape[0]:
        return mesh, None

    if connectivity.shape[0] > 4 or tet10_connectivity(mesh) is not None:
        warnings.append(
            "Higher-order tetrahedra (Tet10) are not supported by OpenCourant "
            "explicit solid elements; downgraded to linear Tet4 corner nodes "
            f"({points.shape[0] - used.size} unused midside node(s) removed)."
        )
    elif used.size < points.shape[0]:
        warnings.append(
            f"Removed {points.shape[0] - used.size} unused orphan node(s) before "
            "building the OpenCourant deck."
        )

    remap = np.full(points.shape[0], -1, dtype=int)
    remap[used] = np.arange(used.size, dtype=int)
    compact_points = np.ascontiguousarray(points[used].T)
    compact_cells = np.ascontiguousarray(remap[corners])

    try:
        from skfem import MeshTet

        compact_mesh: Any = MeshTet(compact_points, compact_cells)
    except Exception:
        class _CompactTetMesh:
            def __init__(self, p: FloatArray, t: IntArray) -> None:
                self.p = p
                self.t = t

        compact_mesh = _CompactTetMesh(compact_points, compact_cells)

    for attr in (
        "geometry_selection_tolerance_mm",
        "element_size_mm",
        "quality_report",
        "cad_source",
    ):
        if hasattr(mesh, attr):
            try:
                setattr(compact_mesh, attr, getattr(mesh, attr))
            except Exception:
                pass

    index_map = {int(old): int(new) for old, new in zip(used.tolist(), range(used.size))}
    return compact_mesh, index_map


def tet10_connectivity(mesh: Any) -> IntArray | None:
    """Return ``(10, N)`` quadratic tetrahedron connectivity when available."""
    if mesh is None or not hasattr(mesh, "t"):
        return None
    direct = np.asarray(mesh.t, dtype=int)
    if direct.ndim == 2 and direct.shape[0] == 10:
        return direct
    try:
        element_dofs = np.asarray(mesh.dofs.element_dofs, dtype=int)
    except (AttributeError, TypeError, ValueError):
        return None
    if element_dofs.ndim == 2 and element_dofs.shape[0] == 10:
        return element_dofs
    return None


def mesh_to_tet10(
    mesh: Any,
    warnings: list[str],
    *, check_jacobians: bool = False,
) -> tuple[FloatArray, IntArray]:
    """Return validated, positively oriented ten-node C3D10 tetrahedra."""
    del warnings  # Kept for API symmetry with the linear converter.
    points = _points(mesh, label="C3D10 deck writer")
    connectivity = tet10_connectivity(mesh)
    if connectivity is None or connectivity.shape[1] == 0:
        raise SolverBackendError(
            "C3D10 deck writer expected ten-node connectivity in mesh.t or "
            "mesh.dofs.element_dofs."
        )
    cells = connectivity.T.copy()
    _validate_indices(cells, node_count=points.shape[0], label="C3D10 mesh")

    v0, v1, v2, v3 = (points[cells[:, index]] for index in range(4))
    signed_six_volume = np.einsum(
        "ij,ij->i",
        np.cross(v1 - v0, v2 - v0),
        v3 - v0,
    )
    degenerate = np.abs(signed_six_volume) <= _element_tolerance(
        points, cells[:, :4], dimension=3
    )
    if np.any(degenerate):
        raise SolverBackendError(
            f"C3D10 mesh contains {int(np.count_nonzero(degenerate))} "
            "degenerate element(s); repair or remesh before solving."
        )

    if check_jacobians:
        from .tet10_geometry import jacobian_ratio_bounds, tet10_geometry_stamp, valid_jacobians

        # The mesh quality check already verified this exact geometry.
        stamp = getattr(mesh, "tet10_jacobians_verified", None)
        if stamp is not None and stamp == tet10_geometry_stamp(points, cells):
            valid = np.ones(len(cells), dtype=bool)
        else:
            valid = valid_jacobians(jacobian_ratio_bounds(points, cells))
        if not valid.all():
            raise SolverBackendError(
                f"C3D10 mesh has {np.count_nonzero(~valid)} element(s) without a positive "
                "Jacobian throughout the element. Refine the mesh or repair the CAD."
            )
    flipped = signed_six_volume < 0.0
    if np.any(flipped):
        cells[flipped, 0], cells[flipped, 1] = (
            cells[flipped, 1],
            cells[flipped, 0].copy(),
        )
        cells[flipped, 5], cells[flipped, 6] = (
            cells[flipped, 6],
            cells[flipped, 5].copy(),
        )
        cells[flipped, 7], cells[flipped, 8] = (
            cells[flipped, 8],
            cells[flipped, 7].copy(),
        )
    return points, cells


def straight_sided_tetrahedra(mesh: Any) -> bool:
    """Whether quadratic edge nodes lie at their corner-edge midpoints."""
    if tet10_connectivity(mesh) is None:
        return True
    points, cells = mesh_to_tet10(mesh, [])
    edges = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    for local_midpoint, (first, second) in enumerate(edges, start=4):
        expected = .5*(points[cells[:, first]]+points[cells[:, second]])
        if not np.allclose(points[cells[:, local_midpoint]], expected, rtol=0.,
                           atol=max(1e-12, float(np.ptp(points, axis=0).max())*1e-10)):
            return False
    return True


def crash_part_of_nodes(mesh: Any, node_index: Any) -> IntArray:
    """Index into ``mesh.crash_parts`` of each zero-based node; zeros for one part."""
    parts = getattr(mesh, "crash_parts", None)
    node_index = np.asarray(node_index, dtype=int)
    if not parts:
        return np.zeros(node_index.shape, dtype=int)
    starts = np.array([part.node_start for part in parts])
    return np.searchsorted(starts, node_index, side="right") - 1


def element_density_thickness(mesh: Any, material: dict[str, Any],
                              first_nodes: Any) -> tuple[FloatArray, FloatArray]:
    """Density and shell thickness of elements given by their first node.

    One part uses *material* and ``mesh.shell_thickness``; an assembled crash
    model takes both from the part that owns each element.
    """
    density = float(material.get("rho", material.get("density", 7.85e-9)))
    thickness = float(getattr(mesh, "shell_thickness", 1.5) or 1.5)
    first_nodes = np.asarray(first_nodes, dtype=int)
    parts = getattr(mesh, "crash_parts", None)
    if not parts:
        return np.full(first_nodes.shape, density), np.full(first_nodes.shape, thickness)
    owner = crash_part_of_nodes(mesh, first_nodes)
    densities = np.array([float(part.material.get("rho", part.material.get("density", density)))
                          for part in parts])
    thicknesses = np.array([float(part.thickness or thickness) for part in parts])
    return densities[owner], thicknesses[owner]


def is_shell_mesh(mesh: Any) -> bool:
    """Return whether a mesh exposes triangle surface connectivity."""
    if mesh is None or not hasattr(mesh, "t"):
        return False
    connectivity = np.asarray(mesh.t)
    return connectivity.ndim == 2 and connectivity.shape[0] == 3


def shell_quad_triangles(mesh: Any) -> IntArray:
    """Return the ``(Nq, 2)`` triangle pairs that split the mesh's quadrilaterals.

    A quad-dominant shell mesh is stored as triangles so that selection, the
    viewer and the implicit solvers keep one element type; each quadrilateral
    ``(a, b, c, d)`` is the triangle pair ``(a, b, c)`` and ``(a, c, d)``.
    """
    pairs = getattr(mesh, "shell_quad_triangles", None)
    if pairs is None:
        return np.empty((0, 2), dtype=int)
    pairs = np.asarray(pairs, dtype=int)
    if pairs.size == 0:
        return np.empty((0, 2), dtype=int)
    return pairs.reshape(-1, 2)


def shell_deck_elements(
    mesh: Any,
    warnings: list[str],
) -> tuple[FloatArray, IntArray, IntArray, int]:
    """Return the shell elements of an explicit deck.

    Paired triangles become one four-node shell; every other triangle is a
    three-node shell written with ``n4 = n3``.  An element keeps the 1-based
    index of its first triangle as its id, so the solver's element ids address
    ``mesh.t`` columns directly.  Returns ``(points, elements, ids, quads)``
    with ``elements`` of shape ``(N, 4)``.
    """
    points, triangles, kept = _shell_triangles(mesh, warnings)
    triangle_ids = np.flatnonzero(kept)
    pairs = shell_quad_triangles(mesh)
    rows = np.full(kept.size, -1, dtype=int)
    rows[triangle_ids] = np.arange(triangle_ids.size)
    second = np.zeros(kept.size, dtype=bool)
    quad_of_first: dict[int, IntArray] = {}
    if pairs.size:
        connectivity = _connectivity(mesh, rows=3, label="Shell deck writer").T
        valid = (
            (pairs >= 0).all(axis=1)
            & (pairs < kept.size).all(axis=1)
            & (pairs[:, 0] != pairs[:, 1])
        )
        for first, other in pairs[valid]:
            if not (kept[first] and kept[other]) or second[first] or second[other]:
                continue
            a, b, c = connectivity[first]
            a2, c2, d = connectivity[other]
            if a2 != a or c2 != c or d in (a, b, c):
                continue
            quad_of_first[int(first)] = np.array([a, b, c, d], dtype=int)
            second[other] = True
    elements: list[IntArray] = []
    ids: list[int] = []
    for index in triangle_ids:
        if second[index]:
            continue
        quad = quad_of_first.get(int(index))
        if quad is not None:
            elements.append(quad)
        else:
            a, b, c = triangles[rows[index]]
            elements.append(np.array([a, b, c, c], dtype=int))
        ids.append(int(index) + 1)
    return (
        points,
        np.asarray(elements, dtype=int).reshape(-1, 4),
        np.asarray(ids, dtype=int),
        len(quad_of_first),
    )


def spread_quad_cell_values(mesh: Any, values: FloatArray | None) -> FloatArray | None:
    """Copy each quadrilateral's value from its first to its second triangle."""
    if values is None:
        return None
    pairs = shell_quad_triangles(mesh)
    if pairs.size == 0:
        return values
    valid = (pairs >= 0).all(axis=1) & (pairs < values.size).all(axis=1)
    pairs = pairs[valid]
    values[pairs[:, 1]] = values[pairs[:, 0]]
    return values


def mesh_to_shell(
    mesh: Any,
    warnings: list[str],
) -> tuple[FloatArray, IntArray]:
    """Return validated three-node shell triangles, dropping zero-area cells."""
    points, triangles, _ = _shell_triangles(mesh, warnings)
    return points, triangles


def _shell_triangles(
    mesh: Any,
    warnings: list[str],
) -> tuple[FloatArray, IntArray, NDArray[np.bool_]]:
    points = _points(mesh, label="Shell deck writer")
    connectivity = _connectivity(mesh, rows=3, label="Shell deck writer")
    if connectivity.shape[0] != 3:
        raise SolverBackendError(
            f"Shell mesh.t must have shape (3, N); got {connectivity.shape!r}."
        )
    triangles = connectivity.T.copy()
    _validate_indices(
        triangles,
        node_count=points.shape[0],
        label="Shell mesh",
    )

    v0 = points[triangles[:, 0]]
    twice_area = np.linalg.norm(
        np.cross(
            points[triangles[:, 1]] - v0,
            points[triangles[:, 2]] - v0,
        ),
        axis=1,
    )
    area_tolerance = _element_tolerance(points, triangles, dimension=2)
    keep = twice_area > area_tolerance
    dropped = int(np.count_nonzero(~keep))
    if dropped:
        warnings.append(
            f"Dropped {dropped}/{triangles.shape[0]} degenerate shell "
            "triangle(s) before writing the OpenCourant deck."
        )
        triangles = triangles[keep]
    if triangles.shape[0] == 0:
        raise SolverBackendError("Shell mesh contains no non-degenerate elements.")
    return points, triangles, keep


def id_lines(ids: Iterable[int], per_line: int = 12) -> list[str]:
    """Format solver ids into comma-separated deck lines."""
    if per_line <= 0:
        raise ValueError("per_line must be greater than zero")
    values = [int(value) for value in ids]
    return [
        ", ".join(str(value) for value in values[index : index + per_line])
        for index in range(0, len(values), per_line)
    ]


def load_vector(load: dict[str, Any]) -> FloatArray:
    """Return a validated finite three-vector from a load dictionary."""
    try:
        vector = np.asarray(
            load.get("vector", [0.0, 0.0, 0.0]),
            dtype=float,
        ).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError("Load vector must contain three numbers.") from exc
    if vector.size != 3 or not np.all(np.isfinite(vector)):
        raise SolverBackendError(
            "Load vector must contain exactly three finite numbers."
        )
    return vector
