# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shape of the elements of a mesh, before a run.

The quality of an element is 1 for the ideal shape and 0 for a collapsed one:

- Tetrahedra and triangles: mean ratio, the volume or area for the length of the edges
  (Liu and Joe, "Relationship between tetrahedron shape measures", BIT 34, 1994).
- Hexahedra, wedges and quads: smallest scaled Jacobian of the corners
  (Knupp et al., "The Verdict Geometric Quality Library", SAND2007-1751).
"""

from __future__ import annotations

from typing import Any, NamedTuple, NotRequired, TypedDict

import numpy as np

from pylcss.cae.solver_backends.element_faces import corner_count, element_family, face_triangles
from pylcss.cae.solver_backends.mesh import shell_quad_triangles, tet10_connectivity
from pylcss.cae.solver_backends.tet10_geometry import jacobian_ratio_bounds, tet10_geometry_stamp, valid_jacobians

# Below this an element counts as collapsed.
_COLLAPSED = 1e-6
# A mesh is called poor if more than 5% of its elements are below this quality.
_POOR = 0.2

# Each corner with its three neighbors, so that the edges to them form a right-handed system.
_HEX_CORNERS = np.array([
    (0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7),
    (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3)])
_WEDGE_CORNERS = np.array([
    (0, 1, 2, 3), (1, 2, 0, 4), (2, 0, 1, 5), (3, 5, 4, 0), (4, 3, 5, 1), (5, 4, 3, 2)])
_EDGES = {
    "tri": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tet": ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
    "wedge": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "hex": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)),
}


class MeshQualityReport(TypedDict):
    """Stored with the mesh and its results. The ``mean_ratio`` entries are the quality of all element types."""

    element_count: int
    solver_ready: bool
    assessment: str
    min_mean_ratio: NotRequired[float]
    p05_mean_ratio: NotRequired[float]
    mean_mean_ratio: NotRequired[float]
    max_edge_ratio: NotRequired[float]
    min_jacobian_ratio_bound: NotRequired[float]
    shell_quad_count: NotRequired[int]
    shell_triangle_count: NotRequired[int]
    shell_triangle_share: NotRequired[float]
    min_quad_jacobian_ratio: NotRequired[float]
    max_quad_warpage_deg: NotRequired[float]
    min_quad_angle_deg: NotRequired[float]
    max_quad_angle_deg: NotRequired[float]


class RatedElements(NamedTuple):
    """The elements of one family with their quality and the ratio of their longest to their shortest edge."""

    family: str
    corners: np.ndarray
    quality: np.ndarray
    edge_ratio: np.ndarray


def attach_mesh_quality(mesh: Any) -> MeshQualityReport:
    """Check *mesh* and store the report in it."""
    report = assess_mesh_quality(mesh)
    mesh.quality_report = report
    cells = tet10_connectivity(mesh)
    if cells is not None and report["solver_ready"]:
        mesh.tet10_jacobians_verified = tet10_geometry_stamp(np.asarray(mesh.p, dtype=float).T, cells.T)
    return report


def assess_mesh_quality(mesh: Any) -> MeshQualityReport:
    blocks = rated_elements(mesh)
    count = sum(len(block.corners) for block in blocks)
    if not count:
        return {"element_count": 0, "solver_ready": False, "assessment": "The mesh has no elements."}
    if all(block.family == "line" for block in blocks):
        whole = all(block.quality.all() for block in blocks)
        return {"element_count": count, "solver_ready": whole,
                "assessment": "" if whole else "The mesh has elements without a length."}

    quality = np.concatenate([block.quality for block in blocks])
    low = float(np.percentile(quality, 5.0))
    report: MeshQualityReport = {
        "element_count": count,
        "solver_ready": bool(quality.min() > _COLLAPSED),
        "assessment": "",
        "min_mean_ratio": float(quality.min()),
        "p05_mean_ratio": low,
        "mean_mean_ratio": float(quality.mean()),
        "max_edge_ratio": float(max(block.edge_ratio.max() for block in blocks)),
    }
    if not report["solver_ready"]:
        report["assessment"] = "The mesh has collapsed or inverted elements."
    elif low < _POOR:
        report["assessment"] = "More than 5% of the elements have a poor shape."
    _add_quads(report, blocks, np.asarray(mesh.p, dtype=float).T)
    _add_jacobian_bound(report, mesh)
    return report


def worst_element_triangles(mesh: Any, count: int = 8) -> np.ndarray:
    """Nodes of triangles on the faces of the *count* elements with the lowest quality."""
    blocks = [block for block in rated_elements(mesh) if block.family != "line"]
    if not blocks:
        return np.empty((0, 3), dtype=int)
    limit = np.sort(np.concatenate([block.quality for block in blocks]))[:count][-1]
    worst = [(block, np.flatnonzero(block.quality <= limit)[:count]) for block in blocks]
    return np.concatenate([face_triangles(block.family, block.corners[rows]) for block, rows in worst if len(rows)])


# -- quality of each element ---------------------------------------------------------------
def rated_elements(mesh: Any) -> list[RatedElements]:
    points = np.asarray(mesh.p, dtype=float).T
    blocks = []
    for family, cells in _corner_cells(mesh):
        if cells.size and (cells.min() < 0 or cells.max() >= len(points)):
            raise ValueError("The mesh refers to a node that does not exist.")
        if not len(cells):
            continue
        corners = points[cells]
        if family == "line":
            length = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
            blocks.append(RatedElements(family, cells, (length > 0.0).astype(float), np.ones(len(cells))))
            continue
        ends = np.array(_EDGES[family])
        lengths = np.linalg.norm(corners[:, ends[:, 1]] - corners[:, ends[:, 0]], axis=2)
        measure = {"tet": _tet_mean_ratio, "tri": _triangle_mean_ratio}.get(family)
        quality = measure(corners, lengths) if measure else _scaled_jacobian(family, corners)
        blocks.append(RatedElements(
            family, cells, np.nan_to_num(np.minimum(quality, 1.0)), _ratio(lengths.max(axis=1), lengths.min(axis=1), np.inf)))
    return blocks


def _corner_cells(mesh: Any) -> list[tuple[str, np.ndarray]]:
    """Family and corner nodes of the elements. A quad of a shell mesh counts as one element."""
    blocks = getattr(mesh, "cell_blocks", None)
    if blocks and not hasattr(mesh, "shell_thickness"):
        families = [(element_family(name), np.asarray(cells, dtype=int)) for name, cells in blocks]
        return [(family, cells[:, :corner_count(family)]) for family, cells in families]
    cells = np.asarray(mesh.t, dtype=int).T
    if cells.shape[1] == 2:
        return [("line", cells)]
    if cells.shape[1] != 3:
        return [("tet", cells[:, :4])]
    pairs = shell_quad_triangles(mesh)
    single = np.ones(len(cells), dtype=bool)
    single[pairs.ravel()] = False
    quads = np.column_stack((cells[pairs[:, 0]], cells[pairs[:, 1], 2]))
    return [("tri", cells[single]), ("quad", quads)]


def _ratio(top: np.ndarray, bottom: np.ndarray, otherwise: float) -> np.ndarray:
    return np.divide(top, bottom, out=np.full(len(top), otherwise), where=bottom > 0.0)


def _tet_mean_ratio(corners: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))) / 6.0
    return _ratio(12.0 * np.cbrt(3.0 * volume) ** 2, np.sum(lengths**2, axis=1), 0.0)


def _triangle_mean_ratio(corners: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return _ratio(4.0 * np.sqrt(3.0) * area, np.sum(lengths**2, axis=1), 0.0)


def _scaled_jacobian(family: str, corners: np.ndarray) -> np.ndarray:
    """Smallest triple product of the unit vectors along the edges of a corner, below 0 if it is inverted."""
    if family == "quad":
        plane = _unit(np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
        ahead, behind = _unit(np.roll(corners, -1, axis=1) - corners), _unit(np.roll(corners, 1, axis=1) - corners)
        return np.einsum("ik,ijk->ij", plane, np.cross(ahead, behind)).min(axis=1)
    table, ideal = (_HEX_CORNERS, 1.0) if family == "hex" else (_WEDGE_CORNERS, np.sqrt(0.75))
    origin = corners[:, table[:, 0]]
    first, second, third = (_unit(corners[:, table[:, column]] - origin) for column in (1, 2, 3))
    return np.einsum("ijk,ijk->ij", first, np.cross(second, third)).min(axis=1) / ideal


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-300)


# -- further checks ------------------------------------------------------------------------
def _add_jacobian_bound(report: MeshQualityReport, mesh: Any) -> None:
    """A curved edge can fold a quadratic tetrahedron whose corners are well placed."""
    cells = tet10_connectivity(mesh)
    if cells is None or not report["solver_ready"]:
        return
    bounds = jacobian_ratio_bounds(np.asarray(mesh.p, dtype=float).T, cells.T)
    report["min_jacobian_ratio_bound"] = float(bounds.min())
    if not valid_jacobians(bounds).all():
        report["solver_ready"] = False
        report["assessment"] = "A curved edge folds an element."


def _add_quads(report: MeshQualityReport, blocks: list[RatedElements], points: np.ndarray) -> None:
    """The checks of quadrilateral shells that are usual for crash meshes."""
    quads = [block.corners for block in blocks if block.family == "quad"]
    if not quads:
        return
    corners = points[np.concatenate(quads)]
    ahead, behind = np.roll(corners, -1, axis=1) - corners, np.roll(corners, 1, axis=1) - corners
    angles = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", _unit(ahead), _unit(behind)), -1.0, 1.0)))
    # Warpage: the angle between the two triangles of the quad, for the worse of its two diagonals.
    normals = _unit(np.cross(ahead, behind))
    warpage = np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", normals[:, :2], normals[:, 2:]), -1.0, 1.0)))
    triangles = sum(len(block.corners) for block in blocks if block.family == "tri")
    report.update(
        shell_quad_count=len(corners),
        shell_triangle_count=triangles,
        shell_triangle_share=triangles / (triangles + len(corners)),
        min_quad_jacobian_ratio=float(quad_jacobian_ratios(corners).min()),
        max_quad_warpage_deg=float(warpage.max()),
        min_quad_angle_deg=float(angles.min()),
        max_quad_angle_deg=float(angles.max()),
    )


def quad_jacobian_ratios(corners: np.ndarray) -> np.ndarray:
    """Smallest over largest corner determinant of quads ``(N, 4, 3)``, measured in the plane of each.

    1 is a parallelogram; 0 and below is a quad with a straight or a concave corner.
    """
    plane = _unit(np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
    ahead = np.roll(corners, -1, axis=1) - corners
    behind = np.roll(corners, 1, axis=1) - corners
    determinants = np.einsum("ik,ijk->ij", plane, np.cross(ahead, behind))
    return _ratio(determinants.min(axis=1), np.abs(determinants).max(axis=1), 0.0)
