# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Triangle, quadrilateral-shell and tetrahedron mesh quality checks using NumPy.

The reported ``mean_ratio`` is dimensionless and equals one for an ideal
equilateral triangle/tetrahedron and approaches zero for a collapsed element.
It is intended as an immediate pre-solver diagnostic, not as a replacement for
an element formulation's Jacobian checks or a mesh-convergence study.
"""

from __future__ import annotations

from typing import Any, NotRequired, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike


class MeshLike(Protocol):
    """Structural mesh interface used by quality checks and exporters."""

    p: ArrayLike
    t: ArrayLike


class MeshQualityReport(TypedDict):
    """Serializable mesh-quality result shared by meshing workflows."""

    element_type: str
    node_count: int
    element_count: int
    valid_element_count: int
    degenerate_element_count: int
    min_mean_ratio: float
    p05_mean_ratio: float
    mean_mean_ratio: float
    max_edge_ratio: float
    solver_ready: bool
    assessment: str
    min_jacobian_ratio_bound: NotRequired[float]
    invalid_jacobian_count: NotRequired[int]
    shell_quad_count: NotRequired[int]
    shell_triangle_count: NotRequired[int]
    shell_element_count: NotRequired[int]
    shell_triangle_share: NotRequired[float]
    max_quad_warpage_deg: NotRequired[float]
    min_quad_jacobian_ratio: NotRequired[float]
    p05_quad_jacobian_ratio: NotRequired[float]
    min_quad_angle_deg: NotRequired[float]
    max_quad_angle_deg: NotRequired[float]
    worst_element_indices: NotRequired[list[int]]


_TET_EDGES = np.asarray(
    ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
    dtype=int,
)
_TRI_EDGES = np.asarray(((0, 1), (1, 2), (2, 0)), dtype=int)


def _empty_report(kind: str, nodes: int, elements: int) -> MeshQualityReport:
    return {
        "element_type": kind,
        "node_count": int(nodes),
        "element_count": int(elements),
        "valid_element_count": 0,
        "degenerate_element_count": int(elements),
        "min_mean_ratio": 0.0,
        "p05_mean_ratio": 0.0,
        "mean_mean_ratio": 0.0,
        "max_edge_ratio": float("inf"),
        "solver_ready": False,
        "assessment": "No valid elements",
    }


def assess_mesh_quality(mesh: MeshLike) -> MeshQualityReport:
    """Assess corner shape and certify the isoparametric Jacobian of Tet10 cells."""
    points = np.asarray(getattr(mesh, "p", None), dtype=float)
    connectivity = np.asarray(getattr(mesh, "t", None), dtype=int)
    if points.ndim != 2 or connectivity.ndim != 2:
        raise ValueError("Mesh quality requires two-dimensional p and t arrays.")
    if points.shape[0] < 3:
        raise ValueError("Mesh quality requires three-dimensional node coordinates.")

    nodes = int(points.shape[1])
    elements = int(connectivity.shape[1])
    if connectivity.shape[0] == 2:
        report = _empty_report("line", nodes, elements)
        if not elements or not nodes:
            return report
        if np.any(connectivity < 0) or np.any(connectivity >= nodes):
            raise ValueError("Beam connectivity references a node outside the point array.")
        lengths = np.linalg.norm(points[:, connectivity[1]] - points[:, connectivity[0]], axis=0)
        valid = np.isfinite(lengths) & (lengths > 0.0)
        if not valid.all():
            return report
        report.update(valid_element_count=elements, degenerate_element_count=0, solver_ready=True,
                      min_mean_ratio=1.0, p05_mean_ratio=1.0, mean_mean_ratio=1.0, max_edge_ratio=1.0,
                      assessment="Valid beam segments", worst_element_indices=[])
        return report
    if connectivity.shape[0] >= 4:
        kind = "tetrahedron"
        width = 4
        edges = _TET_EDGES
    elif connectivity.shape[0] == 3:
        kind = "triangle"
        width = 3
        edges = _TRI_EDGES
    else:
        raise ValueError("Only triangle and tetrahedron meshes are supported.")
    if nodes < width or elements == 0:
        return _empty_report(kind, nodes, elements)
    if np.min(connectivity[:width]) < 0 or np.max(connectivity[:width]) >= nodes:
        raise ValueError("Mesh connectivity references a node outside the point array.")

    xyz = points[:3, connectivity[:width]].transpose(2, 1, 0)
    # xyz has shape (n_elements, element_width, 3).
    edge_vectors = xyz[:, edges[:, 1], :] - xyz[:, edges[:, 0], :]
    edge_sq = np.einsum("eij,eij->ei", edge_vectors, edge_vectors)
    max_edge = np.sqrt(np.max(edge_sq, axis=1))
    min_edge = np.sqrt(np.maximum(np.min(edge_sq, axis=1), 0.0))
    edge_ratio = np.divide(
        max_edge,
        min_edge,
        out=np.full_like(max_edge, np.inf),
        where=min_edge > 0.0,
    )

    # Degeneracy is local to an element. Distant bodies or unused points must
    # not change whether a small, otherwise identical element is valid.
    length_scale = max_edge
    if kind == "tetrahedron":
        triple = np.einsum(
            "ei,ei->e",
            xyz[:, 1, :] - xyz[:, 0, :],
            np.cross(
                xyz[:, 2, :] - xyz[:, 0, :],
                xyz[:, 3, :] - xyz[:, 0, :],
            ),
        )
        measure = np.abs(triple) / 6.0
        tolerance = np.finfo(float).eps * length_scale**3 * 100.0
        mean_ratio = 12.0 * np.power(3.0 * measure, 2.0 / 3.0)
        mean_ratio = np.divide(
            mean_ratio,
            np.sum(edge_sq, axis=1),
            out=np.zeros_like(mean_ratio),
            where=np.sum(edge_sq, axis=1) > 0.0,
        )
    else:
        cross = np.cross(
            xyz[:, 1, :] - xyz[:, 0, :],
            xyz[:, 2, :] - xyz[:, 0, :],
        )
        measure = 0.5 * np.linalg.norm(cross, axis=1)
        tolerance = np.finfo(float).eps * length_scale**2 * 100.0
        mean_ratio = 4.0 * np.sqrt(3.0) * measure
        mean_ratio = np.divide(
            mean_ratio,
            np.sum(edge_sq, axis=1),
            out=np.zeros_like(mean_ratio),
            where=np.sum(edge_sq, axis=1) > 0.0,
        )

    valid = (
        np.isfinite(measure)
        & np.isfinite(mean_ratio)
        & np.isfinite(edge_ratio)
        & (measure > tolerance)
    )
    valid_quality = np.clip(mean_ratio[valid], 0.0, 1.0)
    degenerate = int(elements - np.count_nonzero(valid))
    if valid_quality.size == 0:
        return _empty_report(kind, nodes, elements)

    minimum = float(np.min(valid_quality))
    p05 = float(np.percentile(valid_quality, 5.0))
    mean = float(np.mean(valid_quality))
    maximum_edge_ratio = float(np.max(edge_ratio[valid]))
    solver_ready = degenerate == 0 and minimum > 1.0e-6
    if not solver_ready:
        assessment = "Rejected: collapsed or invalid elements"
    elif p05 < 0.05:
        assessment = "Poor: inspect and refine before production analysis"
    elif p05 < 0.15:
        assessment = "Marginal: perform a mesh-convergence study"
    else:
        assessment = "Acceptable initial mesh; convergence still required"
    report: MeshQualityReport = {
        "element_type": kind,
        "node_count": nodes,
        "element_count": elements,
        "valid_element_count": int(valid_quality.size),
        "degenerate_element_count": degenerate,
        "min_mean_ratio": minimum,
        "p05_mean_ratio": p05,
        "mean_mean_ratio": mean,
        "max_edge_ratio": maximum_edge_ratio,
        "solver_ready": bool(solver_ready),
        "assessment": assessment,
        "worst_element_indices": np.argsort(np.where(valid, mean_ratio, -np.inf), kind="stable")[:8].tolist(),
    }
    if kind == "triangle":
        report.update(_shell_element_metrics(mesh, points, elements))
        if report.get("min_quad_jacobian_ratio", 1.0) <= 0.0:
            report["solver_ready"] = False
            report["assessment"] = "Rejected: concave or folded quadrilateral shells"
    if kind == "tetrahedron":
        from pylcss.cae.solver_backends.mesh import tet10_connectivity
        from pylcss.cae.solver_backends.tet10_geometry import jacobian_ratio_bounds, valid_jacobians

        cells = tet10_connectivity(mesh)
        if cells is not None:
            if np.min(cells) < 0 or np.max(cells) >= nodes:
                raise ValueError("Tet10 midside connectivity references a missing node.")
            bounds = jacobian_ratio_bounds(points.T, cells.T)
            jac_valid = valid_jacobians(bounds)
            report["min_jacobian_ratio_bound"] = float(bounds.min())
            report["invalid_jacobian_count"] = int(np.count_nonzero(~jac_valid))
            report["worst_element_indices"] = np.argsort(bounds, kind="stable")[:8].tolist()
            report["valid_element_count"] = int(np.count_nonzero(valid & jac_valid))
            if not jac_valid.all():
                report["solver_ready"] = False
                report["assessment"] = "Rejected: could not verify a positive Jacobian throughout every Tet10"
    return report


def _shell_element_metrics(mesh: MeshLike, points: np.ndarray, triangles: int) -> dict[str, Any]:
    """Quad and triangle counts with the usual crash-mesh quad checks.

    Warpage is the largest angle between the two triangle normals of either
    diagonal split; the Jacobian ratio is the smallest over the largest corner
    determinant measured in the element plane, as pre-processors report them.
    """
    from pylcss.cae.solver_backends.mesh import shell_quad_triangles

    pairs = shell_quad_triangles(mesh)
    quads = int(pairs.shape[0])
    shells = triangles - quads
    metrics: dict[str, Any] = {
        "shell_quad_count": quads,
        "shell_triangle_count": shells - quads,
        "shell_element_count": shells,
        "shell_triangle_share": (shells - quads) / shells if shells else 0.0,
    }
    if not quads:
        return metrics
    t = np.asarray(mesh.t, dtype=int)
    first, second = t[:, pairs[:, 0]].T, t[:, pairs[:, 1]].T
    quad = np.column_stack([first, second[:, 2]])
    xyz = points[:3].T[quad]

    def normal(a: int, b: int, c: int) -> np.ndarray:
        n = np.cross(xyz[:, b] - xyz[:, a], xyz[:, c] - xyz[:, a])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def angle(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n1, n2), -1.0, 1.0)))

    warpage = np.maximum(angle(normal(0, 1, 2), normal(0, 2, 3)),
                         angle(normal(1, 2, 3), normal(1, 3, 0)))
    plane = np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1])
    plane /= np.maximum(np.linalg.norm(plane, axis=1, keepdims=True), 1e-300)
    determinants = np.empty((quads, 4))
    corner_angles = np.empty((quads, 4))
    for corner in range(4):
        e1 = xyz[:, (corner + 1) % 4] - xyz[:, corner]
        e2 = xyz[:, (corner + 3) % 4] - xyz[:, corner]
        determinants[:, corner] = np.einsum("ij,ij->i", plane, np.cross(e1, e2))
        cosine = np.einsum("ij,ij->i", e1, e2) / np.maximum(
            np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300)
        corner_angles[:, corner] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    largest = np.max(np.abs(determinants), axis=1)
    jacobian = np.divide(np.min(determinants, axis=1), largest,
                         out=np.zeros(quads), where=largest > 0.0)
    metrics.update({
        "max_quad_warpage_deg": float(np.max(warpage)),
        "min_quad_jacobian_ratio": float(np.min(jacobian)),
        "p05_quad_jacobian_ratio": float(np.percentile(jacobian, 5.0)),
        "min_quad_angle_deg": float(np.min(corner_angles)),
        "max_quad_angle_deg": float(np.max(corner_angles)),
    })
    return metrics


def attach_mesh_quality(mesh: MeshLike) -> MeshQualityReport:
    """Assess ``mesh`` and attach the serialisable report for downstream UI."""
    report = assess_mesh_quality(mesh)
    try:
        mesh.quality_report = report
        if report.get("invalid_jacobian_count") == 0:
            from pylcss.cae.solver_backends.mesh import tet10_connectivity
            from pylcss.cae.solver_backends.tet10_geometry import tet10_geometry_stamp

            cells = tet10_connectivity(mesh)
            mesh.tet10_jacobians_verified = tet10_geometry_stamp(
                np.asarray(mesh.p, dtype=float).T, cells.T
            )
    except Exception:
        pass
    return report
