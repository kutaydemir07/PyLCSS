# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Map CAD selections without turning their bounding boxes into volumes."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..models.study import BoundaryMesh
from .geometry_mapping import _bbox_tuple, _entry_bboxes, _fraction_box


def selection_regions(entry: dict, bounds: tuple[np.ndarray, np.ndarray], *, exact_boxes: bool = True) -> list:
    """Return exact axis-aligned boxes or tessellated selected boundaries.

    A box is exact only for a rectangular axis-aligned face, straight
    axis-aligned edge, or vertex. Trimmed, curved and angled selections use
    their geometry. Bounding-box metadata alone cannot describe those shapes.
    """
    mins, maxs = (np.asarray(value, dtype=float)[:3] for value in bounds)
    span = np.maximum(maxs - mins, 1e-12)
    tolerance = float(np.max(span)) * 1e-7

    def validate_bounds(bbox: tuple) -> None:
        lower, upper = np.asarray(bbox[::2]), np.asarray(bbox[1::2])
        if not np.all(np.isfinite(bbox)) or np.any(lower > upper):
            raise ValueError("Selected boundary has invalid bounds.")
        if np.any(lower < mins - tolerance) or np.any(upper > maxs + tolerance):
            raise ValueError("Selected boundary lies outside the design domain.")

    geometries = [geometry for geometry in entry.get("geometries") or [] if geometry is not None]
    if not geometries and entry.get("geometry") is not None:
        geometries = [entry["geometry"]]
    if not geometries:
        boxes = list(dict.fromkeys(_entry_bboxes(entry)))
        for box in boxes:
            validate_bounds(box)
        if any(all(box[i + 1] - box[i] > 1e-9 for i in (0, 2, 4)) for box in boxes):
            raise ValueError("A curved or angled selection needs its CAD geometry; its bounding box is a volume.")
        return [_fraction_box(box, bounds) for box in boxes]

    regions = []
    for geometry in geometries:
        try:
            bbox = _bbox_tuple(geometry.BoundingBox())
            kind = geometry.ShapeType()
        except AttributeError as exc:
            raise ValueError("Selected boundary needs a CAD face, edge or vertex.") from exc
        if bbox is None:
            raise ValueError("Selected boundary has no valid CAD bounds.")
        extents = np.asarray([bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4]])
        dimension = int(np.count_nonzero(extents > tolerance))
        exact = kind == "Vertex"
        if kind == "Edge" and dimension == 1:
            exact = np.isclose(float(geometry.Length()), float(np.max(extents)), rtol=1e-7)
        if kind == "Face" and dimension == 2:
            area = float(np.prod(extents[extents > tolerance]))
            exact = np.isclose(float(geometry.Area()), area, rtol=1e-7)
        if exact and exact_boxes:
            validate_bounds(bbox)
            regions.append(_fraction_box(bbox, bounds))
            continue

        chord_tolerance = max(float(np.max(span)) * 1e-4, 1e-6)
        if kind == "Face":
            vertices, cells = geometry.tessellate(chord_tolerance)
        elif kind == "Edge":
            vertices, _ = geometry.sample(chord_tolerance)
            cells = [(i, i + 1) for i in range(len(vertices) - 1)]
        else:
            raise ValueError(f"Select a CAD face, edge or vertex, rather than {kind!r}.")
        points = np.asarray([vertex.toTuple() for vertex in vertices], dtype=float)
        cells = np.asarray(cells, dtype=np.int64)
        if not len(points) or not len(cells):
            raise ValueError("Selected CAD boundary could not be sampled.")
        if np.any(points < mins - tolerance) or np.any(points > maxs + tolerance):
            raise ValueError("Selected boundary lies outside the design domain.")
        physical_cells = points[cells]
        if cells.shape[1] == 3:
            area_vectors = 0.5 * np.cross(
                physical_cells[:, 1] - physical_cells[:, 0],
                physical_cells[:, 2] - physical_cells[:, 0],
            )
            measures = np.linalg.norm(area_vectors, axis=1)
        else:
            area_vectors = None
            measures = np.linalg.norm(physical_cells[:, 1] - physical_cells[:, 0], axis=1)
        valid = measures > 1e-15
        if not np.any(valid):
            raise ValueError("Selected CAD boundary has zero measure.")
        regions.append((
            BoundaryMesh(vertices=np.clip((points - mins) / span, 0.0, 1.0), cells=cells[valid]),
            measures[valid],
            area_vectors[valid] if area_vectors is not None else None,
        ))
    return regions


def region_measure(region: tuple, bounds: tuple[np.ndarray, np.ndarray]) -> float:
    if isinstance(region[0], BoundaryMesh):
        return float(np.sum(region[1]))
    span = np.asarray(bounds[1])[:3] - np.asarray(bounds[0])[:3]
    extents = (np.asarray(region[1::2]) - np.asarray(region[::2])) * span
    return float(np.prod(extents[extents > 1e-9]))


def boundary_with_force(region: tuple, vector: Any = None, pressure: float | None = None) -> BoundaryMesh:
    boundary, measures, area_vectors = region
    if pressure is not None:
        if area_vectors is None:
            raise ValueError("Pressure requires a selected CAD face.")
        # Positive pressure follows the structural/CalculiX convention: inward
        # compression pushing into the solid (opposite outward face normals).
        boundary.cell_forces = -float(pressure) * area_vectors
    else:
        boundary.cell_forces = measures[:, None] / float(np.sum(measures)) * np.asarray(vector, dtype=float)
    return boundary


def _subdivided(boundary: BoundaryMesh, span: np.ndarray, target: float) -> BoundaryMesh:
    """Split every triangle into n x n similar ones with edges of about *target*."""
    vertices_out, cells_out = [], []
    count = 0
    for cell in np.asarray(boundary.cells, dtype=int):
        a, b, c = boundary.vertices[cell]
        longest = max(np.linalg.norm((b - a) * span), np.linalg.norm((c - a) * span),
                      np.linalg.norm((c - b) * span))
        n = max(1, int(np.ceil(longest / target)))
        index = {}
        for i in range(n + 1):
            for j in range(n + 1 - i):
                index[i, j] = count + len(index)
                vertices_out.append(a + (i / n) * (b - a) + (j / n) * (c - a))
        for i in range(n):
            for j in range(n - i):
                cells_out.append((index[i, j], index[i + 1, j], index[i, j + 1]))
                if i + j < n - 1:
                    cells_out.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
        count += len(index)
    return BoundaryMesh(vertices=np.clip(np.asarray(vertices_out), 0.0, 1.0), cells=np.asarray(cells_out))


def boundaries_with_moment(
    regions: list[tuple], moment: Any, bounds: tuple[np.ndarray, np.ndarray],
) -> list[BoundaryMesh]:
    """Distribute a moment (N mm) over the selected faces with zero net force.

    The same law as the CalculiX deck: an area-weighted linear traction
    ``f_c = A_c (omega x r_c)`` about the area centroid, with ``J omega = M``
    for the area inertia tensor ``J`` of the selection. The net force is zero
    and the net moment is ``M`` exactly, without stiffening the face. The
    faces are subdivided first: a CAD tessellation can be two triangles, too
    few to carry a linear traction.
    """
    vector = np.asarray(moment, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("Moment needs three finite components.")
    if float(np.linalg.norm(vector)) <= 1e-12:
        raise ValueError("Moment magnitude is zero.")
    if not regions or any(not isinstance(r[0], BoundaryMesh) or r[2] is None for r in regions):
        raise ValueError("A moment requires selected CAD face geometry.")
    mins, maxs = (np.asarray(value, dtype=float)[:3] for value in bounds)
    span = np.maximum(maxs - mins, 1e-12)
    corners = np.concatenate([r[0].vertices for r in regions]) * span + mins
    target = float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))) / 16.0
    boundaries, centroids, areas = [], [], []
    for region in regions:
        boundary = _subdivided(region[0], span, max(target, 1e-9))
        physical = boundary.vertices[boundary.cells] * span + mins
        area = 0.5 * np.linalg.norm(np.cross(physical[:, 1] - physical[:, 0],
                                             physical[:, 2] - physical[:, 0]), axis=1)
        keep = area > 1e-15
        boundary.cells = boundary.cells[keep]
        boundaries.append(boundary)
        centroids.append(physical[keep].mean(axis=1))
        areas.append(area[keep])
    points, weights = np.concatenate(centroids), np.concatenate(areas)
    centre = (weights[:, None] * points).sum(axis=0) / float(weights.sum())
    r = points - centre
    inertia = (np.eye(3) * float(np.sum(weights * np.einsum("ij,ij->i", r, r)))
               - (r * weights[:, None]).T @ r)
    eigenvalues = np.linalg.eigvalsh(inertia)
    if float(eigenvalues.max()) <= 1e-16 or float(eigenvalues.min()) <= 1e-10 * float(eigenvalues.max()):
        raise ValueError("The moment's faces are degenerate; select a planar or cylindrical face.")
    omega = np.linalg.solve(inertia, vector)
    forces = weights[:, None] * np.cross(omega[None, :], r)
    offset = 0
    for boundary in boundaries:
        count = len(boundary.cells)
        boundary.cell_forces = forces[offset:offset + count].copy()
        offset += count
    return boundaries


def boundaries_with_bearing_load(regions: list[tuple], vector: Any) -> list[BoundaryMesh]:
    """Apply radial cosine compressive bearing traction ``p(theta) = p_max cos(theta) n_in``.

    Matches the CalculiX and sparse-direct bearing convention: only triangles
    with a positive inward normal component along ``vector`` carry load
    (zero tension on the unloaded back half), evaluated jointly across all
    faces of the selection (e.g. a split cylindrical bore).
    """
    force = np.asarray(vector, dtype=float)
    if force.shape != (3,) or not np.all(np.isfinite(force)):
        raise ValueError("Bearing load needs three finite force components.")
    force_mag = float(np.linalg.norm(force))
    if force_mag <= 1e-12:
        raise ValueError("Bearing load force vector magnitude is zero.")
    force_hat = force / force_mag

    if not regions:
        raise ValueError("Bearing load requires a selected CAD face.")
    area_blocks: list[np.ndarray] = []
    boundaries: list[BoundaryMesh] = []
    for region in regions:
        if not isinstance(region[0], BoundaryMesh) or region[2] is None:
            raise ValueError("Bearing load requires selected CAD face geometry.")
        boundaries.append(region[0])
        area_blocks.append(np.asarray(region[2], dtype=float))

    all_area_vectors = np.concatenate(area_blocks, axis=0)
    inward_vectors = -all_area_vectors
    areas = np.linalg.norm(inward_vectors, axis=1)
    normals_in = np.divide(inward_vectors, np.maximum(areas[:, None], 1e-30))
    cos_theta = np.maximum(normals_in @ force_hat, 0.0)
    cos_theta = np.where(cos_theta > 1e-6, cos_theta, 0.0)
    traction_vec = cos_theta[:, None] * inward_vectors
    total_area = float(np.sum(areas))
    proj_total = float(np.sum(traction_vec @ force_hat))
    if proj_total <= max(1e-16, 1e-4 * total_area):
        raise ValueError(
            "Bearing load force vector has no compressive component against "
            "the selected boundary face(s). Reverse the force direction or "
            "select the loaded bore surface."
        )
    cell_forces = traction_vec * (force_mag / proj_total)

    weights = cos_theta * areas
    active = np.flatnonzero(weights > 1e-14 * max(float(weights.max()), 1e-30))
    residual_perp = cell_forces.sum(axis=0) - force
    if active.size and float(np.linalg.norm(residual_perp)) > 1e-14 * force_mag:
        total_w = float(weights[active].sum())
        if abs(total_w) > 1e-16:
            cell_forces[active] -= residual_perp[None, :] * (weights[active, None] / total_w)
    cell_forces[np.abs(cell_forces) < 1e-14 * force_mag] = 0.0

    offset = 0
    for boundary, block in zip(boundaries, area_blocks):
        count = len(block)
        boundary.cell_forces = cell_forces[offset : offset + count].copy()
        offset += count
    return boundaries

