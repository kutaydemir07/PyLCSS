# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Bolt pretension: the shank is cut across its middle, and a force pulls the two halves together.

The nodes of the cut get a twin for the elements on one side of it. The twins move with the nodes
except along the axis of the bolt, where all of them are apart by the same distance. This distance
is a degree of freedom: a force on it tightens the bolt, and holding it locks the bolt at its length.

``*PRE-TENSION SECTION`` does the same for a cross-section that is already a surface of the mesh, but
gives new nodes only to the elements with a face on it, which tears a cut through tetrahedra.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.element_faces import ElementFaces, face_quadrature, selected_faces


@dataclass(frozen=True)
class ShankCut:
    """A cut across a bolt; nodes and elements count from 0 within the part."""

    axis: np.ndarray
    nodes: np.ndarray
    elements: np.ndarray  # The elements on the side of the cut that *axis* points to.


def surface_axis(normals: np.ndarray) -> np.ndarray:
    """The axis of a cylinder or prism from the area vectors of its side faces."""
    values, vectors = np.linalg.eigh(np.einsum("ni,nj->ij", normals, normals))
    # Along the axis the side faces have no area. A flat face has a second such direction.
    if not values[1] > 0.05 * values[2] or values[0] > 0.05 * values[1]:
        raise ValueError("these faces are not the side of a cylinder or prism")
    axis = vectors[:, 0]
    return axis if axis[np.argmax(np.abs(axis))] > 0.0 else -axis


def cut_shanks(
    mesh: Any, blocks: Sequence[tuple[str, np.ndarray]], nodes: Any, geometries: Any, label: str,
) -> list[ShankCut]:
    """Cut every bolt with selected side faces in the middle of these faces."""
    points = np.asarray(mesh.p, dtype=float).T
    groups = selected_faces(mesh, nodes, geometries)
    if not groups:
        raise SolverBackendError(f"{label}: select the cylindrical face of the bolt shank.")
    # The faces of one bolt share nodes, those of two bolts do not.
    links = np.concatenate([np.stack((np.repeat(group.nodes[:, 0], group.nodes.shape[1]), group.nodes.ravel()))
                            for group in groups], axis=1)
    bolt = connected_components(
        coo_matrix((np.ones(links.shape[1]), links), shape=(len(points), len(points))), directed=False)[1]
    cuts = []
    for number in np.unique(bolt[links[0]]):
        own = []
        for group in groups:
            keep = bolt[group.nodes[:, 0]] == number
            if keep.any():
                own.append(ElementFaces(group.nodes[keep], group.elements[keep], group.faces[keep], group.inside[keep]))
        cuts.append(_cut_shank(points, blocks, own, label))
    return cuts


def _cut_shank(
    points: np.ndarray, blocks: Sequence[tuple[str, np.ndarray]], groups: Sequence[ElementFaces], label: str,
) -> ShankCut:
    normals, centres = _area_vectors(points, groups)
    try:
        axis = surface_axis(normals)
    except ValueError as exc:
        raise SolverBackendError(f"{label}: {exc}. Select the cylindrical face of the bolt shank.") from None
    areas = np.linalg.norm(normals, axis=1)
    middle = np.average(centres, axis=0, weights=areas)
    if np.einsum("ni,ni->", normals, centres - middle) < 0.0:
        raise SolverBackendError(f"{label}: this is the wall of a hole. Select the cylindrical face of the bolt shank.")
    surface = np.unique(np.concatenate([group.nodes.ravel() for group in groups]))
    along = points @ axis
    height = 0.5 * (along[surface].min() + along[surface].max())
    return _cut(points, blocks, surface, along - height, axis, label)


def _area_vectors(points: np.ndarray, groups: Sequence[ElementFaces]) -> tuple[np.ndarray, np.ndarray]:
    """Outward area vector and centre of every face."""
    vectors, centres = [], []
    for group in groups:
        xyz = points[group.nodes]
        vector, centre = face_quadrature(xyz)[1].sum(axis=1), xyz[:, :group.corner_count].mean(axis=1)
        inwards = np.einsum("ni,ni->n", vector, group.inside - centre) > 0.0
        vectors.append(np.where(inwards[:, None], -vector, vector))
        centres.append(centre)
    return np.concatenate(vectors), np.concatenate(centres)


def _cut(
    points: np.ndarray, blocks: Sequence[tuple[str, np.ndarray]], surface: np.ndarray, height: np.ndarray,
    axis: np.ndarray, label: str,
) -> ShankCut:
    """*height* is the distance of every node from the plane of the cut."""
    tolerance = 1e-6 * float(np.ptp(height[surface]))
    crossing = [(height[cells].min(axis=1) <= tolerance) & (height[cells].max(axis=1) >= -tolerance)
                for _type, cells in blocks]
    # The elements in the plane that hang together with the selected faces: other bolts and the
    # plates around them may lie in the same plane.
    reached = np.zeros(len(points), dtype=bool)
    reached[surface] = True
    while True:
        before = np.count_nonzero(reached)
        for (_type, cells), crosses in zip(blocks, crossing):
            rows = cells[crosses]
            reached[rows[reached[rows].any(axis=1)]] = True
        if np.count_nonzero(reached) == before:
            break
    in_plane = np.zeros(len(points), dtype=bool)
    for (_type, cells), crosses in zip(blocks, crossing):
        rows = cells[crosses]
        in_plane[rows[reached[rows].any(axis=1)]] = True
    above, below = np.zeros((2, len(points)), dtype=bool)
    upper, first = [], 0
    for _type, cells in blocks:
        near = in_plane[cells].any(axis=1)
        up = height[cells].mean(axis=1) > 0.0
        above[cells[near & up]] = True
        below[cells[near & ~up]] = True
        upper.append(first + np.flatnonzero(near & up))
        first += len(cells)
    nodes = np.flatnonzero(above & below)
    if not nodes.size:
        raise SolverBackendError(f"{label}: the shank is shorter than two elements. Use a smaller element size there.")
    return ShankCut(axis, nodes, np.concatenate(upper))


def pretension_cards(
    cut: ShankCut, *, points: np.ndarray, node_start: int, first_twin: int, gap_node: int,
) -> list[str]:
    """The twins of the cut nodes, numbered from *first_twin*, and the equations that join them.

    The first direction of *gap_node* is the distance of the halves. It is negative in a tightened bolt.
    """
    numbers = cut.nodes + node_start + 1
    twins = first_twin + np.arange(len(numbers))
    lines = ["*NODE, NSET=NALL"]
    lines.extend(f"{twin}, {x:.12g}, {y:.12g}, {z:.12g}" for twin, (x, y, z) in zip(twins, points[cut.nodes].tolist()))
    lines.extend(["*NODE", f"{gap_node}, 0, 0, 0", "*EQUATION"])
    for number, twin in zip(numbers, twins):
        for direction, slope in enumerate(cut.axis, start=1):
            terms = [f"{twin}, {direction}, 1", f"{number}, {direction}, -1"]
            if abs(slope) > 1e-9:
                terms.append(f"{gap_node}, 1, {-slope:.12g}")
            lines.extend([str(len(terms)), ", ".join(terms)])
        lines.extend(["2", f"{twin}, 11, 1, {number}, 11, -1"])  # The temperature is continuous.
    return lines


def pretension_step_load(
    node_id: int, *, force: float = 0.0, lock_fixed: bool = False, amplitude: str | None = None,
) -> list[str]:
    """The cards that tighten a bolt with *force*, or that lock it at the length it has."""
    if lock_fixed:
        return ["*BOUNDARY, FIXED", f"{node_id}, 1, 1"]
    return [f"*CLOAD{f', AMPLITUDE={amplitude}' if amplitude else ''}", f"{node_id}, 1, {-force:.12g}"]


__all__ = ["ShankCut", "cut_shanks", "pretension_cards", "pretension_step_load", "surface_axis"]
