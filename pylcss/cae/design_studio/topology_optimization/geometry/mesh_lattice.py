# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Struts that follow a volume mesh: tetrahedra made for the part, or the cells of a mesh file."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import Delaunay
from skimage.measure import marching_cubes

from ..manufacturing.lattice_families import normalize_family_key
from ..manufacturing.cell_geometry import STRUT_LENGTH_DENSITY
from ..manufacturing.strut_cells import struts_in_cell
from .strut_network import NetworkCells, StrutNetwork, merge_nodes, unique_members

MOST_STRUTS = 400_000
MESH_EDGES = "Mesh edges"

#: Corner pairs of the edges of each cell type
_CELL_EDGES = {
    "tetra": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "hexahedron": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)),
    "wedge": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "pyramid": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
}
#: Tetrahedra that fill each cell type
_TETRAHEDRA = {
    "tetra": ((0, 1, 2, 3),),
    "hexahedron": ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)),
    "wedge": ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
    "pyramid": ((0, 1, 2, 4), (0, 2, 3, 4)),
}
_CORNERS = {"tetra": 4, "hexahedron": 8, "wedge": 6, "pyramid": 5}
#: Position of the corners of a hexahedron in its cell
_HEXAHEDRON = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])


def _check_strut_count(count: int, advice: str) -> None:
    if count > MOST_STRUTS:
        raise ValueError(f"The lattice would have {count:,} struts. The most is {MOST_STRUTS:,}. {advice}")


# -- mesh files ----------------------------------------------------------------


def read_volume_mesh(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read the points of a mesh file and the corner nodes of its volume cells by type."""
    import meshio

    if not path.is_file():
        raise ValueError(f"The mesh file {str(path)!r} does not exist.")
    try:
        mesh = meshio.read(path)
    except Exception as exc:  # meshio raises many types for unreadable files
        raise ValueError(f"Could not read the mesh file {path.name}: {exc}") from exc
    cells: dict[str, list[np.ndarray]] = {}
    for block in mesh.cells:
        kind = block.type.rstrip("0123456789")  # "tetra10" lists the corners of its tetrahedron first
        if kind in _CORNERS:
            cells.setdefault(kind, []).append(np.asarray(block.data, dtype=np.int64)[:, :_CORNERS[kind]])
    if not cells:
        raise ValueError(f"{path.name} has no volume cells. Use a mesh of tetrahedra, hexahedra, wedges or pyramids.")
    return np.asarray(mesh.points, dtype=float), {kind: np.vstack(blocks) for kind, blocks in cells.items()}


def struts_in_hexahedra(points: np.ndarray, hexahedra: np.ndarray, cell: str) -> StrutNetwork:
    """Fit a strut cell into every hexahedron; struts meet at the shared faces."""
    unit = struts_in_cell(cell)
    _check_strut_count(len(unit) * len(hexahedra), "Use a coarser mesh.")
    local = unit.reshape((-1, 1, 3))
    weights = np.prod(np.where(_HEXAHEDRON, local, 1.0 - local), axis=2)
    nodes = np.einsum("nc,hcd->hnd", weights, points[hexahedra]).reshape((-1, 3))
    size = float(np.median(np.linalg.norm(points[hexahedra[:, 1]] - points[hexahedra[:, 0]], axis=1)))
    nodes, numbers = merge_nodes(nodes, 1e-4 * size)
    return StrutNetwork(nodes, unique_members(numbers.reshape((-1, 2)))).without_unused_nodes()


@lru_cache(maxsize=2)
def _file_network(path: Path, cell: str, modified: int) -> tuple[StrutNetwork, float]:
    """Return the struts of a mesh file and the volume of the elements that hold them."""
    points, cells = read_volume_mesh(path)
    if cell == MESH_EDGES:
        edges = np.vstack([block[:, _CELL_EDGES[kind]].reshape((-1, 2)) for kind, block in cells.items()])
        network = StrutNetwork(points, unique_members(edges)).without_unused_nodes()
        _check_strut_count(len(network.members), "Use a coarser mesh.")
    elif "hexahedron" in cells:
        cells = {"hexahedron": cells["hexahedron"]}
        network = struts_in_hexahedra(points, cells["hexahedron"], normalize_family_key(cell))
    else:
        raise ValueError(f"{path.name} has no hexahedra for the strut cells. Put the struts on the mesh edges.")
    corners = np.vstack([points[block[:, _TETRAHEDRA[kind]]].reshape((-1, 4, 3)) for kind, block in cells.items()])
    return network, float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 6.0)


def file_network(file: str, cell: str) -> tuple[StrutNetwork, float]:
    """Struts on the edges of a mesh file, or a strut ``cell`` in each of its hexahedra.

    The second value is the volume of these elements.
    """
    path = Path(file.strip())
    return _file_network(path, cell, path.stat().st_mtime_ns if path.exists() else 0)


def file_lattice_dimensions(design, density: float) -> tuple[float, float]:
    """Median length and smallest diameter of the struts on a mesh file."""
    network, volume = file_network(design.mesh_lattice_file, design.mesh_lattice_cell)
    lengths = network.lengths
    diameter = 2.0 * math.sqrt(density * volume / (math.pi * lengths.sum()))
    return float(np.median(lengths)), max(diameter, design.member_thickness_voxels)


# -- tetrahedra of the part ----------------------------------------------------


def _box_surface(lower, upper, spacing) -> tuple[np.ndarray, np.ndarray]:
    """Points on the faces of a box, and their outward normals."""
    points, normals = [], []
    for axis in range(3):
        lines = [np.linspace(lower[d], upper[d], max(2, round((upper[d] - lower[d]) / spacing) + 1)) for d in range(3)]
        for side, value in ((-1.0, lower[axis]), (1.0, upper[axis])):
            lines[axis] = np.array([value])
            face = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape((-1, 3))
            points.append(face)
            normals.append(np.tile(side * np.eye(3)[axis], (len(face), 1)))
    return np.vstack(points), np.vstack(normals)


def _part_surface(axes, envelope) -> tuple[np.ndarray, np.ndarray]:
    """Points on the surface of the part, and their outward normals."""
    spacing = tuple(float(axis[1] - axis[0]) for axis in axes)
    points, _, normals, _ = marching_cubes(envelope, 0.0, spacing=spacing, gradient_direction="ascent")
    return points + [axis[0] for axis in axes], normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]


@njit(cache=True)
def _accept_apart(points, order, bins, shape, distance):
    """Take the points in this order, but none that is closer than ``distance`` to a taken one."""
    taken = np.full(shape, -1)
    keep = np.zeros(len(points), dtype=np.bool_)
    for index in order:
        i, j, k = bins[index]
        free = True
        for a in range(max(i - 2, 0), min(i + 3, shape[0])):
            for b in range(max(j - 2, 0), min(j + 3, shape[1])):
                for c in range(max(k - 2, 0), min(k + 3, shape[2])):
                    other = taken[a, b, c]
                    if other >= 0 and np.sum((points[other] - points[index]) ** 2) < distance * distance:
                        free = False
        if free:
            taken[i, j, k] = index
            keep[index] = True
    return keep


def _spread(points: np.ndarray, distance: float, seed: int) -> np.ndarray:
    """Choose points that are at least ``distance`` apart and leave no larger gaps (Poisson disk)."""
    # A bin is so small that it holds at most one chosen point.
    bins = ((points - points.min(axis=0)) / (distance / math.sqrt(3.0))).astype(np.int64)
    order = np.random.default_rng(seed).permutation(len(points))
    return _accept_apart(points, order, bins, tuple(int(count) for count in bins.max(axis=0) + 1), distance)


def tetrahedral_network(lower, upper, cell: float, axes, envelope, *, inset: float, seed: int = 42) -> StrutNetwork:
    """Struts on the edges of a tetrahedral mesh of the part.

    Inside, the nodes form a body-centered cubic grid. On the surface they are 0.85 cells apart and
    lie ``inset`` below it, so that the struts there touch the surface from inside. ``envelope`` is
    the distance to the surface of the part on the grid ``axes``, or ``None`` for the whole box.
    """
    counts = np.floor((upper - lower) / cell).astype(int) + 2
    # Two nodes per cube with seven struts each
    _check_strut_count(14 * int(np.prod(counts)), "Use larger cells.")
    if envelope is None:
        surface, normals = _box_surface(lower, upper, 0.5 * cell)

        def depth(points):
            return np.min(np.minimum(points - lower, upper - points), axis=1)
    else:
        surface, normals = _part_surface(axes, envelope)
        depth = RegularGridInterpolator(axes, envelope, bounds_error=False, fill_value=None)

    lines = [lower[d] + cell * np.arange(-1, counts[d] + 1) for d in range(3)]
    corners = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape((-1, 3))
    grid = np.vstack((corners, corners + 0.5 * cell))
    keep = _spread(surface, 0.85 * cell, seed)
    points = np.vstack((grid[depth(grid) >= 0.45 * cell], surface[keep] - inset * normals[keep]))
    if len(points) < 5:
        raise ValueError("The part is too small for a mesh lattice with cells of this size.")

    tetrahedra = Delaunay(points).simplices
    corners = points[tetrahedra]
    sides = corners[:, [1, 2, 3, 2, 3, 3]] - corners[:, [0, 0, 0, 1, 1, 2]]
    volume = np.abs(np.einsum("ij,ij->i", sides[:, 0], np.cross(sides[:, 1], sides[:, 2]))) / 6.0
    edge = np.sqrt(np.mean(np.sum(sides**2, axis=2), axis=1))
    # 1 for a regular tetrahedron, and near 0 for four nodes in one plane
    quality = 6.0 * math.sqrt(2.0) * volume / np.maximum(edge**3, 1e-30)
    tetrahedra = tetrahedra[(depth(corners.mean(axis=1)) > 0.0) & (quality > 0.08)]
    if not len(tetrahedra):
        raise ValueError("The part is too small for a mesh lattice with cells of this size.")
    members = unique_members(tetrahedra[:, _CELL_EDGES["tetra"]])
    members = members[depth(points[members].mean(axis=1)) > -0.25 * cell]
    return StrutNetwork(points, members).without_unused_nodes()


class MeshCells(NetworkCells):
    """Struts on a mesh file, or on tetrahedra that are made for the part."""

    def build_network(self):
        design, grid = self.design, self.grid
        if design.mesh_lattice_file.strip():
            network, _ = file_network(design.mesh_lattice_file, design.mesh_lattice_cell)
            margin = 0.05 * (grid.upper - grid.lower)
            near = np.all((network.nodes >= grid.lower - margin) & (network.nodes <= grid.upper + margin), axis=1)
            if not near.any():
                raise ValueError("The lattice mesh lies outside the part. Use the same position and units.")
        else:
            size = design.cell_size_voxels
            density = design.target_relative_density or design.grading_max_density
            radius = max(size * math.sqrt(density / (math.pi * STRUT_LENGTH_DENSITY["mesh"])),
                         0.5 * design.member_thickness_voxels)
            network = tetrahedral_network(grid.lower, grid.upper, size, grid.axes, self.depth, inset=radius)
        self.report["mesh_lattice_struts"] = len(network.members)
        self.report["mesh_lattice_mean_strut_length_mm"] = float(network.lengths.mean())
        return network


__all__ = ["MESH_EDGES", "MeshCells", "file_lattice_dimensions", "file_network", "read_volume_mesh", "struts_in_hexahedra", "tetrahedral_network"]
