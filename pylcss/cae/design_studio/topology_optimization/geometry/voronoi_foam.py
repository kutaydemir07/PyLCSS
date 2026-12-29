# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Foam of struts on the edges of a 3D Voronoi tessellation."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, Voronoi

from .strut_network import NetworkCells, StrutNetwork, merge_nodes, unique_members

#: More cells than this take minutes.
MOST_CELLS = 20_000
#: Steps that move each seed to the centroid of its cell, which makes the cells more even.
RELAXATION_STEPS = 2
#: How far the foam reaches beyond the part, in cells
CELLS_OUTSIDE = 1.5
#: Struts below this share of the cell size become one node.
SHORTEST_STRUT = 0.02


def cell_centroid(corners: np.ndarray) -> np.ndarray:
    """Centroid of the volume of a convex cell."""
    apex = corners.mean(axis=0)
    triangles = corners[ConvexHull(corners).simplices]
    sides = triangles - apex
    volumes = np.abs(np.einsum("ij,ij->i", sides[:, 0], np.cross(sides[:, 1], sides[:, 2])))
    return volumes @ (triangles.sum(axis=1) + apex) / (4.0 * volumes.sum())


def cell_edges(diagram: Voronoi, first: int, count: int) -> np.ndarray:
    """Edges of the cells that belong to the seeds ``first`` to ``first + count``."""
    edges = []
    for pair, corners in zip(diagram.ridge_points, diagram.ridge_vertices):
        if -1 not in corners and np.any((pair >= first) & (pair < first + count)):
            edges.extend(zip(corners, corners[1:] + corners[:1]))
    return unique_members(np.array(edges))


def voronoi_network(lower: np.ndarray, upper: np.ndarray, size: float, *, seed: int) -> StrutNetwork:
    """Struts of a foam whose cells have a mean volume of ``size`` cubed.

    The foam reaches beyond the box and is cut at the surface of the part, as all other cells are. A
    foam that ends at the box would have fewer and thicker struts near its faces than inside.
    """
    low, high = lower - CELLS_OUTSIDE * size, upper + CELLS_OUTSIDE * size
    cells = round(float(np.prod(high - low)) / size**3)
    if cells > MOST_CELLS:
        raise ValueError(f"A foam of {cells:,} cells is too large. The most is {MOST_CELLS:,}. Use larger cells.")
    seeds = low + np.random.default_rng(seed).random((cells, 3)) * (high - low)

    def tessellation() -> Voronoi:
        # Mirrored seeds close the outer cells.
        layers = [seeds]
        for axis in range(3):
            for face in (low[axis], high[axis]):
                mirrored = seeds[np.abs(seeds[:, axis] - face) < 3.0 * size]
                mirrored[:, axis] = 2.0 * face - mirrored[:, axis]
                layers.append(mirrored)
        return Voronoi(np.vstack(layers))

    for _ in range(RELAXATION_STEPS):
        diagram = tessellation()
        corners = (diagram.vertices[diagram.regions[diagram.point_region[index]]] for index in range(cells))
        seeds = np.clip([cell_centroid(points) for points in corners], low, high)
    diagram = tessellation()
    nodes, members = diagram.vertices, cell_edges(diagram, 0, cells)
    # A strut whose middle line passes the box this closely can still reach into it.
    reach = 0.5 * size
    ends = nodes[members]
    members = members[np.all((ends.max(axis=1) > lower - reach) & (ends.min(axis=1) < upper + reach), axis=1)]
    network = StrutNetwork(nodes, members).without_unused_nodes()
    nodes, numbers = merge_nodes(network.nodes, SHORTEST_STRUT * size)
    return StrutNetwork(nodes, unique_members(numbers[network.members])).without_unused_nodes()


class VoronoiCells(NetworkCells):
    """Foam cut out of the part. The mean volume of its cells is the cell size cubed."""

    def build_network(self):
        return voronoi_network(self.grid.lower, self.grid.upper, self.design.cell_size_voxels,
                               seed=self.design.voronoi_seed)


__all__ = ["RELAXATION_STEPS", "VoronoiCells", "cell_centroid", "cell_edges", "voronoi_network"]
