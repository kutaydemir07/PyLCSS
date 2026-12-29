# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Irregular networks of round struts: Voronoi foams and mesh lattices."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .cell_field import CellField


@dataclass(frozen=True)
class StrutNetwork:
    """Nodes in mm, and the two node numbers of each strut."""

    nodes: np.ndarray
    members: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]], axis=1)

    def without_unused_nodes(self) -> StrutNetwork:
        used, members = np.unique(self.members, return_inverse=True)
        return StrutNetwork(self.nodes[used], members.reshape((-1, 2)))


def merge_nodes(nodes: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge nodes closer than ``tolerance``. Return the merged nodes and the new number of each node."""
    pairs = cKDTree(nodes).query_pairs(float(tolerance), output_type="ndarray")
    if not len(pairs):
        return nodes, np.arange(len(nodes))
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(nodes),) * 2)
    numbers = connected_components(graph, directed=False)[1]
    counts = np.bincount(numbers)
    return np.column_stack([np.bincount(numbers, weights=nodes[:, d]) / counts for d in range(3)]), numbers


def unique_members(members: np.ndarray) -> np.ndarray:
    """Every strut once, without struts from a node to itself."""
    members = np.sort(np.asarray(members, dtype=np.int64).reshape((-1, 2)), axis=1)
    return np.unique(members[members[:, 0] != members[:, 1]], axis=0)


@njit(cache=True, parallel=True, nogil=True)
def _nearest_strut(x, y, z, starts, ends, band, out):
    """Squared distance to the nearest strut where it is at most ``band``; slabs of x run in parallel."""
    for i in prange(len(x)):
        for e in range(len(starts)):
            ax, ay, az = starts[e]
            vx, vy, vz = ends[e, 0] - ax, ends[e, 1] - ay, ends[e, 2] - az
            if x[i] < min(ax, ends[e, 0]) - band or x[i] > max(ax, ends[e, 0]) + band:
                continue
            inverse = 1.0 / (vx * vx + vy * vy + vz * vz)
            j0 = np.searchsorted(y, min(ay, ends[e, 1]) - band)
            j1 = np.searchsorted(y, max(ay, ends[e, 1]) + band, side="right")
            k0 = np.searchsorted(z, min(az, ends[e, 2]) - band)
            k1 = np.searchsorted(z, max(az, ends[e, 2]) + band, side="right")
            dx = x[i] - ax
            for j in range(j0, j1):
                dy = y[j] - ay
                for k in range(k0, k1):
                    dz = z[k] - az
                    t = min(max((dx * vx + dy * vy + dz * vz) * inverse, 0.0), 1.0)
                    square = (dx - t * vx) ** 2 + (dy - t * vy) ** 2 + (dz - t * vz) ** 2
                    if square < out[i, j, k]:
                        out[i, j, k] = square


def strut_network_distance(axes, network: StrutNetwork, band: float) -> np.ndarray:
    """Distance to the nearest strut centerline where it is at most ``band``, and infinity elsewhere."""
    result = np.full(tuple(len(axis) for axis in axes), np.inf, dtype=np.float32)
    ends = network.nodes[network.members]
    ends = ends[network.lengths > 1e-9]
    _nearest_strut(*(np.asarray(axis, dtype=float) for axis in axes), ends[:, 0], ends[:, 1], float(band), result)
    result[result > band * band] = np.inf
    return np.sqrt(result, out=result)


class NetworkCells(CellField):
    """Cells of an irregular network. ``values`` ends a short way outside the struts."""

    def __init__(self, design, grid, depth=None):
        super().__init__(design, grid, depth)
        self.network = self.build_network()
        self._band, self._values = 0.0, None

    def build_network(self) -> StrutNetwork:
        raise NotImplementedError

    @property
    def values(self) -> np.ndarray:
        return self._values

    def _reach(self, band: float) -> np.ndarray:
        if band > self._band:
            self._values, self._band = strut_network_distance(self.grid.axes, self.network, band), band
        return self._values

    def half_thickness(self, density):
        """Strut radius. It is read from the distances of the samples inside the part, so that the
        overlap at the nodes and the cut at the part count as they are built.
        """
        smallest = 0.5 * self.design.member_thickness_voxels
        margin = self.design.smooth_blend_radius_mm + 2.0 * float(self.grid.spacing.max())
        if density is None:
            self._reach(smallest + margin)
            return np.float32(smallest)
        highest = float(np.clip(np.max(density), 1e-6, 0.95))
        # Struts that do not overlap have this radius. The overlap at the nodes makes it larger.
        volume = float(np.prod(np.maximum(np.ptp(self.network.nodes, axis=0), self.grid.upper - self.grid.lower)))
        band = max(2.5 * math.sqrt(highest * volume / (math.pi * float(self.network.lengths.sum()))), smallest) + margin
        while True:
            distance = self._reach(band)
            samples = np.sort(distance if self.depth is None else distance[self.depth > 0.0], axis=None)
            if not samples.size:
                raise ValueError("The struts have no samples inside the part. Use a finer resolution.")
            finite = int(np.searchsorted(samples, np.inf))
            if finite > highest * samples.size:
                break
            band *= 2.0
        shares = np.linspace(0.0, 1.0, 513)[1:-1]
        radii = samples[np.minimum((shares * samples.size).astype(int), finite - 1)]
        return np.maximum(np.interp(density, shares, radii), smallest).astype(np.float32)

    def beams(self, radius) -> dict[str, np.ndarray]:
        """Centerlines and radii for a beam model."""
        nodes, members = self.network.nodes, self.network.members
        if np.ndim(radius):
            field = RegularGridInterpolator(self.grid.axes, np.asarray(radius, dtype=float), bounds_error=False,
                                            fill_value=None)
            radii = field(0.5 * (nodes[members[:, 0]] + nodes[members[:, 1]]))
        else:
            radii = np.full(len(members), float(radius))
        return {"nodes": nodes, "beams": members, "radius_mm": np.maximum(radii, 1e-6)}


__all__ = ["NetworkCells", "StrutNetwork", "merge_nodes", "strut_network_distance", "unique_members"]
