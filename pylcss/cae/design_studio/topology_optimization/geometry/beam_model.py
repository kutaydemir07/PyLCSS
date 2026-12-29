# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Beams along the struts of a lattice infill, cut at the surface of the part."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..manufacturing.strut_cells import strut_edges
from .cell_coordinates import cell_layout
from .delivered_infill import DeliveredInfill
from .lattice_cells import StrutCells
from .strut_network import merge_nodes

MOST_CELLS = 400_000
#: A loose piece with less than this share of the length of the largest one is left out. It would make
#: a static analysis singular.
LOOSE_SHARE = 0.01
#: Points of a circular section, with equal shares of its area
_RINGS, _ANGLES = np.sqrt((np.arange(4) + 0.5) / 4), 2.0 * np.pi * np.arange(16) / 16


@dataclass(frozen=True)
class BeamModel:
    """Quadratic beams: end nodes, a middle node per beam, and one radius per beam, in mm."""

    nodes: np.ndarray
    members: np.ndarray
    middles: np.ndarray
    radii: np.ndarray
    #: Nodes on the surface of the part
    surface_nodes: np.ndarray
    #: Loose pieces that were left out, and their share of the length
    loose_pieces: int = 0
    loose_share: float = 0.0

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]], axis=1)

    def select(self, chosen: np.ndarray) -> BeamModel:
        return replace(self, members=self.members[chosen], middles=self.middles[chosen], radii=self.radii[chosen])


def _repeating_struts(infill: DeliveredInfill) -> BeamModel:
    """Struts of all cells that touch the part. Curved cells give curved beams."""
    design = infill.design
    layout = cell_layout(design, infill.lower, infill.upper)
    grid = infill.grid(4.0)
    depth = infill.part.on_grid(grid.axes)
    near = depth > -float(np.linalg.norm(grid.spacing))
    coordinates = np.stack([np.broadcast_to(value, grid.shape)[near] for value in layout.coordinates(grid.axes)], axis=-1)
    cells = np.unique(np.floor(coordinates).astype(np.int64), axis=0)
    # Struts of a cell can reach into its neighbors.
    ring = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), axis=-1).reshape((-1, 3))
    cells = np.unique((cells[:, None] + ring).reshape((-1, 3)), axis=0)
    if len(cells) > MOST_CELLS:
        raise ValueError(f"The infill has {len(cells):,} cells, too many for a beam model. Use larger cells.")

    ends = np.round((cells[:, None, None] + strut_edges(design.mode)).reshape((-1, 3)) * 1_000_000).astype(np.int64)
    in_cells, members = np.unique(ends, axis=0, return_inverse=True)
    in_cells = in_cells / 1_000_000
    members = np.unique(np.sort(members.reshape((-1, 2)), axis=1), axis=0)
    members = members[layout.exists(in_cells)[members].all(axis=1)]
    middle = in_cells[members].mean(axis=1)
    middles = layout.points(middle)

    # The cells are sampled as if they had their nominal size. Where a layout stretches them, the
    # section of a strut is an ellipse. The beam has the same area.
    step = 1e-3 * np.eye(3)
    stretch = np.stack([(layout.points(middle + shift) - layout.points(middle - shift)) / 2e-3 for shift in step], axis=-1)
    along = in_cells[members[:, 1]] - in_cells[members[:, 0]]
    sizes = np.array(design.proportions) * design.cell_size_voxels
    area = (np.abs(np.linalg.det(stretch)) * np.linalg.norm(along * sizes, axis=1)
            / (np.prod(sizes) * np.linalg.norm(np.einsum("nij,nj->ni", stretch, along), axis=1)))

    density = infill.density(grid, depth)
    if np.ndim(density):
        density = RegularGridInterpolator(grid.axes, density, bounds_error=False, fill_value=None)(middles)
    struts = StrutCells(design, grid)
    radii = infill.built(struts.half_thickness(density), struts.half_thickness(None)) * np.sqrt(area)
    # At the axis of a cylinder and at the poles the cells shrink to nothing.
    radii = np.maximum(radii, max(0.5 * design.member_thickness_voxels, 1e-3 * design.cell_size_voxels))
    return BeamModel(layout.points(in_cells), members, middles, radii, np.empty(0, dtype=np.int64))


def _network_struts(infill: DeliveredInfill) -> BeamModel:
    nodes, members = np.asarray(infill.network["nodes"], dtype=float), np.asarray(infill.network["beams"])
    return BeamModel(nodes, members, nodes[members].mean(axis=1), np.asarray(infill.network["radius_mm"], dtype=float),
                     np.empty(0, dtype=np.int64))


def _on_curve(start, middle, end, t):
    """Point of a quadratic beam at ``t`` between 0 and 1."""
    t = np.asarray(t)[..., None]
    return (1 - t) * (1 - 2 * t) * start + 4 * t * (1 - t) * middle + t * (2 * t - 1) * end


def _cut_at_part(model: BeamModel, inside, shortest: float) -> BeamModel:
    """Keep the parts of the beams that lie inside the part, except pieces below ``shortest``."""
    steps = np.linspace(0.0, 1.0, 9)
    starts, ends = model.nodes[model.members[:, 0]], model.nodes[model.members[:, 1]]
    points = np.stack([_on_curve(starts, model.middles, ends, np.full(len(starts), t)) for t in steps], axis=1)
    flags = np.pad(inside(points.reshape((-1, 3))).reshape((-1, len(steps))), ((0, 0), (1, 1)))
    change = np.diff(flags.astype(np.int8), axis=1)
    # Each run of points inside becomes one beam, from its first to its last point.
    beam, first = np.nonzero(change == 1)
    last = np.nonzero(change == -1)[1] - 1
    curve = starts[beam], model.middles[beam], ends[beam]

    def crossing(known_inside, known_outside):
        for _ in range(30):
            middle = 0.5 * (known_inside + known_outside)
            hit = inside(_on_curve(*curve, middle))
            known_inside = np.where(hit, middle, known_inside)
            known_outside = np.where(hit, known_outside, middle)
        return known_inside

    begin = np.where(first > 0, crossing(steps[first], steps[np.maximum(first - 1, 0)]), 0.0)
    stop = np.where(last < len(steps) - 1, crossing(steps[last], steps[np.minimum(last + 1, len(steps) - 1)]), 1.0)
    cut = np.concatenate([_on_curve(*curve, begin), _on_curve(*curve, stop)])
    numbers = len(model.nodes) + np.arange(2 * len(beam)).reshape((2, -1))
    members = np.column_stack((np.where(first > 0, numbers[0], model.members[beam, 0]),
                               np.where(last < len(steps) - 1, numbers[1], model.members[beam, 1])))
    result = BeamModel(np.vstack((model.nodes, cut)), members, _on_curve(*curve, 0.5 * (begin + stop)),
                       model.radii[beam], numbers.ravel())
    whole = (first == 0) & (last == len(steps) - 1)
    return result.select(whole | (result.lengths >= shortest))


def _joined(model: BeamModel, tolerance: float) -> BeamModel:
    """Merge nodes at the same place, and drop double beams."""
    nodes, numbers = merge_nodes(model.nodes, tolerance)
    members = np.sort(numbers[model.members], axis=1)
    first = np.sort(np.unique(members, axis=0, return_index=True)[1])
    first = first[members[first, 0] != members[first, 1]]
    return replace(model, nodes=nodes, members=numbers[model.members],
                   surface_nodes=np.unique(numbers[model.surface_nodes])).select(first)


def _without_loose_pieces(model: BeamModel) -> BeamModel:
    count = len(model.nodes)
    graph = coo_matrix((np.ones(len(model.members)), tuple(model.members.T)), shape=(count, count))
    piece = connected_components(graph, directed=False)[1][model.members[:, 0]]
    length = np.bincount(piece, weights=model.lengths)
    kept = length >= LOOSE_SHARE * length.max()
    used, members = np.unique(model.members[kept[piece]], return_inverse=True)
    model = model.select(kept[piece])
    return replace(model, nodes=model.nodes[used], members=members.reshape((-1, 2)),
                   surface_nodes=np.flatnonzero(np.isin(used, model.surface_nodes)),
                   loose_pieces=int(np.count_nonzero(~kept & (length > 0.0))),
                   loose_share=float(length[~kept].sum() / length.sum()))


def _share_in_part(model: BeamModel, part) -> np.ndarray:
    """Share of the middle section of each beam that lies in the part.

    A strut in a face of the part is built as half a cylinder, and one on an edge as a quarter.
    """
    share = np.ones(len(model.members))
    near = np.flatnonzero(np.abs(part.at_points(model.middles)) < model.radii)
    if not len(near):
        return share
    axis = model.nodes[model.members[near, 1]] - model.nodes[model.members[near, 0]]
    side = np.eye(3)[np.argmin(np.abs(axis), axis=1)]
    first = np.cross(axis, side)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(axis, first)
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    circle = np.array([(ring * math.cos(angle), ring * math.sin(angle)) for ring in _RINGS for angle in _ANGLES])
    points = model.middles[near, None] + model.radii[near, None, None] * (
        circle[:, :1] * first[:, None] + circle[:, 1:] * second[:, None])
    inside = part.at_points(points.reshape((-1, 3))).reshape((len(near), -1)) > -1e-9
    share[near] = np.maximum(inside.mean(axis=1), 0.05)
    return share


def infill_beam_model(infill: DeliveredInfill) -> BeamModel:
    """Beams of a strut infill, a Voronoi foam or a mesh lattice."""
    model = _network_struts(infill) if infill.network is not None else _repeating_struts(infill)
    # A strut in a face of the part belongs to the lattice.
    touch = 1e-6 * max(infill.design.cell_size_voxels, 1.0)
    model = _cut_at_part(model, lambda points: infill.part.at_points(points) > -touch,
                         0.05 * float(np.median(model.lengths)))
    if not len(model.members):
        raise ValueError("No strut of the lattice lies inside the part.")
    model = _without_loose_pieces(_joined(model, touch))
    on_surface = np.abs(infill.part.at_points(model.nodes)) <= 100.0 * touch
    on_surface[model.surface_nodes] = True
    return replace(model, radii=model.radii * np.sqrt(_share_in_part(model, infill.part)),
                   surface_nodes=np.flatnonzero(on_surface))


__all__ = ["BeamModel", "infill_beam_model"]
