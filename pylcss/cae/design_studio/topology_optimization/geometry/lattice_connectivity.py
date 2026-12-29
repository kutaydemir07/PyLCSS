# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Find, remove or join pieces of a lattice that are not attached.

Two samples belong together when they share a face of the grid; an edge or a corner in common does
not hold a part together.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

#: A separate piece below this share of the material in its body is a crumb of a cut cell.
CRUMB_SHARE = 0.05
#: Joining stops after this many rounds; each one attaches all pieces to the largest.
JOINING_ROUNDS = 4


class LatticeConnectivityError(ValueError):
    """The lattice does not connect the non-design regions of a body."""


def _pieces(level, fields):
    """Labels of the pieces, their sizes, and the body of the part that each one lies in."""
    pieces, count = ndi.label(level > 0.0)
    sizes = np.bincount(pieces.ravel(), minlength=count + 1)
    sizes[0] = 0
    bodies, _ = ndi.label(fields.inside())
    material = pieces > 0
    body_of = np.zeros(count + 1, dtype=np.int64)
    body_of[pieces[material]] = bodies[material]
    return pieces, sizes, body_of


def remove_loose_material(level: np.ndarray, fields, spacing) -> dict[str, Any]:
    """Remove pieces that hold on to nothing, in place, and report them.

    In a body with non-design regions one piece has to connect all of them, and only that piece
    stays. In other bodies the crumbs of cut cells go; larger pieces stay and are counted.
    """
    pieces, sizes, body_of = _pieces(level, fields)
    total = int(sizes.sum())
    if not total:
        raise ValueError("The lattice has no material. Use smaller cells or a higher relative density.")
    anchored = np.zeros(len(sizes), dtype=bool)
    if fields.anchors is not None:
        anchored[np.unique(pieces[fields.anchors & (level > 0.0)])] = True
        anchored[0] = False
    keep = np.zeros(len(sizes), dtype=bool)
    for body in np.unique(body_of[sizes > 0]):
        members = np.flatnonzero((body_of == body) & (sizes > 0))
        holding = members[anchored[members]]
        if len(holding) > 1:
            raise LatticeConnectivityError(
                "The lattice does not connect all non-design regions of a body. Use smaller cells, a higher "
                "relative density or a skin.")
        if len(holding):
            keep[holding] = True
        else:
            keep[members[sizes[members] >= CRUMB_SHARE * sizes[members].sum()]] = True
            keep[members[np.argmax(sizes[members])]] = True
    loose = np.flatnonzero((sizes > 0) & ~keep)
    if len(loose):
        lost = np.zeros(len(sizes), dtype=bool)
        lost[loose] = True
        removed = lost[pieces]
        level[removed] = -np.maximum(np.abs(level[removed]), 0.5 * float(np.min(spacing)))
    return {
        "material_components_after": int(np.count_nonzero(keep)),
        "removed_piece_count": len(loose),
        "removed_material_volume": float(sizes[loose].sum() * np.prod(spacing)),
        "removed_material_fraction": float(sizes[loose].sum() / total),
    }


def close_small_pockets(level: np.ndarray, fields, most_volume: float, spacing) -> None:
    """Fill closed pockets up to ``most_volume`` in mm³, in place.

    They appear where walls or struts nearly touch, and are smaller than anything the cells define.
    """
    pockets, count = ndi.label(level <= 0.0)
    if count <= 1:
        return
    sizes = np.bincount(pockets.ravel(), minlength=count + 1) * float(np.prod(spacing))
    small = sizes <= most_volume
    small[0] = False
    small[np.unique(pockets[~fields.inside()])] = False
    if np.any(small):
        level[small[pockets]] = 0.5 * float(np.min(spacing))


def _add_strut(level, start, end, radius, spacing) -> None:
    """Add a round strut between two grid positions."""
    margin = np.ceil(radius / spacing).astype(int) + 2
    low = np.maximum(np.minimum(start, end) - margin, 0)
    high = np.minimum(np.maximum(start, end) + margin + 1, level.shape)
    axis = (np.asarray(end) - start) * spacing
    offsets = [((np.arange(low[d], high[d]) - start[d]) * spacing[d]).reshape(
        [-1 if i == d else 1 for i in range(3)]) for d in range(3)]
    along = np.clip(sum(offsets[d] * axis[d] for d in range(3)) / max(float(axis @ axis), 1e-30), 0.0, 1.0)
    distance = np.sqrt(sum((offsets[d] - along * axis[d]) ** 2 for d in range(3)))
    region = tuple(slice(a, b) for a, b in zip(low, high))
    np.maximum(level[region], radius - distance, out=level[region])


def join_loose_pieces(level: np.ndarray, fields, diameter: float, spacing) -> int:
    """Attach every piece to the largest one of its body with a strut, in place.

    Return the number of samples that were added. A strut is cut at the part and at the bores, so
    a piece can stay loose; :func:`remove_loose_material` then removes it.
    """
    spacing = np.asarray(spacing, dtype=float)
    radius = max(0.5 * diameter, float(np.max(spacing)))
    before = int(np.count_nonzero(level > 0.0))
    for _ in range(JOINING_ROUNDS):
        pieces, sizes, body_of = _pieces(level, fields)
        joined = False
        for body in np.unique(body_of[sizes > 0]):
            members = np.flatnonzero((body_of == body) & (sizes > 0))
            largest = members[np.argmax(sizes[members])]
            others = members[members != largest]
            if not len(others):
                continue
            distance, nearest = ndi.distance_transform_edt(pieces != largest, sampling=spacing, return_indices=True)
            for start in ndi.minimum_position(distance, labels=pieces, index=others):
                end = nearest[(slice(None), *start)]
                _add_strut(level, np.asarray(start), end, radius, spacing)
                joined = True
        if not joined:
            break
        np.minimum(level, fields.part, out=level)
        if fields.void is not None:
            np.minimum(level, -fields.void, out=level)
    return int(np.count_nonzero(level > 0.0)) - before


__all__ = ["LatticeConnectivityError", "close_small_pockets", "join_loose_pieces", "remove_loose_material"]
