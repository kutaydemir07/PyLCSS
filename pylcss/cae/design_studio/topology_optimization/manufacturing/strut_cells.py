# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Struts of the strut cells, as lines in a unit cube that repeats in all directions."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


def _cube_corners() -> list[tuple[float, float, float]]:
    return [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]


def _cube_edges() -> list[tuple[tuple, tuple]]:
    edges: list[tuple[tuple, tuple]] = []
    for corner in _cube_corners():
        for axis in range(3):
            if corner[axis] != 0.0:
                continue
            other = list(corner)
            other[axis] = 1.0
            edges.append((corner, tuple(other)))
    return edges


def _z_pillars() -> list[tuple[tuple, tuple]]:
    return [((x, y, 0.0), (x, y, 1.0)) for x in (0.0, 1.0) for y in (0.0, 1.0)]


def _bcc_edges() -> list[tuple[tuple, tuple]]:
    center = (0.5, 0.5, 0.5)
    return [(center, corner) for corner in _cube_corners()]


def _octet_edges() -> list[tuple[tuple, tuple]]:
    """Construct the periodic FCC nearest-neighbor graph for the octet truss.

    Use the four-site FCC basis and neighboring cells to include both
    corner-to-face-center and face-center-to-face-center bonds. Deduplicate
    undirected bonds; subsequent tiling merges coincident nodes and members.
    """
    basis = np.asarray(
        [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)],
        dtype=float,
    )
    # Neighbor candidates: the same basis replicated over the surrounding
    # cells, which is where a nearest neighbor of a cell-boundary site lives.
    offsets = np.asarray(
        [
            (i, j, k)
            for i in (-1.0, 0.0, 1.0)
            for j in (-1.0, 0.0, 1.0)
            for k in (-1.0, 0.0, 1.0)
        ],
        dtype=float,
    )
    candidates = (basis[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    spacing = 1.0 / np.sqrt(2.0)

    edges: list[tuple[tuple, tuple]] = []
    seen: set[tuple[int, ...]] = set()
    for site in basis:
        distance = np.linalg.norm(candidates - site, axis=1)
        for index in np.nonzero(np.abs(distance - spacing) < 1e-9)[0]:
            neighbour = candidates[index]
            ends = sorted(
                tuple(int(round(float(v) * 1_000_000)) for v in point)
                for point in (site, neighbour)
            )
            key = tuple(ends[0]) + tuple(ends[1])
            if key in seen:
                continue
            seen.add(key)
            edges.append(
                (
                    tuple(float(v) for v in site),
                    tuple(float(v) for v in neighbour),
                )
            )
    return edges


def _diamond_truss_edges() -> list[tuple[tuple, tuple]]:
    """The diamond-cubic bond graph: tetrahedral, connectivity 4.

    Four ``B`` sites at the FCC positions offset by (1/4, 1/4, 1/4), each bonded
    to its four nearest ``A`` sites. Bending dominated by Maxwell's count, and
    the open, self-supporting strut analogue of the Schwarz D sheet.
    """
    a_sites = np.asarray(
        [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)],
        dtype=float,
    )
    # Replicate the A sublattice over the neighboring cells so a B site near a
    # cell face still finds all four of its bonds.
    offsets = np.asarray(
        [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
    )
    neighbours = (a_sites[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    edges: list[tuple[tuple, tuple]] = []
    for site in a_sites:
        b = site + 0.25
        distance = np.linalg.norm(neighbours - b, axis=1)
        for index in np.argsort(distance)[:4]:
            edges.append(
                (
                    tuple(float(v) for v in b),
                    tuple(float(v) for v in neighbours[index]),
                )
            )
    return edges


def _fcc_edges() -> list[tuple[tuple, tuple]]:
    """Face-centered cubic strut graph: corner-to-face-center diagonals on all 6 faces."""
    edges: list[tuple[tuple, tuple]] = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for face_val in (0.0, 1.0):
            fc = [0.5, 0.5, 0.5]
            fc[axis] = face_val
            fc_t = tuple(fc)
            for u in (0.0, 1.0):
                for v in (0.0, 1.0):
                    c = [0.0, 0.0, 0.0]
                    c[axis] = face_val
                    c[other[0]] = u
                    c[other[1]] = v
                    edges.append((tuple(c), fc_t))
    return edges


def _kelvin_edges() -> list[tuple[tuple, tuple]]:
    """Periodic truncated octahedron (Kelvin / tetrakaidecahedron) open-cell foam."""
    verts: list[tuple[float, float, float]] = []
    for ax_boundary in range(3):
        rem = [i for i in range(3) if i != ax_boundary]
        for bval in (0.0, 1.0):
            for ax_quarter, ax_half in ((rem[0], rem[1]), (rem[1], rem[0])):
                for qval in (0.25, 0.75):
                    pt = [0.5, 0.5, 0.5]
                    pt[ax_boundary] = bval
                    pt[ax_quarter] = qval
                    pt[ax_half] = 0.5
                    verts.append(tuple(pt))
    arr = np.asarray(verts, dtype=float)
    target_len = math.sqrt(2.0) / 4.0
    edges: list[tuple[tuple, tuple]] = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if abs(float(np.linalg.norm(arr[j] - arr[i])) - target_len) < 1e-6:
                edges.append((verts[i], verts[j]))
    return edges


def _auxetic_edges() -> list[tuple[tuple, tuple]]:
    """3D cubic re-entrant bow-tie auxetic unit cell (negative Poisson's ratio)."""
    d = 0.26  # inward recess from each face center
    c = 0.14  # outer bow-tie wing coordinate
    hi = 1.0 - c
    edges: list[tuple[tuple, tuple]] = []
    # Connecting stems from the 6 periodic face centers to the 6 recessed hinges
    stems = [
        ((0.0, 0.5, 0.5), (d, 0.5, 0.5)),
        ((1.0, 0.5, 0.5), (1.0 - d, 0.5, 0.5)),
        ((0.5, 0.0, 0.5), (0.5, d, 0.5)),
        ((0.5, 1.0, 0.5), (0.5, 1.0 - d, 0.5)),
        ((0.5, 0.5, 0.0), (0.5, 0.5, d)),
        ((0.5, 0.5, 1.0), (0.5, 0.5, 1.0 - d)),
    ]
    edges.extend(stems)
    # Three orthogonal re-entrant bow-tie frames in the XY, YZ, and XZ midplanes
    # XY midplane (z = 0.5)
    for sx, rx in ((c, d), (hi, 1.0 - d)):
        for sy, ry in ((c, d), (hi, 1.0 - d)):
            wing = (sx, sy, 0.5)
            edges.append((wing, (rx, 0.5, 0.5)))
            edges.append((wing, (0.5, ry, 0.5)))
    # YZ midplane (x = 0.5)
    for sy, ry in ((c, d), (hi, 1.0 - d)):
        for sz, rz in ((c, d), (hi, 1.0 - d)):
            wing = (0.5, sy, sz)
            edges.append((wing, (0.5, ry, 0.5)))
            edges.append((wing, (0.5, 0.5, rz)))
    # XZ midplane (y = 0.5)
    for sx, rx in ((c, d), (hi, 1.0 - d)):
        for sz, rz in ((c, d), (hi, 1.0 - d)):
            wing = (sx, 0.5, sz)
            edges.append((wing, (rx, 0.5, 0.5)))
            edges.append((wing, (0.5, 0.5, rz)))
    return edges


def _fluorite_edges() -> list[tuple[tuple, tuple]]:
    """Fluorite (CaF2) cubic strut cell: 8 tetrahedral sites bonded to FCC sites."""
    fcc = np.asarray(
        [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (0.5, 0.5, 0.0), (0.5, 0.5, 1.0), (0.5, 0.0, 0.5), (0.5, 1.0, 0.5),
            (0.0, 0.5, 0.5), (1.0, 0.5, 0.5),
        ],
        dtype=float,
    )
    bond_len = math.sqrt(3.0) / 4.0
    edges: list[tuple[tuple, tuple]] = []
    for x in (0.25, 0.75):
        for y in (0.25, 0.75):
            for z in (0.25, 0.75):
                site = np.asarray((x, y, z), dtype=float)
                dists = np.linalg.norm(fcc - site, axis=1)
                for idx in np.nonzero(np.abs(dists - bond_len) < 1e-6)[0]:
                    edges.append(((x, y, z), tuple(float(v) for v in fcc[idx])))
    return edges


def _kagome_edges() -> list[tuple[tuple, tuple]]:
    """3D cubic Kagome (Pyrochlore) corner-sharing tetrahedral strut network."""
    diamond_bonds = _diamond_truss_edges()
    mids = np.asarray(
        [tuple((a[k] + b[k]) * 0.5 for k in range(3)) for a, b in diamond_bonds],
        dtype=float,
    )
    # Deduplicate midpoints in [0, 1]^3
    uniq: list[np.ndarray] = []
    seen_pts: set[tuple[int, int, int]] = set()
    for pt in mids:
        wrapped = np.mod(pt, 1.0)
        key = tuple(int(round(float(v) * 1_000_000)) for v in wrapped)
        if key not in seen_pts:
            seen_pts.add(key)
            uniq.append(wrapped)
    base = np.asarray(uniq, dtype=float)
    offsets = np.asarray(
        [(i, j, k) for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0) for k in (-1.0, 0.0, 1.0)],
        dtype=float,
    )
    candidates = (base[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    spacing = math.sqrt(2.0) / 4.0
    edges: list[tuple[tuple, tuple]] = []
    seen_edges: set[tuple[int, ...]] = set()
    for site in base:
        dists = np.linalg.norm(candidates - site, axis=1)
        for idx in np.nonzero(np.abs(dists - spacing) < 1e-6)[0]:
            nb = candidates[idx]
            ends = sorted(
                tuple(int(round(float(v) * 1_000_000)) for v in p) for p in (site, nb)
            )
            ekey = tuple(ends[0]) + tuple(ends[1])
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append((tuple(float(v) for v in site), tuple(float(v) for v in nb)))
    return edges


def _star_edges() -> list[tuple[tuple, tuple]]:
    """Cubic star cell: cube frame + BCC diagonals + central octahedron."""
    face_centers = [
        (0.0, 0.5, 0.5), (1.0, 0.5, 0.5),
        (0.5, 0.0, 0.5), (0.5, 1.0, 0.5),
        (0.5, 0.5, 0.0), (0.5, 0.5, 1.0),
    ]
    center = (0.5, 0.5, 0.5)
    octa: list[tuple[tuple, tuple]] = [(center, fc) for fc in face_centers]
    for i, a in enumerate(face_centers):
        for b in face_centers[i + 1 :]:
            if abs(float(np.linalg.norm(np.asarray(b) - np.asarray(a))) - math.sqrt(0.5)) < 1e-6:
                octa.append((a, b))
    return _cube_edges() + _bcc_edges() + octa


def _strut_edge_table() -> dict[str, np.ndarray]:
    table = {
        "cubic": _cube_edges(),
        "bcc": _bcc_edges(),
        "bccz": _bcc_edges() + _z_pillars(),
        "fcc": _fcc_edges(),
        "octet": _octet_edges(),
        "fccz": _octet_edges() + _z_pillars(),
        "diamond_truss": _diamond_truss_edges(),
        "kelvin": _kelvin_edges(),
        "auxetic": _auxetic_edges(),
        "fluorite": _fluorite_edges(),
        "kagome": _kagome_edges(),
        "star": _star_edges(),
    }
    return {
        key: np.asarray(edges, dtype=float).reshape((-1, 2, 3))
        for key, edges in table.items()
    }


_STRUT_EDGES = _strut_edge_table()

#: Farthest strut that is kept from the neighboring cells, in cell sizes. A thicker strut would
#: touch the one across the cell.
MOST_RADIUS = 0.5


def strut_edges(key: str) -> np.ndarray:
    """Ends of the struts of one cell, shape ``(n, 2, 3)``."""
    if key not in _STRUT_EDGES:
        raise ValueError(f"{key!r} is not a strut cell.")
    return _STRUT_EDGES[key]


@lru_cache(maxsize=32)
def surrounding_struts(key: str) -> np.ndarray:
    """Struts of a cell and of its neighbors that can reach into the cell."""
    offsets = np.stack(np.meshgrid(*[(-1.0, 0.0, 1.0)] * 3, indexing="ij"), axis=-1).reshape((-1, 1, 1, 3))
    struts = (strut_edges(key)[None] + offsets).reshape((-1, 2, 3))
    # The same strut can belong to several cells, with its ends in either order.
    ends = np.round(struts * 1_000_000).astype(np.int64)
    swap = [tuple(first) > tuple(second) for first, second in ends]
    ends[swap] = ends[swap][:, ::-1]
    struts = struts[np.sort(np.unique(ends.reshape((-1, 6)), axis=0, return_index=True)[1])]
    along = np.linspace(0.0, 1.0, 65)[None, :, None]
    points = struts[:, None, 0] * (1.0 - along) + struts[:, None, 1] * along
    distance = np.linalg.norm(np.clip(points, 0.0, 1.0) - points, axis=2).min(axis=1)
    return struts[distance <= MOST_RADIUS]


def struts_in_cell(key: str) -> np.ndarray:
    """All struts in the unit cube, those that leave it cut at its faces."""
    struts = surrounding_struts(key)
    way = struts[:, 1] - struts[:, 0]
    way = np.where(np.abs(way) < 1e-12, 1e-12, way)
    # Positions along the strut where it crosses the two faces of each axis
    crossings = np.stack((-1e-9 - struts[:, 0], 1.0 + 1e-9 - struts[:, 0])) / way
    first = np.clip(crossings.min(axis=0).max(axis=1), 0.0, 1.0)
    last = np.clip(crossings.max(axis=0).min(axis=1), 0.0, 1.0)
    inside = last - first > 1e-6
    ends = np.stack((first, last), axis=1)[inside, :, None]
    return np.clip(struts[inside, None, 0] + ends * way[inside, None], 0.0, 1.0)


__all__ = ["strut_edges", "struts_in_cell", "surrounding_struts"]
