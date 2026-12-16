# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shared periodic cell definitions for rasterization, calibration, and CAD.

TPMS families use Fourier level-set approximations: sheets select |f| <= t,
while skeletal networks select f <= t. Strut families use unit-cell edge
lists. Registry entries record geometry type, deformation classification,
material-law eligibility, and sampling guidance. The public catalogue is a
subset of the full registry retained for saved-project compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

__all__ = [
    "LatticeFamily",
    "FAMILIES",
    "PUBLIC_FAMILY_KEYS",
    "PUBLIC_FAMILIES",
    "PUBLIC_LATTICE_FAMILY_NAMES",
    "ALL_INFILL_FAMILY_KEYS",
    "ALL_INFILL_FAMILY_NAMES",
    "STRUT_FAMILIES",
    "TPMS_FAMILIES",
    "PRISMATIC_FAMILIES",
    "HOMOGENIZED_FAMILIES",
    "MAXIMUM_MEMBER_RADIUS",
    "RASTER_ALLOWANCE_AXIAL",
    "RASTER_ALLOWANCE_DIAGONAL",
    "family_for",
    "normalize_family_key",
    "strut_distance_field",
    "strut_edges",
    "strut_network",
    "strut_occupancy",
    "strut_raster_margin",
    "strut_unit_cell_distance",
    "tpms_implicit_field",
    "tpms_specific_surface_area",
    "tpms_unit_cell_field",
]


# ── surface definitions ───────────────────────────────────────────────────────
#
# Every function takes the three phase arrays (2*pi*position/pitch) and returns
# the nodal approximation of the level-set function. Written to broadcast, so
# the caller may pass 1-D axes shaped (n,1,1), (1,n,1), (1,1,n) and get the
# full field without ever materializing three 3-D coordinate arrays. That is
# not a micro-optimization: on a 400^3 recovery grid the coordinate arrays
# alone are 1.5 GB, and the separable form removes them.


def _gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _diamond(x, y, z):
    return (
        np.sin(x) * np.sin(y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(z)
        + np.cos(x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(y) * np.sin(z)
    )


def _primitive(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)


def _iwp(x, y, z):
    return 2.0 * (
        np.cos(x) * np.cos(y) + np.cos(y) * np.cos(z) + np.cos(z) * np.cos(x)
    ) - (np.cos(2.0 * x) + np.cos(2.0 * y) + np.cos(2.0 * z))


def _neovius(x, y, z):
    return 3.0 * (np.cos(x) + np.cos(y) + np.cos(z)) + 4.0 * (
        np.cos(x) * np.cos(y) * np.cos(z)
    )


def _fischer_koch_s(x, y, z):
    return (
        np.cos(2.0 * x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(2.0 * y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(2.0 * z)
    )


def _lidinoid(x, y, z):
    return (
        0.5
        * (
            np.sin(2.0 * x) * np.cos(y) * np.sin(z)
            + np.sin(2.0 * y) * np.cos(z) * np.sin(x)
            + np.sin(2.0 * z) * np.cos(x) * np.sin(y)
        )
        - 0.5
        * (
            np.cos(2.0 * x) * np.cos(2.0 * y)
            + np.cos(2.0 * y) * np.cos(2.0 * z)
            + np.cos(2.0 * z) * np.cos(2.0 * x)
        )
        + 0.15
    )


def _split_p(x, y, z):
    return (
        1.1
        * (
            np.sin(2.0 * x) * np.sin(z) * np.cos(y)
            + np.sin(2.0 * y) * np.sin(x) * np.cos(z)
            + np.sin(2.0 * z) * np.sin(y) * np.cos(x)
        )
        - 0.2
        * (
            np.cos(2.0 * x) * np.cos(2.0 * y)
            + np.cos(2.0 * y) * np.cos(2.0 * z)
            + np.cos(2.0 * z) * np.cos(2.0 * x)
        )
        - 0.4 * (np.cos(2.0 * x) + np.cos(2.0 * y) + np.cos(2.0 * z))
    )


def _frd(x, y, z):
    """Schoen F-RD minimal surface Fourier approximation."""
    return 4.0 * np.cos(x) * np.cos(y) * np.cos(z) - (
        np.cos(2.0 * x) * np.cos(2.0 * y)
        + np.cos(2.0 * y) * np.cos(2.0 * z)
        + np.cos(2.0 * z) * np.cos(2.0 * x)
    )


def _double_gyroid(x, y, z):
    """Twin offset Gyroid sheets forming a high-surface-area double-wall network."""
    return np.abs(_gyroid(x, y, z)) - 0.65


_SURFACES: dict[str, Callable[..., np.ndarray]] = {
    "gyroid": _gyroid,
    "diamond": _diamond,
    "primitive": _primitive,
    "iwp": _iwp,
    "neovius": _neovius,
    "fischer_koch": _fischer_koch_s,
    "lidinoid": _lidinoid,
    "split_p": _split_p,
    "frd": _frd,
    "double_gyroid": _double_gyroid,
}


# ── strut definitions ─────────────────────────────────────────────────────────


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
    """Construct the periodic FCC nearest-neighbour graph for the octet truss.

    Use the four-site FCC basis and neighbouring cells to include both
    corner-to-face-centre and face-centre-to-face-centre bonds. Deduplicate
    undirected bonds; subsequent tiling merges coincident nodes and members.
    """
    basis = np.asarray(
        [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)],
        dtype=float,
    )
    # Neighbour candidates: the same basis replicated over the surrounding
    # cells, which is where a nearest neighbour of a cell-boundary site lives.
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
    # Replicate the A sublattice over the neighbouring cells so a B site near a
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
    """Face-centred cubic strut graph: corner-to-face-centre diagonals on all 6 faces."""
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
    """3-D cubic re-entrant bow-tie auxetic unit cell (negative Poisson's ratio)."""
    d = 0.26  # inward recess from each face centre
    c = 0.14  # outer bow-tie wing coordinate
    hi = 1.0 - c
    edges: list[tuple[tuple, tuple]] = []
    # Connecting stems from the 6 periodic face centres to the 6 recessed hinges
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
    """3-D cubic Kagome (Pyrochlore) corner-sharing tetrahedral strut network."""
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


# ── the registry ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LatticeFamily:
    """Everything the rest of PyLCSS needs to know about one cell family."""

    key: str
    display_name: str
    #: ``tpms``, ``strut`` or ``prismatic``.
    kind: str
    #: Underlying surface or strut-graph key; several families share one.
    base: str
    #: ``sheet`` or ``skeletal`` for TPMS, otherwise empty.
    wall_mode: str = ""
    #: Cubic effective tensor, so a measured three-constant law is exact.
    homogenized: bool = False
    #: Untrimmed periodic deformation mode.
    maxwell: str = ""
    #: Nodal connectivity of a strut family; 0 where it does not apply.
    connectivity: int = 0
    #: Voxels per cell the *resolved* build grid needs before this family's
    #: geometry stays connected at a working 20% relative density. Measured by
    #: rasterizing one family at a sweep of resolutions and taking the largest
    #: face-connected component as a fraction of the solid: below the value
    #: here the surface pinches off at its own necks and the connectivity cull
    #: legitimately deletes most of it. The recovery grid is supersampled, so a
    #: cell of 8 analysis voxels is usually 24 to 80 resolved ones — this is
    #: compared against the resolved number, never the requested one.
    minimum_cell_voxels: float = 6.0
    notes: str = ""

    @property
    def is_tpms(self) -> bool:
        return self.kind == "tpms"

    @property
    def is_strut(self) -> bool:
        return self.kind == "strut"

    @property
    def is_prismatic(self) -> bool:
        return self.kind == "prismatic"

    @property
    def is_spinodoid(self) -> bool:
        return self.kind == "spinodoid"

    @property
    def is_voronoi(self) -> bool:
        return self.kind == "voronoi"

    @property
    def is_mesh_lattice(self) -> bool:
        return self.kind == "mesh"

    @property
    def is_aperiodic(self) -> bool:
        return self.kind in {"spinodoid", "voronoi", "mesh"}

    @property
    def implicit(self) -> Callable[..., np.ndarray] | None:
        return _SURFACES.get(self.base)


def _tpms(
    key: str,
    display: str,
    base: str,
    wall_mode: str,
    *,
    homogenized: bool,
    maxwell: str,
    minimum_cell_voxels: float,
    notes: str,
) -> LatticeFamily:
    return LatticeFamily(
        key=key,
        display_name=display,
        kind="tpms",
        base=base,
        wall_mode=wall_mode,
        homogenized=homogenized,
        maxwell=maxwell,
        minimum_cell_voxels=minimum_cell_voxels,
        notes=notes,
    )


def _strut(
    key: str,
    display: str,
    *,
    maxwell: str,
    connectivity: int,
    minimum_cell_voxels: float,
    homogenized: bool = True,
    notes: str = "",
) -> LatticeFamily:
    return LatticeFamily(
        key=key,
        display_name=display,
        kind="strut",
        base=key,
        homogenized=homogenized,
        maxwell=maxwell,
        connectivity=connectivity,
        minimum_cell_voxels=minimum_cell_voxels,
        notes=notes,
    )


_FAMILY_LIST: tuple[LatticeFamily, ...] = (
    # ── sheet TPMS ────────────────────────────────────────────────────────────
    _tpms(
        "gyroid",
        "Gyroid Lattice",
        "gyroid",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=8.0,
        notes=(
            "Ia-3d minimal surface. No straight channel through the cell in any "
            "direction and its continuously curved walls are generally favorable "
            "for additive manufacture. The process, build direction, wall "
            "thickness and trimmed part boundary still require printability and "
            "powder-evacuation checks. The default printed infill."
        ),
    ),
    _tpms(
        "diamond",
        "Diamond Lattice",
        "diamond",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=20.0,
        notes=(
            "Schwarz D. Stiffer than the gyroid at equal density and with a "
            "higher shear modulus, at the cost of steeper overhangs."
        ),
    ),
    _tpms(
        "primitive",
        "Schwarz Primitive Lattice",
        "primitive",
        "sheet",
        homogenized=True,
        maxwell="bending",
        minimum_cell_voxels=8.0,
        notes=(
            "Im-3m. Straight open channels along all three axes, which is why "
            "it dominates heat-exchanger and flow work. Structurally the most "
            "compliant of the common surfaces and it needs support on its "
            "near-horizontal saddles."
        ),
    ),
    _tpms(
        "iwp",
        "Schoen I-WP Lattice",
        "iwp",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=20.0,
        notes=(
            "Im-3m. The stiffest of the common sheet surfaces in bulk modulus, "
            "with pronounced cubic anisotropy — the measured tensor matters "
            "more here than for any other family."
        ),
    ),
    _tpms(
        "neovius",
        "Neovius Lattice",
        "neovius",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=16.0,
        notes=(
            "Im-3m. High stiffness and high surface area per volume; the "
            "narrow necks make it the hardest of these to print cleanly at low "
            "relative density."
        ),
    ),
    _tpms(
        "fischer_koch",
        "Fischer-Koch S Lattice",
        "fischer_koch",
        "sheet",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=24.0,
        notes=(
            "Tetragonal, not cubic, so three constants cannot describe it. It "
            "builds and prints, but the part-scale solve falls back to the "
            "isotropic continuum surrogate and the report says so."
        ),
    ),
    _tpms(
        "lidinoid",
        "Lidinoid Lattice",
        "lidinoid",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=24.0,
        notes=(
            "I4(1)32, a gyroid relative. Its nodal approximation has the "
            "narrowest necks of the set, so it wants a coarse cell pitch on a "
            "fine grid."
        ),
    ),
    _tpms(
        "split_p",
        "Split-P Lattice",
        "split_p",
        "sheet",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=20.0,
        notes=(
            "A split gyroid variant. The nodal approximation is poor enough far "
            "from mid density that it keeps the continuum surrogate."
        ),
    ),
    _tpms(
        "frd",
        "Schoen F-RD Lattice",
        "frd",
        "sheet",
        homogenized=True,
        maxwell="stretch",
        minimum_cell_voxels=20.0,
        notes=(
            "Fm-3m Schoen F-RD sheet surface. High surface-area-to-volume ratio "
            "and strong cubic stiffness suited to compact heat exchangers."
        ),
    ),
    _tpms(
        "double_gyroid",
        "Double Gyroid Lattice",
        "double_gyroid",
        "sheet",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=24.0,
        notes=(
            "Twin offset gyroid walls dividing the cell into three distinct "
            "intertwined fluid/structural channels."
        ),
    ),
    # ── skeletal (solid-network) TPMS ─────────────────────────────────────────
    #
    # Only the surfaces whose two labyrinths are congruent are offered here.
    # For those, either side of f = 0 is the same solid and a requested density
    # gives one connected network. It is not a general property: measured at
    # 20% relative density and 12 to 28 voxels per cell, the Schwarz P and
    # Neovius one-sided solids break into isolated blobs on *both* sides — the
    # P lower set is a single ball at the cell centre and its upper set is
    # eight corner blobs — and the Lidinoid gives two interpenetrating halves
    # rather than one network. Shipping those as "skeletal" would hand the user
    # a pile of disconnected balls with a plausible relative density on it.
    _tpms(
        "gyroid_skeletal",
        "Gyroid Network (Skeletal)",
        "gyroid",
        "skeletal",
        homogenized=True,
        maxwell="bending",
        minimum_cell_voxels=8.0,
        notes=(
            "One solid side of the gyroid instead of a shell around it. Around "
            "half the stiffness of the sheet form at equal density, with a long "
            "flat crush plateau — the reason it is chosen for energy absorption "
            "and for bone-scaffold work rather than for stiffness."
        ),
    ),
    _tpms(
        "diamond_skeletal",
        "Diamond Network (Skeletal)",
        "diamond",
        "skeletal",
        homogenized=True,
        maxwell="bending",
        minimum_cell_voxels=8.0,
        notes=(
            "Solid-network Schwarz D: four ligaments meeting at a tetrahedral "
            "node, the smooth-filleted relative of the diamond truss."
        ),
    ),
    _tpms(
        "iwp_skeletal",
        "I-WP Network (Skeletal)",
        "iwp",
        "skeletal",
        homogenized=True,
        maxwell="bending",
        minimum_cell_voxels=8.0,
        notes=(
            "Solid-network Schoen I-WP: the stiffest of the three skeletal "
            "networks, and strongly cubic-anisotropic."
        ),
    ),
    _tpms(
        "primitive_skeletal",
        "Primitive Network (Skeletal)",
        "primitive",
        "skeletal",
        homogenized=False,
        maxwell="bending",
        minimum_cell_voxels=10.0,
        notes=(
            "One-sided Schwarz P network. Best used above ~25% relative density "
            "where necks remain generously open and connected."
        ),
    ),
    _tpms(
        "fischer_koch_skeletal",
        "Fischer-Koch S Network (Skeletal)",
        "fischer_koch",
        "skeletal",
        homogenized=False,
        maxwell="bending",
        minimum_cell_voxels=14.0,
        notes=(
            "Solid-network Fischer-Koch S bicontinuous skeleton."
        ),
    ),
    # ── strut lattices ────────────────────────────────────────────────────────
    _strut(
        "cubic",
        "Cubic Lattice",
        maxwell="bending",
        connectivity=6,
        minimum_cell_voxels=6,
        notes=(
            "Simple cubic. Stiff along the three axes and close to a mechanism "
            "in shear, so it is only defensible where the load is axis-aligned."
        ),
    ),
    _strut(
        "bcc",
        "BCC Lattice",
        maxwell="bending",
        connectivity=8,
        minimum_cell_voxels=10,
        notes=(
            "Body-centred cubic: the most-printed metal AM strut cell. No "
            "horizontal members in the untrimmed cell, which is favorable for "
            "support reduction. Boundary trimming and the selected build "
            "direction still require an overhang check. It is bending dominated "
            "— compliant, but forgiving and predictable in crush."
        ),
    ),
    _strut(
        "bccz",
        "BCC-Z Lattice",
        maxwell="mixed",
        connectivity=10,
        minimum_cell_voxels=12,
        notes=(
            "BCC with vertical pillars added. The pillars carry the axial load "
            "and roughly double the Z stiffness over BCC, at the price of "
            "strong anisotropy about that axis."
        ),
    ),
    _strut(
        "octet",
        "Octet Truss Lattice",
        maxwell="stretch",
        connectivity=12,
        minimum_cell_voxels=16,
        notes=(
            "An octahedron of face-centre struts interpenetrating corner "
            "tetrahedra, on the FCC bond graph. Stretch dominated at "
            "connectivity 12 and the stiffest strut cell per unit mass — the "
            "reference for structural strut lattices. Its measured tensor is "
            "cubic but not isotropic at the resolutions homogenized here; the "
            "Zener ratio runs about 1.5 at 30% relative density, so the "
            "measured law matters rather than an isotropic surrogate."
        ),
    ),
    _strut(
        "fccz",
        "FCC-Z Lattice",
        maxwell="stretch",
        connectivity=14,
        minimum_cell_voxels=20,
        notes=(
            "Octet with vertical pillars. Higher axial stiffness than octet "
            "along Z. The edge list also contains horizontal members whose "
            "overhangs depend on the selected build direction."
        ),
    ),
    _strut(
        "diamond_truss",
        "Diamond Truss Lattice",
        maxwell="bending",
        connectivity=4,
        minimum_cell_voxels=10,
        notes=(
            "The diamond-cubic bond graph. Only four struts per node, so it is "
            "the most open and the most compliant of the strut cells; used "
            "where permeability matters more than stiffness."
        ),
    ),
    _strut(
        "fcc",
        "FCC Lattice",
        maxwell="stretch",
        connectivity=12,
        minimum_cell_voxels=12,
        notes=(
            "Face-centred cubic face-diagonal strut cell (24 face diagonals per "
            "cell, without the interior octahedron of the octet truss)."
        ),
    ),
    _strut(
        "kelvin",
        "Kelvin Foam Lattice",
        maxwell="bending",
        connectivity=4,
        minimum_cell_voxels=14,
        notes=(
            "Truncated octahedron (tetrakaidecahedron) open-cell foam matching "
            "Plateau's minimal-surface-area soap-film geometry; ideal for energy "
            "absorption and isotropic foam modelling."
        ),
    ),
    _strut(
        "auxetic",
        "Auxetic Re-Entrant Lattice",
        maxwell="bending",
        connectivity=6,
        minimum_cell_voxels=16,
        notes=(
            "3-D cubic re-entrant bow-tie auxetic metamaterial exhibiting "
            "negative Poisson's ratio under axial compression/tension."
        ),
    ),
    _strut(
        "fluorite",
        "Fluorite Lattice",
        maxwell="mixed",
        connectivity=8,
        minimum_cell_voxels=14,
        notes=(
            "CaF2 fluorite cubic tetrahedral network offering high energy "
            "absorption with cubic elastic symmetry."
        ),
    ),
    _strut(
        "kagome",
        "3D Kagome Lattice",
        maxwell="stretch",
        connectivity=6,
        minimum_cell_voxels=16,
        notes=(
            "Corner-sharing regular tetrahedral (pyrochlore) truss with high "
            "stretch-dominated stiffness and superior buckling resistance."
        ),
    ),
    _strut(
        "star",
        "Star Truss Lattice",
        maxwell="stretch",
        connectivity=14,
        minimum_cell_voxels=16,
        notes=(
            "Composite cubic + BCC + internal octahedron cell providing near-"
            "isotropic high structural stiffness."
        ),
    ),
    # ── prismatic ─────────────────────────────────────────────────────────────
    LatticeFamily(
        key="honeycomb",
        display_name="Honeycomb Lattice",
        kind="prismatic",
        base="honeycomb",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=8.0,
        notes=(
            "Extruded regular hexagonal prisms. Strongly orthotropic with high "
            "out-of-plane compressive stiffness."
        ),
    ),
    LatticeFamily(
        key="auxetic_honeycomb",
        display_name="Auxetic Honeycomb Lattice",
        kind="prismatic",
        base="auxetic_honeycomb",
        homogenized=False,
        maxwell="bending",
        minimum_cell_voxels=14.0,
        notes=(
            "Extruded 2-D re-entrant bow-tie honeycomb with negative in-plane "
            "Poisson's ratio."
        ),
    ),
    LatticeFamily(
        key="triangular_honeycomb",
        display_name="Triangular Isogrid Lattice",
        kind="prismatic",
        base="triangular_honeycomb",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=10.0,
        notes=(
            "Extruded equilateral-triangle isogrid walls with stretch-dominated "
            "in-plane isotropic stiffness."
        ),
    ),
    LatticeFamily(
        key="square_grid",
        display_name="Square Grid Lattice",
        kind="prismatic",
        base="square_grid",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=8.0,
        notes=(
            "Orthogonal extruded square-cell grid walls."
        ),
    ),
    # ── stochastic / aperiodic ────────────────────────────────────────────────
    LatticeFamily(
        key="spinodoid",
        display_name="Spinodoid Metamaterial",
        kind="spinodoid",
        base="spinodoid",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=10.0,
        notes=(
            "Anisotropic bicontinuous Gaussian random-field spinodal surface "
            "controlled by wave number and directional cone angles."
        ),
    ),
    LatticeFamily(
        key="voronoi",
        display_name="3D Voronoi Foam Lattice",
        kind="voronoi",
        base="voronoi",
        homogenized=False,
        maxwell="bending",
        minimum_cell_voxels=12.0,
        notes=(
            "Stochastic / density-graded 3-D Voronoi strut foam mimicking "
            "trabecular bone and natural cellular solids."
        ),
    ),
    LatticeFamily(
        key="mesh_lattice",
        display_name="Conformal Mesh Lattice",
        kind="mesh",
        base="mesh",
        homogenized=False,
        maxwell="stretch",
        minimum_cell_voxels=12.0,
        notes=(
            "Struts on the edges of a boundary-conforming tetrahedral mesh of the "
            "part, or of a volume mesh file; boundary struts follow the surface."
        ),
    ),
)


FAMILIES: dict[str, LatticeFamily] = {family.key: family for family in _FAMILY_LIST}

PUBLIC_FAMILY_KEYS: tuple[str, ...] = (
    "gyroid",
    "primitive",
    "bcc",
    "octet",
    "honeycomb",
)
PUBLIC_FAMILIES: dict[str, LatticeFamily] = {
    key: FAMILIES[key] for key in PUBLIC_FAMILY_KEYS
}
PUBLIC_LATTICE_FAMILY_NAMES: tuple[str, ...] = tuple(
    PUBLIC_FAMILIES[key].display_name for key in PUBLIC_FAMILY_KEYS
)

ALL_INFILL_FAMILY_KEYS: tuple[str, ...] = tuple(family.key for family in _FAMILY_LIST)
ALL_INFILL_FAMILY_NAMES: tuple[str, ...] = tuple(
    family.display_name for family in _FAMILY_LIST
)

TPMS_FAMILIES: tuple[str, ...] = tuple(
    key for key, family in FAMILIES.items() if family.is_tpms
)
STRUT_FAMILIES: tuple[str, ...] = tuple(
    key for key, family in FAMILIES.items() if family.is_strut
)
PRISMATIC_FAMILIES: tuple[str, ...] = tuple(
    key for key, family in FAMILIES.items() if family.is_prismatic
)
HOMOGENIZED_FAMILIES: tuple[str, ...] = tuple(
    key for key, family in FAMILIES.items() if family.homogenized
)


_ALIASES: dict[str, str] = {
    "": "solid",
    "none": "solid",
    "solid": "solid",
    "solid envelope": "solid",
    "schwarz p": "primitive",
    "schwarz primitive": "primitive",
    "primitive": "primitive",
    "p": "primitive",
    "schwarz d": "diamond",
    "schoen iwp": "iwp",
    "schoen i wp": "iwp",
    "i wp": "iwp",
    "iwp": "iwp",
    "schoen frd": "frd",
    "schoen f rd": "frd",
    "f rd": "frd",
    "frd": "frd",
    "double gyroid": "double_gyroid",
    "fischer koch": "fischer_koch",
    "fischer koch s": "fischer_koch",
    "split p": "split_p",
    "octet truss": "octet",
    "bcc z": "bccz",
    "fcc z": "fccz",
    "fcc": "fcc",
    "diamond truss": "diamond_truss",
    "kelvin": "kelvin",
    "kelvin foam": "kelvin",
    "tetrakaidecahedron": "kelvin",
    "auxetic": "auxetic",
    "re entrant": "auxetic",
    "reentrant": "auxetic",
    "fluorite": "fluorite",
    "kagome": "kagome",
    "3d kagome": "kagome",
    "pyrochlore": "kagome",
    "star": "star",
    "star truss": "star",
    "auxetic honeycomb": "auxetic_honeycomb",
    "triangular honeycomb": "triangular_honeycomb",
    "triangular isogrid": "triangular_honeycomb",
    "isogrid": "triangular_honeycomb",
    "square grid": "square_grid",
    "spinodoid": "spinodoid",
    "spinodal": "spinodoid",
    "voronoi": "voronoi",
    "3d voronoi": "voronoi",
    "voronoi foam": "voronoi",
    "mesh lattice": "mesh_lattice",
    "conformal mesh": "mesh_lattice",
    "conformal mesh lattice": "mesh_lattice",
    "gyroid network": "gyroid_skeletal",
    "diamond network": "diamond_skeletal",
    "i wp network": "iwp_skeletal",
    "iwp network": "iwp_skeletal",
    "primitive network": "primitive_skeletal",
    "fischer koch network": "fischer_koch_skeletal",
}


def _flatten(value: str) -> str:
    return str(value or "").strip().lower().replace("-", " ").replace("_", " ")


#: Display strings are what the inspector stores in the graph property, so they
#: are the primary key a saved project is reopened with. Matching them exactly
#: comes first: "Diamond Truss Lattice" must not be whittled down to "diamond".
_DISPLAY_KEYS: dict[str, str] = {
    _flatten(family.display_name): family.key for family in _FAMILY_LIST
}


def normalize_family_key(value: str) -> str:
    """Return the canonical family key for a display name or key.

    Accepts the inspector's display strings, the stored graph-property values
    from older projects, and the keys themselves. Returns ``"solid"`` for the
    solid envelope and ``""`` when nothing matches.
    """
    text = _flatten(value)
    if text in _DISPLAY_KEYS:
        return _DISPLAY_KEYS[text]
    compact = text.replace(" ", "_")
    if compact in FAMILIES:
        return compact
    if text in _ALIASES:
        return _ALIASES[text]
    # Only now fall back to trimming a trailing noun, and only one of them, so
    # a two-word family name keeps both of its words.
    for suffix in (" lattice", " truss", " network", " (skeletal)", " skeletal"):
        if text.endswith(suffix):
            trimmed = text[: -len(suffix)].strip()
            if trimmed in _DISPLAY_KEYS:
                return _DISPLAY_KEYS[trimmed]
            if trimmed.replace(" ", "_") in FAMILIES:
                return trimmed.replace(" ", "_")
            if trimmed in _ALIASES:
                return _ALIASES[trimmed]
            break
    return ""


def family_for(value: str) -> LatticeFamily | None:
    """Return the registry entry for a display name or key, or ``None``."""
    return FAMILIES.get(normalize_family_key(value))


# ── field evaluation ──────────────────────────────────────────────────────────


def _voxel_axes(
    shape: tuple[int, int, int],
    cell_size: float,
    origin: tuple[int, int, int],
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return broadcastable 1-D cell coordinates for voxel-centred sampling."""
    pitch = max(float(cell_size), 1e-9)
    axes = []
    for axis, count in enumerate(shape):
        index = np.arange(int(count), dtype=float) + float(origin[axis]) + 0.5
        value = scale * index / pitch
        axes.append(value.reshape([-1 if i == axis else 1 for i in range(3)]))
    return tuple(axes)  # type: ignore[return-value]


def tpms_implicit_field(
    shape: tuple[int, int, int],
    family_key: str,
    cell_size: float,
    *,
    origin: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Evaluate a TPMS level-set function over a voxel grid.

    Separable by construction: the trigonometric terms are evaluated on three
    1-D axes and only the products are formed at full size. On a 400^3 grid
    that is the difference between three 1.5 GB coordinate arrays plus nine
    full-size transcendental evaluations, and a handful of broadcasts.

    ``origin`` is the index of the block's first voxel in the full grid, so a
    caller may evaluate only the bounding box of the design envelope and still
    get a field in phase with the rest of the part.
    """
    family = FAMILIES.get(family_key)
    surface = _SURFACES.get(family.base if family is not None else family_key)
    if surface is None:
        raise ValueError(f"{family_key!r} is not a TPMS family.")
    dims = tuple(int(v) for v in shape)
    x, y, z = _voxel_axes(dims, cell_size, origin, 2.0 * np.pi)
    return np.broadcast_to(surface(x, y, z), dims).astype(float, copy=True)


def tpms_unit_cell_field(family_key: str, samples: int) -> np.ndarray:
    """Evaluate one periodic cell of a TPMS family on an ``samples^3`` grid."""
    count = int(samples)
    return tpms_implicit_field((count, count, count), family_key, float(count))


_SPECIFIC_AREA_CACHE: dict[str, float] = {}

#: Fallback specific area, used only if the measurement below cannot run. It is
#: the gyroid's value, so a family that falls back is merely mis-sized rather
#: than wildly so.
_DEFAULT_SPECIFIC_AREA = 3.09


def tpms_specific_surface_area(family_key: str) -> float:
    """Estimate mid-surface area per unit-cell volume and cache the result.

    Extract the shared level-set field with marching cubes, using periodic
    padding and retaining faces centred inside the cell. In the thin-wall
    limit, relative occupancy is approximately area * thickness / pitch.
    """
    key = str(family_key)
    cached = _SPECIFIC_AREA_CACHE.get(key)
    if cached is not None:
        return cached
    area = _DEFAULT_SPECIFIC_AREA
    try:
        from skimage.measure import marching_cubes, mesh_surface_area

        # One cell, padded periodically by one sample either side so the
        # extraction closes across the cell boundary instead of capping there.
        samples = 48
        field = tpms_implicit_field(
            (samples + 2,) * 3, key, float(samples), origin=(-1, -1, -1)
        )
        vertices, faces, _, _ = marching_cubes(field, level=0.0)
        # Trim to the faces whose centroid lies inside the unpadded cell, so
        # the padding contributes closure but not area.
        centroids = vertices[faces].mean(axis=1)
        inside = np.all((centroids >= 1.0) & (centroids <= samples + 1.0), axis=1)
        if np.any(inside):
            area = float(mesh_surface_area(vertices, faces[inside])) / float(samples**2)
    except Exception:  # pragma: no cover - measurement is best effort
        logger = __import__("logging").getLogger(__name__)
        logger.debug("Specific area measurement failed for %s", key, exc_info=True)
    area = float(np.clip(area, 1.0, 6.0))
    _SPECIFIC_AREA_CACHE[key] = area
    return area


def strut_edges(family_key: str) -> np.ndarray:
    """Return the ``(n, 2, 3)`` unit-cell edge list of a strut family."""
    family = FAMILIES.get(family_key)
    key = family.base if family is not None else str(family_key)
    edges = _STRUT_EDGES.get(key)
    if edges is None:
        raise ValueError(f"{family_key!r} is not a strut family.")
    return edges


#: Largest member radius, as a fraction of the cell pitch, that the rasterizer
#: ever has to resolve. Half the pitch is where opposing members merge and the
#: cell stops being a lattice, so a centreline further than this from the cell
#: can never put material inside it and is not worth a distance evaluation.
MAXIMUM_MEMBER_RADIUS = 0.5

_TILED_EDGE_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _segment_distance_to_unit_cell(start: np.ndarray, end: np.ndarray) -> float:
    """Shortest distance from a segment to the closed box ``[0, 1]^3``."""
    parameters = np.linspace(0.0, 1.0, 65)[:, None]
    points = start[None, :] * (1.0 - parameters) + end[None, :] * parameters
    outside = np.clip(points, 0.0, 1.0) - points
    return float(np.min(np.linalg.norm(outside, axis=1)))


def _tiled_edges(
    family_key: str,
    margin: float = MAXIMUM_MEMBER_RADIUS,
) -> np.ndarray:
    """Tile neighbouring edge lists and prune segments beyond the working margin.

    Include members outside the base cell that can still occupy its voxels.
    Deduplicate segments and cache an upward-rounded margin bucket. Distances
    outside that margin may be overestimated because they cannot be occupied.
    """
    margin = float(np.clip(margin, 0.02, MAXIMUM_MEMBER_RADIUS))
    # Bucket the margin so a continuously varying request still hits the cache,
    # always rounding up so the cached set is never short of segments.
    bucket = int(np.ceil(margin * 40.0))
    cache_key = (family_key, bucket)
    cached = _TILED_EDGE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    margin = bucket / 40.0

    base = strut_edges(family_key)
    offsets = np.asarray(
        [
            (i, j, k)
            for i in (-1.0, 0.0, 1.0)
            for j in (-1.0, 0.0, 1.0)
            for k in (-1.0, 0.0, 1.0)
        ],
        dtype=float,
    )
    tiled = (base[None, :, :, :] + offsets[:, None, None, :]).reshape((-1, 2, 3))

    kept: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for segment in tiled:
        # An undirected segment: order the ends so the two directions of the
        # same strut are recognized as one.
        ends = sorted(
            tuple(int(round(float(v) * 1_000_000)) for v in point) for point in segment
        )
        key = tuple(ends[0]) + tuple(ends[1])
        if key in seen:
            continue
        seen.add(key)
        if _segment_distance_to_unit_cell(segment[0], segment[1]) > margin:
            continue
        kept.append(segment)

    result = np.asarray(kept, dtype=float).reshape((-1, 2, 3))
    _TILED_EDGE_CACHE[cache_key] = result
    return result


#: Sub-voxel raster allowance, in voxels, for the two kinds of strut. A member
#: whose centreline lies on a cell boundary otherwise misses every voxel centre
#: and a nominally one-voxel strut disappears. An axis-aligned member is only
#: offset within the plane normal to it, so its allowance is the in-plane voxel
#: half-diagonal; a general member can be offset in three dimensions and 0.5 is
#: the value the octet family was calibrated on. Splitting them matters for the
#: mixed families (BCC-Z, FCC-Z), which contain both kinds at once.
RASTER_ALLOWANCE_AXIAL = float(np.sqrt(2.0) * 0.5)
RASTER_ALLOWANCE_DIAGONAL = 0.5


def strut_distance_field(
    shape: tuple[int, int, int],
    family_key: str,
    cell_size: float,
    *,
    origin: tuple[int, int, int] = (0, 0, 0),
    margin: float = MAXIMUM_MEMBER_RADIUS,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Distance from every voxel to the nearest strut centreline.

    Returns a ``(2, *shape)`` stack in units of the cell pitch: index 0 is the
    distance to the axis-aligned members, index 1 the distance to everything
    else, each ``inf`` where the family has no member of that kind. They are
    kept apart so the caller can apply the right raster allowance to each, which
    is what makes the mixed families (BCC-Z, FCC-Z) come out right.

    With ``mask``, only the selected voxels are evaluated and the result is
    ``(2, count)`` in ``np.argwhere`` order. A lattice only exists inside the
    optimized envelope, which is usually a quarter of its bounding box, so
    evaluating the rest is pure waste — and the segment loop is the dominant
    cost of building a strut lattice.

    Beyond ``margin`` the returned distance is only an upper bound; see
    :func:`_tiled_edges`. Thresholding this against a radius — constant, or
    graded from the optimizer's density — is the whole rasterization.
    """
    dims = tuple(int(v) for v in shape)
    if mask is None:
        axes = _voxel_axes(dims, cell_size, origin, 1.0)
        unit = tuple(np.mod(axis, 1.0) for axis in axes)
        out_shape: tuple[int, ...] = dims
    else:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != dims:
            raise ValueError("Strut distance mask must match the block shape.")
        indices = np.nonzero(selected)
        pitch = max(float(cell_size), 1e-9)
        unit = tuple(
            np.mod(
                (indices[axis].astype(float) + float(origin[axis]) + 0.5) / pitch,
                1.0,
            )
            for axis in range(3)
        )
        out_shape = (int(indices[0].size),)

    edges = _tiled_edges(family_key, margin)
    best = np.full((2,) + out_shape, np.inf, dtype=float)
    for start, end in edges:
        segment = end - start
        length_sq = float(np.dot(segment, segment))
        if length_sq <= 1e-18:
            continue
        target = best[0 if int(np.count_nonzero(np.abs(segment) > 1e-12)) == 1 else 1]
        # Broadcast the projection out of the three 1-D axes rather than
        # materializing a (*shape, 3) coordinate array; on a recovery grid that
        # array is the single largest allocation in the whole build.
        projection = (
            (unit[0] - start[0]) * segment[0]
            + (unit[1] - start[1]) * segment[1]
            + (unit[2] - start[2]) * segment[2]
        ) / length_sq
        projection = np.clip(projection, 0.0, 1.0)
        distance_sq = np.zeros(out_shape, dtype=float)
        for axis in range(3):
            delta = (unit[axis] - start[axis]) - projection * segment[axis]
            distance_sq = distance_sq + delta * delta
        np.minimum(target, distance_sq, out=target)
    return np.sqrt(best)


def strut_unit_cell_distance(family_key: str, samples: int) -> np.ndarray:
    """Distance stack over exactly one periodic cell, on ``samples^3`` voxels."""
    count = max(2, int(samples))
    return strut_distance_field((count, count, count), family_key, float(count))


def strut_occupancy(
    distance: np.ndarray,
    radius: np.ndarray | float,
    voxels_per_cell: float,
) -> np.ndarray:
    """Threshold axial and diagonal distances into a solid mask.

    Radii are fractions of cell pitch and may vary spatially. Use separate
    sub-voxel radius floors for axial and diagonal members; the floors keep
    unresolved members alive without thickening already resolved members.
    """
    pitch = max(float(voxels_per_cell), 1e-9)
    axial = distance[0] <= np.maximum(radius, RASTER_ALLOWANCE_AXIAL / pitch)
    diagonal = distance[1] <= np.maximum(radius, RASTER_ALLOWANCE_DIAGONAL / pitch)
    return axial | diagonal


def strut_raster_margin(
    maximum_radius: float,
    voxels_per_cell: float,
) -> float:
    """Largest distance a threshold can reach, for pruning the segment set."""
    return float(maximum_radius) + RASTER_ALLOWANCE_AXIAL / max(
        float(voxels_per_cell), 1e-9
    )


def strut_network(
    family_key: str,
    cell_counts: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Tile a strut family into node coordinates and node-index members.

    Coordinates are fractional over the whole tiled block, so the result maps
    onto a voxel grid or onto model units with one scale. Coincident nodes are
    merged, which is what makes the network a connected truss rather than a
    pile of disjoint segments — the truss sizing and the analytic CAD path both
    depend on it.
    """
    edges = strut_edges(family_key)
    counts = np.maximum(1, np.asarray(cell_counts, dtype=int))
    span = counts.astype(float)

    nodes: list[np.ndarray] = []
    node_ids: dict[tuple[int, int, int], int] = {}
    members: set[tuple[int, int]] = set()

    def node_index(point: np.ndarray) -> int:
        # Quantize before hashing: the same corner reached from two cells must
        # be one node or the truss silently comes apart at every cell face.
        key = tuple(int(round(float(value) * 1_000_000)) for value in point)
        index = node_ids.get(key)
        if index is None:
            index = len(nodes)
            node_ids[key] = index
            nodes.append(np.asarray(point, dtype=float))
        return index

    for ix in range(int(counts[0])):
        for iy in range(int(counts[1])):
            for iz in range(int(counts[2])):
                offset = np.asarray((ix, iy, iz), dtype=float)
                for start, end in edges:
                    a = node_index((start + offset) / span)
                    b = node_index((end + offset) / span)
                    if a != b:
                        members.add((min(a, b), max(a, b)))

    return (
        np.asarray(nodes, dtype=float).reshape((-1, 3)),
        np.asarray(sorted(members), dtype=int).reshape((-1, 2)),
    )
