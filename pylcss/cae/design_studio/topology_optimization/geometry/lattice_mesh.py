# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Conformal mesh lattices: struts on the edges of a volume mesh.

The struts follow a tetrahedral or hexahedral mesh of the part instead of a
periodic cell, so the lattice conforms to the part's surface and, with a
graded mesh, its strut length follows the mesh size. Two sources:

* automatic: body-centred cubic points inside the part and Poisson-disk
  points on its surface, Delaunay-tetrahedralized; the surface points are
  moved inward so boundary struts lie tangent to the surface inside the part;
* a volume mesh file read with meshio (tetrahedra, hexahedra, wedges,
  pyramids, linear or quadratic). Its edges become struts, or a strut cell is
  mapped into every hexahedron (:func:`conformal_hex_beam_lattice`).

The strut radius is calibrated on the network's own distance field, like the
Voronoi foam, so the delivered density is what was asked for.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any

import numpy as np

from .lattice_cad import BeamLattice

#: Strut length per volume of the body-centred cubic Delaunay mesh, times the
#: cell size squared: per cube 8 half-diagonals of sqrt(3)/2 and 3 axis edges
#: of 1, per site, times two sites.
MESH_LATTICE_STRUT_LENGTH_DENSITY = 2.0 * (4.0 * math.sqrt(3.0) / 2.0 + 3.0)
MAXIMUM_MESH_LATTICE_STRUTS = 400_000
MESH_EDGE_CELL = "Mesh edges"

_CELL_EDGES: dict[str, tuple[tuple[int, int], ...]] = {
    "tetra": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "hexahedron": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                   (0, 4), (1, 5), (2, 6), (3, 7)),
    "wedge": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "pyramid": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
}
#: Quadratic cells list their corner nodes first in meshio's ordering.
_BASE_TYPE = {
    "tetra": "tetra", "tetra10": "tetra",
    "hexahedron": "hexahedron", "hexahedron20": "hexahedron", "hexahedron27": "hexahedron",
    "wedge": "wedge", "wedge15": "wedge", "wedge18": "wedge",
    "pyramid": "pyramid", "pyramid13": "pyramid", "pyramid14": "pyramid",
}
_CORNERS = {"tetra": 4, "hexahedron": 8, "wedge": 6, "pyramid": 5}


def _unique_edges(edges: np.ndarray) -> np.ndarray:
    edges = np.sort(np.asarray(edges, dtype=np.int64).reshape((-1, 2)), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)


def read_volume_mesh(path: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Points and corner-node volume cells, by base type, of a mesh file."""
    import meshio

    source = str(path or "").strip()
    if not source or not os.path.isfile(source):
        raise ValueError(f"The mesh file {source!r} does not exist.")
    try:
        mesh = meshio.read(source)
    except Exception as exc:  # meshio raises many types for unreadable files
        raise ValueError(f"Could not read the mesh file {os.path.basename(source)}: {exc}") from exc
    cells: dict[str, list[np.ndarray]] = {}
    for block in mesh.cells:
        base = _BASE_TYPE.get(block.type)
        if base is None:
            continue
        cells.setdefault(base, []).append(np.asarray(block.data, dtype=np.int64)[:, :_CORNERS[base]])
    if not cells:
        raise ValueError(
            f"{os.path.basename(source)} has no volume cells (tetrahedra, hexahedra, wedges or "
            "pyramids). A mesh lattice needs a volume mesh, not a surface."
        )
    points = np.asarray(mesh.points, dtype=float)
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    return points[:, :3], {key: np.vstack(value) for key, value in cells.items()}


def volume_mesh_edges(cells: dict[str, np.ndarray]) -> np.ndarray:
    """Unique edges of all volume cells."""
    parts = []
    for base, block in cells.items():
        pairs = np.asarray(_CELL_EDGES[base], dtype=np.int64)
        parts.append(block[:, pairs].reshape((-1, 2)))
    return _unique_edges(np.vstack(parts))


def _compact(points: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(edges)
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return points[used], remap[edges]


def _sdf_sampler(axes, envelope_sdf, lower, upper):
    """Positive-inside distance at arbitrary points: the envelope grid, or the box."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if envelope_sdf is None:
        def box(points):
            points = np.asarray(points, dtype=float).reshape((-1, 3))
            return np.min(np.minimum(points - lower, upper - points), axis=1)
        return box
    from scipy.interpolate import RegularGridInterpolator

    interpolator = RegularGridInterpolator(
        tuple(np.asarray(a, dtype=float) for a in axes), np.asarray(envelope_sdf, dtype=np.float32),
        bounds_error=False, fill_value=None,
    )

    def grid(points):
        return np.asarray(interpolator(np.asarray(points, dtype=float).reshape((-1, 3))), dtype=float)
    return grid


def _surface_samples(axes, envelope_sdf, lower, upper, spacing_target):
    """Points on the part surface and their outward normals."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if envelope_sdf is None:
        points, normals = [], []
        for axis in range(3):
            others = [d for d in range(3) if d != axis]
            grids = [np.linspace(lower[d], upper[d], max(2, int(round((upper[d] - lower[d]) / spacing_target)) + 1))
                     for d in others]
            a, b = np.meshgrid(*grids, indexing="ij")
            for side, value in ((-1.0, lower[axis]), (1.0, upper[axis])):
                face = np.empty((a.size, 3))
                face[:, axis] = value
                face[:, others[0]] = a.ravel()
                face[:, others[1]] = b.ravel()
                normal = np.zeros((a.size, 3))
                normal[:, axis] = side
                points.append(face)
                normals.append(normal)
        return np.vstack(points), np.vstack(normals)
    from skimage.measure import marching_cubes

    step = tuple(float(np.mean(np.diff(np.asarray(a, dtype=float)))) for a in axes)
    vertices, _, normals, _ = marching_cubes(np.asarray(envelope_sdf, dtype=np.float32), 0.0, spacing=step)
    vertices = vertices + np.array([float(a[0]) for a in axes])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return vertices, normals / np.maximum(lengths, 1e-12)


def _poisson_disk(points: np.ndarray, radius: float, seed: int) -> np.ndarray:
    """Indices of a maximal subset of ``points`` at least ``radius`` apart."""
    if not len(points):
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(points))
    cell = radius / math.sqrt(3.0)
    keys = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
    occupied: dict[tuple[int, int, int], int] = {}
    accepted: list[int] = []
    radius_sq = radius * radius
    span = 2
    offsets = [(i, j, k) for i in range(-span, span + 1) for j in range(-span, span + 1) for k in range(-span, span + 1)]
    for index in order:
        key = tuple(int(value) for value in keys[index])
        if key in occupied:
            continue
        point = points[index]
        clear = True
        for di, dj, dk in offsets:
            other = occupied.get((key[0] + di, key[1] + dj, key[2] + dk))
            if other is not None:
                delta = points[other] - point
                if float(delta @ delta) < radius_sq:
                    clear = False
                    break
        if clear:
            occupied[key] = int(index)
            accepted.append(int(index))
    return np.asarray(sorted(accepted), dtype=np.int64)


def conformal_tet_lattice(
    lower: np.ndarray,
    upper: np.ndarray,
    pitch: float,
    *,
    axes=None,
    envelope_sdf: np.ndarray | None = None,
    inset: float = 0.0,
    seed: int = 42,
    unit: str = "millimeter",
) -> BeamLattice:
    """Struts on the edges of a boundary-conforming tetrahedral mesh of cell size ``pitch``.

    Interior points form a body-centred cubic lattice of cube ``pitch``; its
    Delaunay mesh has congruent tetrahedra with edges of ``pitch`` and
    ``sqrt(3)/2 pitch``. Surface points, ``0.85 pitch`` apart, are moved
    ``inset`` inward. Tetrahedra outside the part and slivers are dropped.
    """
    from scipy.spatial import Delaunay

    lower = np.asarray(lower, dtype=float)[:3]
    upper = np.asarray(upper, dtype=float)[:3]
    a = float(pitch)
    if not a > 0.0 or np.any(upper <= lower):
        raise ValueError("A conformal mesh lattice needs a positive cell size and part extent.")
    sdf = _sdf_sampler(axes, envelope_sdf, lower, upper)

    counts = np.floor((upper - lower) / a).astype(int) + 1
    estimated = 2 * int(np.prod(counts + 1))
    if estimated * 7 > MAXIMUM_MESH_LATTICE_STRUTS:
        raise ValueError(
            f"A {a:g} mm conformal mesh lattice would need about {estimated * 7:,} struts, above the "
            f"{MAXIMUM_MESH_LATTICE_STRUTS:,} limit. Use a larger cell size."
        )
    corner = [lower[d] + a * np.arange(-1, counts[d] + 2) for d in range(3)]
    grid = np.stack(np.meshgrid(*corner, indexing="ij"), axis=-1).reshape((-1, 3))
    bcc = np.vstack((grid, grid + 0.5 * a))
    interior = bcc[sdf(bcc) >= 0.45 * a]

    surface, normals = _surface_samples(axes, envelope_sdf, lower, upper, 0.5 * a)
    keep = _poisson_disk(surface, 0.85 * a, seed)
    surface, normals = surface[keep], normals[keep]
    if inset > 0.0 and len(surface):
        moved = surface - inset * normals
        # Orient by the field, not the normal convention: keep whichever side is inside.
        flipped = surface + inset * normals
        surface = np.where((sdf(moved) >= sdf(flipped))[:, None], moved, flipped)

    points = np.vstack((interior, surface))
    if len(points) < 5:
        raise ValueError("The part is too small for a conformal mesh lattice of this cell size.")
    tets = Delaunay(points).simplices
    corners = points[tets]
    centroid_inside = sdf(corners.mean(axis=1)) > 0.0
    edge_vectors = corners[:, [1, 2, 3, 2, 3, 3]] - corners[:, [0, 0, 0, 1, 1, 2]]
    rms_edge = np.sqrt(np.mean(np.sum(edge_vectors ** 2, axis=2), axis=1))
    volume = np.abs(np.einsum("ij,ij->i", edge_vectors[:, 0], np.cross(edge_vectors[:, 1], edge_vectors[:, 2]))) / 6.0
    quality = 6.0 * math.sqrt(2.0) * volume / np.maximum(rms_edge ** 3, 1e-30)  # 1 for a regular tetrahedron
    tets = tets[centroid_inside & (quality > 0.08)]
    if not len(tets):
        raise ValueError("No tetrahedron of the conformal mesh lattice lies inside the part.")
    edges = _unique_edges(tets[:, [0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 3, 3]].reshape((-1, 2, 6)).transpose(0, 2, 1))
    midpoints = 0.5 * (points[edges[:, 0]] + points[edges[:, 1]])
    edges = edges[sdf(midpoints) > -0.25 * a]
    nodes, beams = _compact(points, edges)
    return BeamLattice(nodes=nodes, beams=beams, radii=np.full((len(beams), 2), 1e-3), unit=unit,
                       family="mesh_lattice", source="Conformal body-centred cubic tetrahedra")


def file_mesh_lattice(path: str, cell: str = MESH_EDGE_CELL, *, unit: str = "millimeter") -> BeamLattice:
    """Struts from a volume mesh file: its edges, or a strut cell in every hexahedron."""
    points, cells = read_volume_mesh(path)
    name = os.path.basename(str(path))
    if str(cell or MESH_EDGE_CELL) == MESH_EDGE_CELL:
        nodes, beams = _compact(points, volume_mesh_edges(cells))
        return BeamLattice(nodes=nodes, beams=beams, radii=np.full((len(beams), 2), 1e-3), unit=unit,
                           family="mesh_lattice", source=f"Edges of {name}")
    hexes = cells.get("hexahedron")
    if hexes is None or not len(hexes):
        raise ValueError(f"Mapping a strut cell into the mesh needs hexahedra; {name} has none.")
    from .lattice_conformal import conformal_hex_beam_lattice

    lattice = conformal_hex_beam_lattice(hexes, points, cell, radius=1e-3, unit=unit)
    return BeamLattice(nodes=lattice.nodes, beams=lattice.beams, radii=lattice.radii, unit=unit,
                       family="mesh_lattice", source=f"{cell} mapped into the hexahedra of {name}")


_MESH_LATTICE_CACHE: dict[str, Any] = {}


def _digest(array: np.ndarray | None) -> str:
    if array is None:
        return "box"
    sample = np.ascontiguousarray(np.asarray(array)[::5, ::5, ::5], dtype=np.float32)
    return hashlib.sha1(sample.tobytes()).hexdigest()


def mesh_lattice_level_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    pitch: float,
    thickness: float,
    relative: np.ndarray | float | None,
    *,
    nominal_density: float = 0.2,
    mesh_path: str = "",
    mesh_cell: str = MESH_EDGE_CELL,
    envelope_sdf: np.ndarray | None = None,
    fillet_radius: float = 0.0,
    seed: int = 42,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Positive-inside distance field of a conformal mesh lattice, calibrated to ``relative``.

    ``nominal_density`` sizes the inward offset of the automatic surface
    nodes, so the network is the same for every density it is calibrated to.
    """
    from .lattice_conformal import _calibrated_network_level, network_export_record

    lo = np.asarray(lower, dtype=float)[:3]
    hi = np.asarray(upper, dtype=float)[:3]
    vol = float(np.prod(np.maximum(hi - lo, 1e-9)))
    spacing = max(float(np.max([np.mean(np.diff(np.asarray(a, dtype=float))) if len(a) > 1 else 0.0
                                for a in axes])), 1e-9)
    path = str(mesh_path or "").strip()
    stamp = os.path.getmtime(path) if path and os.path.isfile(path) else 0.0
    estimated_radius = max(
        math.sqrt(max(float(nominal_density), 1e-4) / (math.pi * MESH_LATTICE_STRUT_LENGTH_DENSITY)) * float(pitch),
        0.5 * float(thickness),
    )
    key = (
        tuple((len(a), float(a[0]) if len(a) else 0.0, float(a[-1]) if len(a) else 0.0) for a in axes),
        tuple(lo.round(9)), tuple(hi.round(9)), round(float(pitch), 9), path, stamp, str(mesh_cell),
        round(estimated_radius, 9), int(seed), _digest(envelope_sdf),
    )
    cached = _MESH_LATTICE_CACHE.get("entry")
    if cached is None or cached["key"] != key:
        if path:
            lattice = file_mesh_lattice(path, mesh_cell)
            inside = np.all((lattice.nodes >= lo - 0.05 * (hi - lo)) & (lattice.nodes <= hi + 0.05 * (hi - lo)), axis=1)
            if not np.any(inside):
                raise ValueError(
                    "No node of the lattice mesh lies within the part's bounding box. "
                    "Check that the mesh uses the same model coordinates and units."
                )
        else:
            lattice = conformal_tet_lattice(lo, hi, pitch, axes=axes, envelope_sdf=envelope_sdf,
                                            inset=estimated_radius, seed=seed)
        if len(lattice.beams) > MAXIMUM_MESH_LATTICE_STRUTS:
            raise ValueError(
                f"The mesh lattice has {len(lattice.beams):,} struts, above the "
                f"{MAXIMUM_MESH_LATTICE_STRUTS:,} limit. Use a coarser mesh or a larger cell size."
            )
        cached = {"key": key, "lattice": lattice, "dist": None, "band": 0.0}
        _MESH_LATTICE_CACHE["entry"] = cached
    lattice = cached["lattice"]
    dist, radius_field = _calibrated_network_level(
        axes, lattice, cached, vol, spacing, thickness, relative,
        fillet_radius=fillet_radius, envelope_sdf=envelope_sdf, name="mesh lattice",
    )
    if report is not None:
        lengths = lattice.lengths
        report.update({
            "mesh_lattice_source": lattice.source,
            "mesh_lattice_nodes": int(len(lattice.nodes)),
            "mesh_lattice_struts": int(len(lattice.beams)),
            "mesh_lattice_mean_strut_length_mm": float(np.mean(lengths)) if len(lengths) else 0.0,
            "mesh_lattice_strut_diameter_mm": float(2.0 * np.mean(radius_field)),
            "mesh_lattice_radius_calibration": "Sorted distances of this network's own samples",
            "_network": network_export_record(lattice, axes, radius_field),
        })
    return (np.asarray(radius_field, dtype=np.float32) - dist).astype(np.float32)


__all__ = [
    "MAXIMUM_MESH_LATTICE_STRUTS",
    "MESH_EDGE_CELL",
    "MESH_LATTICE_STRUT_LENGTH_DENSITY",
    "conformal_tet_lattice",
    "file_mesh_lattice",
    "mesh_lattice_level_field",
    "read_volume_mesh",
    "volume_mesh_edges",
]
