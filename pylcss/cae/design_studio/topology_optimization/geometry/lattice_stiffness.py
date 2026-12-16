# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Effective stiffness of a lattice infill's cell, relative to its solid.

Periodic families are homogenized on one period of the cell at the delivered
density. Stochastic families have no period, so a periodic statistical volume
element with the same statistics stands in for them: a spinodoid built only
from waves that fit the box, a Voronoi foam of periodically tiled seeds, the
body-centred cubic tetrahedral cell of the automatic mesh lattice. All moduli
are fractions of the solid's Young's modulus (the infill carries no material),
for a solid Poisson ratio of 0.3, and in the lattice's own axes.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from ..manufacturing import lattice_families as families
from ..manufacturing.homogenization import homogenize_cell
from ..manufacturing.structures import ManufacturingStructureOptions

SOLID_POISSON = 0.3
_CACHE: dict[tuple, dict[str, Any]] = {}


def _occupancy_for_density(level: np.ndarray, voxel: float, relative: float) -> np.ndarray:
    """Partial-volume occupancy of ``level > 0``, shifted so its mean is ``relative``."""
    level = np.asarray(level, dtype=float)

    def occupancy(shift: float) -> np.ndarray:
        return np.clip((level + shift) / voxel + 0.5, 0.0, 1.0)

    lo, hi = -float(np.max(np.abs(level))) - voxel, float(np.max(np.abs(level))) + voxel
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.mean(occupancy(mid))) < relative:
            lo = mid
        else:
            hi = mid
    return occupancy(0.5 * (lo + hi))


def _periodic_segment_level(nodes: np.ndarray, beams: np.ndarray, period: np.ndarray, samples: int,
                            band: float) -> np.ndarray:
    """Minus the distance to a periodic strut network on one period box, up to ``band``."""
    from .lattice_conformal import _segment_distance_field

    axes = tuple((np.arange(samples) + 0.5) / samples * period[d] for d in range(3))
    used = np.unique(beams)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes, beams = np.asarray(nodes, dtype=float)[used], remap[beams]
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float) * period
    tiled_nodes = np.vstack([nodes + shift for shift in shifts])
    tiled_beams = np.vstack([beams + index * len(nodes) for index in range(len(shifts))])
    dist = _segment_distance_field(axes, tiled_nodes, tiled_beams, float(band))
    return -np.where(np.isfinite(dist), dist, float(band)).astype(float)


def _periodic_spinodoid_level(theta_deg, relative, samples_per_cell=12, seed=42):
    """Spinodoid of waves ``k = 2 pi n / L`` that fit a box of ``m`` cells exactly."""
    theta = np.clip(np.asarray(theta_deg, dtype=float), 0.0, 90.0)
    active = theta > 1e-6
    if not np.any(active):
        raise ValueError("A spinodoid needs at least one cone angle above 0 degrees.")
    for cells in (3, 4):
        reach = int(math.ceil(cells * 1.15))
        vectors = np.array([v for v in itertools.product(range(-reach, reach + 1), repeat=3)
                            if 0.85 * cells <= math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) <= 1.15 * cells], dtype=float)
        # One of each +-n pair: cos(k.x + phi) covers both.
        vectors = vectors[(vectors[:, 0] > 0) | ((vectors[:, 0] == 0) & ((vectors[:, 1] > 0) | ((vectors[:, 1] == 0) & (vectors[:, 2] > 0))))]
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        keep = np.zeros(len(unit), dtype=bool)
        for axis in range(3):
            if active[axis]:
                keep |= np.abs(unit[:, axis]) >= math.cos(math.radians(theta[axis]))
        if int(np.count_nonzero(keep)) >= 6:
            break
    else:
        raise ValueError("The spinodoid cone angles are too narrow for a periodic stiffness sample.")
    vectors = vectors[keep]
    n = samples_per_cell * cells
    x = (np.arange(n) + 0.5) / n
    phases = np.random.default_rng(int(seed)).uniform(0.0, 2.0 * math.pi, len(vectors))
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    field = np.zeros((n, n, n))
    for vector, phase in zip(vectors, phases):
        field += np.cos(2.0 * math.pi * (grid @ vector) + phase)
    field /= math.sqrt(len(vectors) / 2.0)
    threshold = float(np.quantile(field, relative))
    # Positive inside, roughly in cell units: the field has unit variance and
    # gradient about 2 pi m per box, so divide by that.
    level = (threshold - field) / (2.0 * math.pi * cells)
    return level, 1.0 / n, f"periodic spinodoid, {len(vectors)} waves, {cells} cells across"


def _periodic_voronoi_level(relative, cells=2, samples_per_cell=12, seed=42):
    """Voronoi foam of ``cells^3`` seeds tiled periodically, one per cell volume."""
    from scipy.spatial import Voronoi

    rng = np.random.default_rng(int(seed))
    period = float(cells)
    count = cells ** 3
    seeds = rng.random((count, 3)) * period
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float) * period
    for _ in range(2):  # Lloyd steps on the periodic tessellation
        tiled = np.vstack([seeds + shift for shift in shifts])
        vor = Voronoi(tiled)
        centre = 13 * count  # shift (0, 0, 0) is index 13
        new = seeds.copy()
        for i in range(count):
            region = vor.regions[vor.point_region[centre + i]]
            if region and -1 not in region:
                new[i] = np.mod(vor.vertices[region].mean(axis=0), period)
        seeds = new
    tiled = np.vstack([seeds + shift for shift in shifts])
    vor = Voronoi(tiled)
    centre = 13 * count
    edges = set()
    for (p, q), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        if not (centre <= p < centre + count or centre <= q < centre + count) or -1 in ridge:
            continue
        for a, b in zip(ridge, ridge[1:] + ridge[:1]):
            edges.add((min(a, b), max(a, b)))
    beams = np.array(sorted(edges), dtype=np.int64)
    n = samples_per_cell * cells
    level = _periodic_segment_level(vor.vertices, beams, np.full(3, period), n, 0.6)
    return level, period / n, f"periodic Voronoi foam, {count} seeds"


def _periodic_bcc_tet_level(samples=24):
    """The automatic mesh lattice's interior: body-centred cubic Delaunay edges."""
    corner = np.zeros(3)
    centre = np.full(3, 0.5)
    nodes = [corner, centre]
    segments = []
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 1.0
        segments += [(corner, corner + step), (centre, centre + step)]
    for sign in itertools.product((-0.5, 0.5), repeat=3):
        segments.append((centre, centre + np.array(sign)))
    nodes = np.array([point for segment in segments for point in segment])
    beams = np.arange(len(nodes)).reshape((-1, 2))
    level = _periodic_segment_level(nodes, beams, np.ones(3), samples, 0.6)
    return level, 1.0 / samples, "body-centred cubic tetrahedral cell"


def _periodic_family_level(options: ManufacturingStructureOptions, relative: float, samples: int):
    """One period of a periodic family, sampled with cubic voxels."""
    from .geometry_lattice import _lattice_level

    family = options.family
    if family.is_prismatic:
        from .lattice_fields import _PRISMATIC_PERIODS

        p1, p2 = _PRISMATIC_PERIODS[family.base]
        axis = str(getattr(options, "extrusion_axis", "Z") or "Z").upper()
        in_plane = {"Z": (0, 1), "X": (1, 2), "Y": (2, 0)}[axis]
        period = np.ones(3)
        period[in_plane[0]], period[in_plane[1]] = p1, p2
        period[{"Z": 2, "X": 0, "Y": 1}[axis]] = 4.0 / samples
    else:
        period = np.ones(3)
    voxel = float(np.min(period[period > 4.0 / samples + 1e-12])) / samples
    counts = np.maximum(np.rint(period / voxel).astype(int), 4)
    axes = tuple((np.arange(counts[d]) + 0.5) / counts[d] * period[d] for d in range(3))
    cell = ManufacturingStructureOptions(
        mode=family.key, cell_size_voxels=1.0 / voxel, member_thickness_voxels=0.01,
        target_relative_density=float(relative), variable_density=False,
        extrusion_axis=getattr(options, "extrusion_axis", "Z"),
    )
    spacing = np.array([period[d] / counts[d] for d in range(3)])
    level = _lattice_level(axes, np.zeros(3), 1.0, 1e-4, cell, float(relative), None, spacing,
                           upper=period, spacing=spacing)
    return np.asarray(level, dtype=float), float(np.mean(spacing)), "one period of the cell"


def effective_stiffness(options: ManufacturingStructureOptions, relative: float, *, samples: int = 24) -> dict[str, Any]:
    """Effective elastic constants of the infill's cell at ``relative``, as fractions of the solid."""
    family = options.family
    if family is None:
        raise ValueError("Choose a supported lattice family.")
    rho = float(relative)
    if not 0.0 < rho < 1.0:
        raise ValueError("Effective stiffness needs a relative density between 0 and 1.")
    theta = tuple(float(getattr(options, f"spinodoid_theta_{a}", 90.0)) for a in "xyz")
    key = (family.key, round(rho, 4), getattr(options, "extrusion_axis", "Z"), theta,
           str(getattr(options, "mesh_lattice_file", "") or ""), int(samples))
    if key in _CACHE:
        return dict(_CACHE[key])
    if family.is_mesh_lattice and str(getattr(options, "mesh_lattice_file", "") or "").strip():
        raise ValueError("A mesh lattice read from a file has no periodic cell to homogenize.")
    if family.is_spinodoid:
        level, voxel, cell = _periodic_spinodoid_level(theta, rho, 10)
    elif family.is_voronoi:
        level, voxel, cell = _periodic_voronoi_level(rho, samples_per_cell=max(8, samples // 2))
    elif family.is_mesh_lattice:
        level, voxel, cell = _periodic_bcc_tet_level(samples)
    else:
        level, voxel, cell = _periodic_family_level(options, rho, samples)
    occupancy = _occupancy_for_density(level, voxel, rho)
    result = homogenize_cell(occupancy, young=1.0, poisson=SOLID_POISSON)
    constants = result.engineering_constants()
    report = {
        "cell": cell,
        "voxels": list(occupancy.shape),
        "relative_density": float(np.mean(occupancy)),
        "solid_poisson": SOLID_POISSON,
        "ex_relative": float(constants.ex),
        "ey_relative": float(constants.ey),
        "ez_relative": float(constants.ez),
        "gxy_relative": float(constants.gxy),
        "gyz_relative": float(constants.gyz),
        "gzx_relative": float(constants.gzx),
        "nu_xy": float(constants.nu_xy),
        "young_isotropic_relative": float(result.young_isotropic),
        "universal_anisotropy": float(constants.universal_anisotropy),
        "method": "Periodic voxel homogenization (Andreassen & Andreasen 2014)",
    }
    if family.is_spinodoid or family.is_voronoi:
        # One sample of a random structure: the spread between directions a
        # statistically isotropic sample shows is its sampling error.
        report["stochastic_sample"] = True

    if len(_CACHE) > 64:
        _CACHE.clear()
    _CACHE[key] = report
    return dict(report)


__all__ = ["SOLID_POISSON", "effective_stiffness"]
