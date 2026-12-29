# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Size of the walls and struts of a unit cell for a relative density.

Lengths are fractions of the cell size. Each size is read from the distances (or
level-set values) at points that are spread evenly over one cell, so that the
overlap of struts at a node is counted once, as in the finished geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numba import njit, prange

from .lattice_families import FAMILIES, LatticeFamily
from .prismatic_cells import half_wall
from .spinodoid import mean_chord
from .strut_cells import surrounding_struts

#: Points per cell for a calibration. The density of a cell is then exact to about 0.5 %.
CALIBRATION_POINTS = 200_000

#: Strut length per volume of an irregular network, times the cell size squared. A Voronoi foam of
#: random seeds has 5.83, and moving the seeds to the centers of their cells lowers it to 5.5. The
#: body-centered cubic mesh of a mesh lattice has two nodes per cube, each with four half diagonals of
#: sqrt(3) / 2 and three edges of 1.
STRUT_LENGTH_DENSITY = {"voronoi": 5.5, "mesh": 2.0 * (2.0 * math.sqrt(3.0) + 3.0)}

#: Share of the wall area that may be thinner than the reported thinnest wall.
_THIN_SHARE = 0.02

UNIT_SCALE = (1.0, 1.0, 1.0)


def _rounded(scale: Sequence[float]) -> tuple[float, ...]:
    """Proportions of a cell as a key for the cached curves."""
    return tuple(round(float(value), 4) for value in scale)


@lru_cache(maxsize=1)
def _cell_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of a low-discrepancy sequence (R3) in the unit cell.

    A regular grid is not usable here: struts lie on its planes of symmetry, so many
    samples have the same distance and the density is wrong by up to 39 %.
    """
    ratio = 1.2207440846057596  # real root of x^4 = x + 1
    index = np.arange(1, CALIBRATION_POINTS + 1, dtype=float)
    return tuple(np.mod(0.5 + index / ratio**power, 1.0) for power in (1, 2, 3))


# -- struts --------------------------------------------------------------------


@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def _nearest_segment_squared(u, v, w, starts, vectors, inverse_squares, scale, out):
    nx, ny, nz = out.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x, y, z = u[i, j, k] * scale[0], v[i, j, k] * scale[1], w[i, j, k] * scale[2]
                best = np.inf
                for e in range(len(starts)):
                    dx, dy, dz = x - starts[e, 0], y - starts[e, 1], z - starts[e, 2]
                    t = (dx * vectors[e, 0] + dy * vectors[e, 1] + dz * vectors[e, 2]) * inverse_squares[e]
                    t = min(max(t, 0.0), 1.0)
                    dx -= t * vectors[e, 0]
                    dy -= t * vectors[e, 1]
                    dz -= t * vectors[e, 2]
                    best = min(best, dx * dx + dy * dy + dz * dz)
                out[i, j, k] = best


def strut_distance(unit: Sequence[np.ndarray], family_key: str, shape: tuple[int, ...],
                   scale: Sequence[float] = UNIT_SCALE) -> np.ndarray:
    """Distance to the nearest strut centerline, in units of the X cell size.

    ``unit`` holds cell coordinates in [0, 1) that broadcast to ``shape``. ``scale`` is the cell's
    ``(Lx, Ly, Lz) / Lx``: distances in the stretched cell keep the struts round.
    """
    scale = np.asarray(scale, dtype=float)
    edges = surrounding_struts(family_key) * scale
    vectors = edges[:, 1] - edges[:, 0]
    grid = shape if len(shape) == 3 else (*shape, 1, 1)
    coordinates = [np.broadcast_to(np.asarray(value).reshape(np.shape(value) if len(shape) == 3 else grid), grid)
                   for value in unit]
    result = np.empty(grid, dtype=np.float32)
    _nearest_segment_squared(*coordinates, edges[:, 0], vectors, 1.0 / np.sum(vectors**2, axis=1), scale, result)
    return np.sqrt(result, out=result).reshape(shape)


@lru_cache(maxsize=128)
def _strut_radius_curve(family_key: str, scale: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    distances = strut_distance(_cell_points(), family_key, (CALIBRATION_POINTS,), scale)
    fractions = np.linspace(0.001, 0.95, 512)
    return fractions, np.quantile(distances, fractions)


def strut_radius(family_key: str, density, scale: Sequence[float] = UNIT_SCALE) -> np.ndarray:
    """Strut radius, in units of the X cell size, of a cell with this relative density."""
    fractions, radii = _strut_radius_curve(family_key, _rounded(scale))
    return np.interp(np.clip(density, fractions[0], fractions[-1]), fractions, radii).astype(np.float32)


# -- surface-based cells -------------------------------------------------------


def _tpms_values(family_key: str) -> np.ndarray:
    return FAMILIES[family_key].implicit(*(2.0 * math.pi * axis for axis in _cell_points()))


def tpms_amplitude(family_key: str) -> float:
    """Root mean square of the level-set function over a cell."""
    return float(np.std(_tpms_values(family_key)))


def _tpms_gradient(family_key: str, scale: Sequence[float]) -> np.ndarray:
    """Length of the gradient of the level-set function per X cell size."""
    implicit = FAMILIES[family_key].implicit
    phases = [2.0 * math.pi * axis for axis in _cell_points()]
    step = 2.0 * math.pi * 1e-3
    total = np.zeros(CALIBRATION_POINTS)
    for axis in range(3):
        ahead, behind = list(phases), list(phases)
        ahead[axis] = phases[axis] + step
        behind[axis] = phases[axis] - step
        total += ((implicit(*ahead) - implicit(*behind)) / (2e-3 * scale[axis])) ** 2
    return np.sqrt(total)


@lru_cache(maxsize=64)
def _tpms_level_curve(family_key: str) -> np.ndarray:
    values = _tpms_values(family_key)
    return np.sort(values if FAMILIES[family_key].wall_mode == "skeletal" else np.abs(values))


def tpms_level(family_key: str, density) -> np.ndarray:
    """Level of a TPMS cell: the material is where ``|f|`` (sheet) or ``f`` (network) is below it."""
    curve = _tpms_level_curve(family_key)
    return np.interp(density, (np.arange(len(curve)) + 0.5) / len(curve), curve)


@lru_cache(maxsize=64)
def _even_wall_curve(family_key: str, scale: tuple[float, float, float]) -> np.ndarray:
    gradient = _tpms_gradient(family_key, scale)
    return np.sort(np.abs(_tpms_values(family_key)) / np.maximum(gradient, GRADIENT_FLOOR * np.median(gradient)))


#: Smallest gradient, as a share of the median, that divides a level-set value. The gradient is
#: zero at the center lines of the pores.
GRADIENT_FLOOR = 0.15


def even_wall_half_thickness(family_key: str, density, scale: Sequence[float] = UNIT_SCALE) -> np.ndarray:
    """Half thickness of a TPMS sheet whose wall is equally thick everywhere, in X cell sizes."""
    curve = _even_wall_curve(family_key, _rounded(scale))
    return np.interp(density, (np.arange(len(curve)) + 0.5) / len(curve), curve)


@lru_cache(maxsize=64)
def _steep_gradient(family_key: str, scale: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Density, and the gradient that only a small share of the wall surface exceeds."""
    level, gradient = np.abs(_tpms_values(family_key)), _tpms_gradient(family_key, scale)
    order = np.argsort(level)
    densities = np.linspace(0.02, 0.9, 45)
    band = CALIBRATION_POINTS // 100
    centers = (densities * CALIBRATION_POINTS).astype(int)
    steep = [np.quantile(gradient[order[max(center - band, 0):center + band]], 1.0 - _THIN_SHARE)
             for center in centers]
    return densities, np.asarray(steep)


@lru_cache(maxsize=16)
def _neck_profile(family_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Radius of a ball at a neck, and the highest level-set value inside that ball."""
    family = FAMILIES[family_key]
    x, y, z = _cell_points()
    height, turn = 2.0 * z[:2000] - 1.0, 2.0 * math.pi * x[:2000]
    side = np.sqrt(1.0 - height**2)
    directions = np.stack((side * np.cos(turn), side * np.sin(turn), height))
    radii = np.linspace(0.0, 0.5, 201)
    points = np.asarray(family.neck)[:, None, None] + directions[:, :, None] * radii
    highest = np.max(family.implicit(*(2.0 * math.pi * points)), axis=0)
    return radii, np.maximum.accumulate(highest)


def _neck_diameter(family_key: str, density: float) -> float:
    """Diameter of the narrowest neck of a TPMS network: the largest ball that fits into it."""
    radii, highest = _neck_profile(family_key)
    return 2.0 * float(np.interp(float(tpms_level(family_key, density)), highest, radii))


@lru_cache(maxsize=16)
def lowest_density(family_key: str) -> float:
    """Relative density at which the nodes of a TPMS network lose contact; 0 for other cells."""
    family = FAMILIES[family_key]
    if family.neck is None:
        return 0.0
    level = float(family.implicit(*(np.asarray(2.0 * math.pi * value) for value in family.neck)))
    return float(np.mean(_tpms_level_curve(family_key) < level))


def cell_levels(family_key: str, samples: int) -> np.ndarray:
    """Level of one cubic cell on ``samples`` voxels per edge; its material has the lowest levels."""
    family = FAMILIES[family_key]
    axis = (np.arange(samples) + 0.5) / samples
    unit = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
    if family.is_strut:
        return strut_distance(unit, family_key, (samples,) * 3)
    values = family.implicit(*(2.0 * math.pi * value for value in unit))
    return values if family.wall_mode == "skeletal" else np.abs(values)


# -- all families --------------------------------------------------------------


def thinnest_member(family: LatticeFamily, density: float, scale: Sequence[float] = UNIT_SCALE,
                    *, even_walls: bool = False) -> float:
    """Thinnest wall or strut of a cell, in units of the X cell size.

    A strut has one diameter. The wall of a TPMS sheet varies; only 2 % of it is thinner than the
    returned value. A TPMS network is thinnest at its necks. A spinodoid is random, so its mean chord
    is used.
    """
    rho = float(np.clip(density, 1e-4, 1.0))
    if family.is_strut:
        return 2.0 * float(strut_radius(family.key, rho, scale))
    if family.kind in STRUT_LENGTH_DENSITY:
        return 2.0 * math.sqrt(rho / (math.pi * STRUT_LENGTH_DENSITY[family.kind]))
    if family.is_spinodoid:
        return mean_chord(min(rho, 1.0 - 1e-6))
    if family.is_prismatic:
        return 2.0 * float(half_wall(family.base, rho)) * min(scale)
    if family.wall_mode == "skeletal":
        return _neck_diameter(family.key, rho) * min(scale)
    if even_walls:
        return 2.0 * float(even_wall_half_thickness(family.key, rho, scale))
    densities, steep = _steep_gradient(family.key, _rounded(scale))
    return 2.0 * float(tpms_level(family.key, rho)) / float(np.interp(rho, densities, steep))


@lru_cache(maxsize=256)
def density_for_member(family_key: str, member: float, scale: tuple[float, float, float] = UNIT_SCALE,
                       *, even_walls: bool = False) -> float:
    """Relative density at which the thinnest wall or strut reaches ``member`` cell sizes."""
    family = FAMILIES[family_key]
    densities = np.linspace(0.0, 0.95, 96)
    members = [0.0, *(thinnest_member(family, rho, scale, even_walls=even_walls) for rho in densities[1:])]
    return float(np.interp(member, np.maximum.accumulate(members), densities))


__all__ = [
    "GRADIENT_FLOOR",
    "STRUT_LENGTH_DENSITY",
    "cell_levels",
    "density_for_member",
    "even_wall_half_thickness",
    "lowest_density",
    "strut_distance",
    "strut_radius",
    "thinnest_member",
    "tpms_amplitude",
    "tpms_level",
]
