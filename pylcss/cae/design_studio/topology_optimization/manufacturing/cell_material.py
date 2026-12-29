# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Stiffness of lattice cells as a function of their relative density.

The tables in :mod:`.cell_material_data` hold the homogenized constants of every cubic cell at two
Poisson's ratios of the solid. ``scripts/homogenize_cells.py`` calculates them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .cell_geometry import cell_levels
from .cell_material_data import CELL_LAWS, TABLE_POISSON
from .lattice_families import HOMOGENIZED_FAMILIES, family_for, normalize_family_key

#: Cells of the lattice optimization: a cube with cubic stiffness.
HOMOGENIZED_CELL_FAMILIES = HOMOGENIZED_FAMILIES
#: Voxels along the periodic cell of the tables. A strut of a 5 % cell is 6 to 10 voxels thick
#: here; on 24 voxels a bcc cell came out 70 % too stiff.
TABLE_RESOLUTION = 96


def unit_cell(cell_type: str, density: float, voxels: int = TABLE_RESOLUTION) -> np.ndarray:
    """Share of material in each voxel of one period of a cell with this relative density.

    The cell is always sampled on ``TABLE_RESOLUTION`` points per edge and then averaged, so that a
    coarse grid has the same density as a fine one.
    """
    factor = max(1, math.ceil(TABLE_RESOLUTION / voxels))
    fine = voxels * factor
    levels = cell_levels(normalize_family_key(cell_type), fine)
    count = int(np.clip(round(density * levels.size), 1, levels.size))
    material = levels <= np.partition(levels.ravel(), count - 1)[count - 1]
    if factor == 1:
        return material.astype(float)
    return material.reshape(voxels, factor, voxels, factor, voxels, factor).mean(axis=(1, 3, 5))


def solid_cubic_constants(poisson: float) -> tuple[float, float, float]:
    """(C11, C12, C44) of the solid material for a Young's modulus of 1."""
    factor = 1.0 / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return factor * (1.0 - poisson), factor * poisson, 0.5 / (1.0 + poisson)


def upper_bounds(density, poisson: float):
    """Hashin-Shtrikman bounds of the bulk and shear modulus of a porous solid."""
    rho = np.asarray(density, dtype=float)
    bulk, shear = 1.0 / (3.0 * (1.0 - 2.0 * poisson)), 0.5 / (1.0 + poisson)
    void = 1.0 - rho
    bulk_limit = rho * 4.0 * shear * bulk / (4.0 * shear + 3.0 * void * bulk)
    shear_limit = shear + void / (
        6.0 * rho * (bulk + 2.0 * shear) / (5.0 * shear * (3.0 * bulk + 4.0 * shear)) - 1.0 / shear)
    return bulk_limit, shear_limit


def limit_to_bounds(c11, c12, c44, density, poisson: float):
    """Keep cubic constants below the Hashin-Shtrikman bounds.

    Partially filled voxels do not know the bounds and can push a dense cell a few percent above.
    """
    bulk_limit, shear_limit = upper_bounds(density, poisson)
    bulk, half = (c11 + 2.0 * c12) / 3.0, 0.5 * (c11 - c12)
    reuss = 5.0 * half * c44 / (2.0 * c44 + 3.0 * half)
    bulk = np.minimum(bulk, bulk_limit)
    factor = np.minimum(1.0, shear_limit / reuss)
    half, c44 = factor * half, factor * c44
    return bulk + 4.0 / 3.0 * half, bulk - 2.0 / 3.0 * half, c44


def _monotone_log_curve(
    density: np.ndarray,
    values: np.ndarray,
) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], bool]:
    """Build a PCHIP evaluator returning values and density derivatives.

    Use log-log interpolation for positive values and raw axes otherwise.
    Outside sampled densities, extend endpoint slopes in the same coordinates.
    The second return value states whether logarithmic interpolation is used.
    """
    from scipy.interpolate import PchipInterpolator

    density = np.asarray(density, dtype=float)
    values = np.asarray(values, dtype=float)
    positive = bool(np.all(values > 0.0))

    if positive:
        nodes = np.log(density)
        samples = np.log(values)
    else:
        nodes = density
        samples = values

    spline = PchipInterpolator(nodes, samples, extrapolate=False)
    slope_spline = spline.derivative()
    first_node, last_node = float(nodes[0]), float(nodes[-1])
    first_value, last_value = float(samples[0]), float(samples[-1])
    first_slope = float(slope_spline(first_node))
    last_slope = float(slope_spline(last_node))

    def evaluate(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rho = np.asarray(rho, dtype=float)
        node = np.log(rho) if positive else rho
        interior = (node >= first_node) & (node <= last_node)
        result = np.empty_like(node)
        slope = np.empty_like(node)
        if np.any(interior):
            result[interior] = spline(node[interior])
            slope[interior] = slope_spline(node[interior])
        below = node < first_node
        if np.any(below):
            result[below] = first_value + first_slope * (node[below] - first_node)
            slope[below] = first_slope
        above = node > last_node
        if np.any(above):
            result[above] = last_value + last_slope * (node[above] - last_node)
            slope[above] = last_slope
        if positive:
            value = np.exp(result)
            # d C / d rho = C * d(log C)/d(log rho) / rho
            return value, value * slope / rho
        return result, slope

    return evaluate, positive


@dataclass(frozen=True)
class CellMaterialLaw:
    """Homogenized stiffness ``density -> (C11, C12, C44)`` for a Young's modulus of 1.

    The constants are proportional to the Young's modulus of the solid, but not to a function of its
    Poisson's ratio, so a law belongs to one ``poisson``. The last sample is the solid material.
    """

    cell_type: str
    poisson: float
    relative_density: np.ndarray
    c11: np.ndarray
    c12: np.ndarray
    c44: np.ndarray
    _curves: tuple = field(init=False, repr=False, compare=False)
    _stability: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        margin = (self.c11 - self.c12) / self.c11
        object.__setattr__(self, "_curves", tuple(
            _monotone_log_curve(self.relative_density, values)[0] for values in (self.c11, self.c12, self.c44)))
        # Below the first sample the curves are extrapolated one by one, and C11 and C12 of a
        # bending-dominated cell can cross. The smallest sampled ratio (C11 - C12) / C11 is kept.
        object.__setattr__(self, "_stability", float(np.clip(np.min(margin), 1e-4, 0.95)))

    @property
    def density_range(self) -> tuple[float, float]:
        """Lowest and highest relative density of a homogenized cell."""
        return float(self.relative_density[0]), float(self.relative_density[-2])

    def evaluate(self, density, *, young: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(C11, C12, C44)`` for a density field."""
        return self.evaluate_with_gradient(density, young=young)[0]

    def evaluate_with_gradient(self, density, *, young: float = 1.0):
        """Return ``(C11, C12, C44)`` and their derivatives with respect to the density."""
        raw = np.asarray(density, dtype=float)
        rho = np.clip(raw, 1e-6, 1.0)
        # At exactly 1 the derivative is kept, so that a full element can become lighter again.
        live = (raw > 1e-6) & (raw <= 1.0)
        values, gradients = zip(*(curve(rho) for curve in self._curves))
        values = [young * value for value in values]
        gradients = [young * gradient * live for gradient in gradients]
        lowest = values[1] / (1.0 - self._stability)
        limited = values[0] < lowest
        values[0] = np.where(limited, lowest, values[0])
        gradients[0] = np.where(limited, gradients[1] / (1.0 - self._stability), gradients[0])
        return tuple(values), tuple(gradients)


@lru_cache(maxsize=64)
def cell_material_law(cell_type: str, poisson: float = 0.3) -> CellMaterialLaw | None:
    """Return the law of a cell for a solid with this Poisson's ratio, or ``None`` if it has none.

    At a fixed Young's modulus the compliances of a solid and of thin struts and walls are linear in
    the Poisson's ratio. Between 0.2 and 0.45 this is within 1 % of a new solution, and within 3 %
    for the C11 - C12 of a bcc cell.
    """
    family = normalize_family_key(cell_type)
    if family not in CELL_LAWS or not -0.99 < poisson < 0.495:
        return None
    density, *tables = (np.asarray(row, dtype=float) for row in CELL_LAWS[family])
    compliances = [1.0 / np.stack((c11 + 2.0 * c12, c11 - c12, c44)) for c11, c12, c44 in (tables[:3], tables[3:])]
    weight = (poisson - TABLE_POISSON[0]) / (TABLE_POISSON[1] - TABLE_POISSON[0])
    bulk, half, c44 = 1.0 / (compliances[0] + weight * (compliances[1] - compliances[0]))
    constants = limit_to_bounds((bulk + 2.0 * half) / 3.0, (bulk - half) / 3.0, c44, density, poisson)
    # The last sample is solid. The tables are rounded, the solid is known.
    for values, solid in zip(constants, solid_cubic_constants(poisson)):
        values[-1] = solid
    return CellMaterialLaw(family, poisson, density, *constants)


def lattice_law(cell_type: str, poisson: float, lowest: float, highest: float) -> CellMaterialLaw:
    """Return the law of a cell for densities between ``lowest`` and ``highest``, or raise ``ValueError``."""
    family = family_for(cell_type)
    if family is None or family.key not in CELL_LAWS:
        raise ValueError(f"The stiffness of {family.label if family else cell_type or 'this cell'} is not known, "
                         "so it cannot be optimized. Choose another unit cell.")
    law = cell_material_law(family.key, float(poisson))
    if law is None:
        raise ValueError(f"A lattice optimization needs a Poisson's ratio below 0.495, not {poisson:.3g}.")
    first, last = law.density_range
    if lowest < first - 1e-9 or highest > last + 1e-9:
        raise ValueError(f"Keep the relative density of the {family.label} between {first:.0%} and {last:.0%}.")
    return law


__all__ = [
    "HOMOGENIZED_CELL_FAMILIES",
    "TABLE_RESOLUTION",
    "CellMaterialLaw",
    "cell_material_law",
    "lattice_law",
    "limit_to_bounds",
    "solid_cubic_constants",
    "unit_cell",
    "upper_bounds",
]
