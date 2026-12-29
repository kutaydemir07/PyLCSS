# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Effective stiffness of the unit cell of a lattice infill, relative to its solid.

A cell that repeats is homogenized on one period, with the cell sizes and the walls of the infill. A
random cell has no period. For it a periodic sample with the same statistics is used: waves that
fit into the box, a Voronoi foam of seeds that repeat, or the body-centered tetrahedra of the
automatic mesh lattice. All moduli are fractions of the Young's modulus of the solid, in the axes
of the cells, for a solid Poisson's ratio of 0.3.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Voronoi

from ..manufacturing.cell_material import TABLE_RESOLUTION, cell_material_law
from ..manufacturing.homogenization import CubicElasticity, cubic_elasticity, homogenize_cell
from ..manufacturing.prismatic_cells import PERIODS, SECTION_AXES
from ..manufacturing.spinodoid import in_cones, wave_field
from ..manufacturing.structures import ManufacturingStructureOptions
from .lattice_cells import lattice_cells
from .lattice_grid import LatticeGrid
from .strut_network import StrutNetwork, strut_network_distance
from .voronoi_foam import RELAXATION_STEPS, cell_centroid, cell_edges

SOLID_POISSON = 0.3
#: Voxels along a cubic cell. A 10 % bcc cell is 18 % too stiff on 48 voxels, 11 % on 64.
CELL_SAMPLES = 64
_CACHE: dict[tuple, dict[str, Any]] = {}
_NEIGHBORS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
_CENTER = 13  # position of (0, 0, 0) in _NEIGHBORS


def _share_of_material(level: np.ndarray, voxel: float, relative: float) -> np.ndarray:
    """Share of material in each voxel for ``level > 0``, shifted so that its mean is ``relative``."""
    def shares(shift: float) -> np.ndarray:
        return np.clip((level + shift) / voxel + 0.5, 0.0, 1.0)

    reach = float(np.abs(level).max()) + voxel
    return shares(brentq(lambda shift: float(shares(shift).mean()) - relative, -reach, reach, xtol=1e-7 * reach))


def _repeating_struts(network: StrutNetwork, period: float, samples: int) -> tuple[np.ndarray, float]:
    """Level field of struts that repeat in a cube."""
    count = len(network.nodes)
    tiled = StrutNetwork(np.vstack([network.nodes + shift for shift in _NEIGHBORS * period]),
                         np.vstack([network.members + index * count for index in range(len(_NEIGHBORS))]))
    axis = (np.arange(samples) + 0.5) / samples * period
    distance = strut_network_distance((axis, axis, axis), tiled, 0.6)
    return -np.minimum(distance, 0.6).astype(float), period / samples


def _spinodoid_sample(half_angles, samples_per_cell: int = 12, seed: int = 42) -> tuple[np.ndarray, float, str]:
    """Spinodoid of waves that fit a cube of a few cells exactly."""
    for cells in (3, 4):
        reach = math.ceil(1.15 * cells)
        waves = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)), dtype=float)
        length = np.linalg.norm(waves, axis=1)
        # A wave and its opposite are the same.
        half = (waves @ (1.0, 1e-2, 1e-4)) > 0.0
        waves = waves[half & (length >= 0.85 * cells) & (length <= 1.15 * cells)]
        waves = waves[in_cones(waves / np.linalg.norm(waves, axis=1, keepdims=True), half_angles)]
        if len(waves) >= 6:
            break
    else:
        raise ValueError("The cone angles of the spinodoid are too small for a stiffness.")
    count = samples_per_cell * cells
    axis = (np.arange(count) + 0.5) / count
    phases = np.random.default_rng(seed).uniform(0.0, 2.0 * math.pi, len(waves))
    field = wave_field((axis, axis, axis), 2.0 * math.pi * waves, phases)
    # The mean slope of the field is about 2 pi times the cells in the cube.
    return -field.astype(float) / (2.0 * math.pi * cells), 1.0 / count, f"{len(waves)} waves, {cells} cells across"


def _voronoi_sample(cells: int = 3, samples_per_cell: int = 18, seed: int = 42) -> tuple[np.ndarray, float, str]:
    """Voronoi foam of seeds that repeat, with a mean cell volume of 1."""
    count, period = cells**3, float(cells)
    seeds = np.random.default_rng(seed).random((count, 3)) * period
    first = _CENTER * count

    def tessellation() -> Voronoi:
        return Voronoi(np.vstack([seeds + shift for shift in _NEIGHBORS * period]))

    for _ in range(RELAXATION_STEPS):
        diagram = tessellation()
        corners = (diagram.vertices[diagram.regions[diagram.point_region[first + index]]] for index in range(count))
        seeds = np.mod([cell_centroid(points) for points in corners], period)
    diagram = tessellation()
    network = StrutNetwork(diagram.vertices, cell_edges(diagram, first, count)).without_unused_nodes()
    return *_repeating_struts(network, period, samples_per_cell * cells), f"Voronoi foam of {count} cells"


def _mesh_sample(samples: int = 48) -> tuple[np.ndarray, float, str]:
    """Inside of the automatic mesh lattice: tetrahedra on a body-centered cubic grid."""
    corner, center = np.zeros(3), np.full(3, 0.5)
    ends = [(start, start + step) for start in (corner, center) for step in np.eye(3)]
    ends += [(center, np.array(end, dtype=float)) for end in itertools.product((0, 1), repeat=3)]
    network = StrutNetwork(np.vstack(ends), np.arange(2 * len(ends)).reshape((-1, 2)))
    return *_repeating_struts(network, 1.0, samples), "body-centered cubic tetrahedra"


def _repeating_cell(options: ManufacturingStructureOptions, relative: float, samples: int
                    ) -> tuple[np.ndarray, float, str]:
    """One period of the cell, sampled with voxels that are close to cubes."""
    family, proportions = options.family, np.array(options.proportions)
    period = proportions.copy()
    if family.is_prismatic:
        first, second = SECTION_AXES[options.extrusion_axis]
        period[[first, second]] *= PERIODS[family.base]
        voxel = math.sqrt(period[first] * period[second]) / samples
        period[3 - first - second] = 4.0 * voxel  # the section is the same all along the extrusion
    else:
        voxel = float(np.cbrt(np.prod(period))) / samples
    counts = np.maximum(np.rint(period / voxel).astype(int), 4)
    spacing = period / counts
    # Even walls need the slope of the field, also at the border of the period.
    border = 2
    axes = tuple((np.arange(-border, counts[d] + border) + 0.5) * spacing[d] for d in range(3))
    unit = replace(
        options, cell_size_voxels=1.0, cell_size_y_voxels=proportions[1], cell_size_z_voxels=proportions[2],
        member_thickness_voxels=0.0, cell_size_grading_mode="Uniform", rotation_x_deg=0.0, rotation_y_deg=0.0,
        rotation_z_deg=0.0)
    cells = lattice_cells(unit, LatticeGrid(axes, np.zeros(3), period))
    level = cells.level(cells.half_thickness(relative))
    return level[(slice(border, -border),) * 3].astype(float), voxel, "one period of the cell"


def _refuse_cells_without_one_stiffness(options: ManufacturingStructureOptions) -> None:
    """Stop when the infill has no unit cell that repeats."""
    if str(options.hybrid_second_family or "").strip().lower() not in {"", "none"}:
        raise ValueError("The infill changes from one cell type to another.")
    if options.coordinate_system != "Cartesian":
        raise ValueError(f"The cells change their shape in {options.coordinate_system.lower()} coordinates.")
    if options.cell_size_grading_mode in {"Linear X", "Linear Y", "Linear Z"}:
        raise ValueError("The cells are stretched by the cell-size grading.")
    if options.family.is_mesh_lattice and str(options.mesh_lattice_file or "").strip():
        raise ValueError("A lattice from a mesh file has no unit cell that repeats.")


def _tabulated_stiffness(options: ManufacturingStructureOptions, relative: float) -> CubicElasticity | None:
    """The law of the lattice optimization, if it describes the same cell."""
    family = options.family
    if options.normalize_tpms_thickness or options.proportions != (1.0, 1.0, 1.0):
        return None
    law = cell_material_law(family.key, SOLID_POISSON)
    if law is None or not law.density_range[0] <= relative <= law.density_range[1]:
        return None
    c11, c12, c44 = (float(value[0]) for value in law.evaluate(np.array([relative]), young=1.0))
    return cubic_elasticity(c11, c12, c44, relative)


def effective_stiffness(options: ManufacturingStructureOptions, relative: float, *,
                        samples: int = CELL_SAMPLES) -> dict[str, Any]:
    """Effective elastic constants of the cell at ``relative`` density, as fractions of the solid."""
    family = options.family
    if family is None:
        raise ValueError("Choose a supported lattice family.")
    rho = float(relative)
    if not 0.0 < rho < 1.0:
        raise ValueError("Effective stiffness needs a relative density between 0 and 1.")
    _refuse_cells_without_one_stiffness(options)
    theta = (options.spinodoid_theta_x, options.spinodoid_theta_y, options.spinodoid_theta_z)
    proportions = options.proportions
    normalized = bool(options.normalize_tpms_thickness) and family.is_tpms and family.wall_mode == "sheet"
    key = (family.key, round(rho, 4), options.extrusion_axis, theta, normalized,
           tuple(round(value, 6) for value in proportions), int(samples))
    if key in _CACHE:
        return dict(_CACHE[key])
    result = _tabulated_stiffness(options, rho)
    if result is not None:
        cell, voxels = "one period of the cell", [TABLE_RESOLUTION] * 3
    else:
        if family.is_spinodoid:
            level, voxel, cell = _spinodoid_sample(theta)
        elif family.is_voronoi:
            level, voxel, cell = _voronoi_sample()
        elif family.is_mesh_lattice:
            level, voxel, cell = _mesh_sample()
        else:
            level, voxel, cell = _repeating_cell(options, rho, samples)
        occupancy = _share_of_material(level, voxel, rho)
        cubic = family.homogenized and proportions == (1.0, 1.0, 1.0)
        result = homogenize_cell(occupancy, young=1.0, poisson=SOLID_POISSON, cubic=cubic)
        voxels = list(occupancy.shape)
    constants = result.engineering_constants()
    report = {
        "cell": cell,
        "voxels": voxels,
        "relative_density": rho,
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
