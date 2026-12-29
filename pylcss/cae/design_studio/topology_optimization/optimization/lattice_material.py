# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Homogenized cells in a lattice optimization: material law, interpolation and zones."""

from __future__ import annotations

import numpy as np

from .load_cases import combined_compliance
from .pymoto_runtime import import_pymoto

pym = import_pymoto()


class LatticeInterpolation(pym.Module):
    """Homogenized cell stiffness where a projected existence field puts material.

    Two fields describe a lattice design. The existence ``t`` is filtered and
    projected like a topology density, so it ends at void or material; the
    relative density ``rho`` of the cell family, bounded by the study's minimum
    and maximum, grades the cells inside the material. Each cubic constant
    (C11, C12, C44) is ``floor + t^p * law(rho)``: SIMP on the existence makes
    partial material inefficient, while the family's homogenized law makes
    every density in the bounds a real periodic cell without penalty.
    ``floor`` keeps empty elements from making K singular. The output has one
    row per constant and one column per element.
    """

    def __init__(self, law, penal: float, young: float, floor: float) -> None:
        super().__init__()
        self.law = law
        self.penal = float(penal)
        self.young = float(young)
        solid = law.evaluate(np.array([1.0]), young=self.young)
        self.floor = float(floor) * np.array([float(value[0]) for value in solid])

    def constants(self, existence: object, density: object):
        """Constants and their derivatives with respect to existence and cell density."""
        t = np.clip(np.asarray(existence, dtype=float), 0.0, 1.0)
        rho = np.clip(np.asarray(density, dtype=float), 0.0, 1.0)
        cell, cell_gradient = self.law.evaluate_with_gradient(rho, young=self.young)
        cell = np.asarray(cell, dtype=float)
        weight = t ** self.penal
        values = self.floor[:, None] + weight * cell
        d_existence = self.penal * t ** (self.penal - 1.0) * cell
        d_density = weight * np.asarray(cell_gradient, dtype=float)
        return values, d_existence, d_density

    def __call__(self, existence: object, density: object) -> np.ndarray:
        values, self._d_existence, self._d_density = self.constants(existence, density)
        return values

    def _sensitivity(self, dy: object) -> list[np.ndarray]:
        dy = np.asarray(dy, dtype=float)
        return [np.sum(dy * self._d_existence, axis=0), np.sum(dy * self._d_density, axis=0)]


def solid_zone_density(cell_density, volume, upper: float, target: float) -> float:
    """Relative density above which cells are built solid.

    No cell exists between the maximum density ``upper`` and the solid, so each voxel in between
    has to become one or the other. The densest voxels become solid, just as many as give the
    ``target``: the sum of the relative densities of the optimized design. ``volume`` marks the
    voxels with cells.
    """
    density = np.sort(np.asarray(cell_density, dtype=float)[volume])[::-1]
    count = int(np.clip(round((target - np.minimum(density, upper).sum()) / (1.0 - upper)), 0,
                        np.count_nonzero(density > upper)))
    if count == 0:
        return 1.0
    return max(upper, float(density[count]) if count < len(density) else upper)


def lattice_threshold(p, existence, cell_density, part) -> float:
    """The existence from which a voxel belongs to the lattice.

    Without a threshold of the study, the voxels with the largest existence are kept until their
    cells have the optimized volume.
    """
    if p.retained_threshold is not None:
        return p.retained_threshold
    values, cells = np.asarray(existence)[part], np.asarray(cell_density)[part]
    order = np.argsort(values)[::-1]
    kept = np.searchsorted(np.cumsum(cells[order]), float(values @ cells))
    return float(np.clip(values[order[min(kept, len(order) - 1)]], 0.01, 0.95))


def lattice_zone_report(p, law, interpolation, solve_modules, load_cases, existence,
                         cell_density, active_mask, source_mask, case_signals, threshold) -> dict[str, object]:
    """Void, lattice and solid zones of the final design, and their reanalysis.

    The projected existence decides where material is; the cell density
    grades it. The built part snaps both: no material where the existence is
    below the envelope threshold, graded cells up to the maximum density, and the densest voxels
    solid so that the volume stays the same. One more solve per load case reports what that
    costs, like OptiStruct's lattice lower-bound check.
    """
    lower, upper = float(p.lattice_min_density), float(p.lattice_max_density)
    existence = np.asarray(existence, dtype=float)
    cell_density = np.asarray(cell_density, dtype=float)
    material = existence >= threshold
    void = active_mask & ~material
    optimized_sum = float((existence * cell_density)[active_mask].sum())
    solid_density = solid_zone_density(cell_density, active_mask & material, upper, optimized_sum)
    solid = active_mask & material & (cell_density > solid_density)
    cells = active_mask & material & ~solid
    zoned_existence = existence.copy()
    zoned_existence[void] = 0.0
    zoned_existence[active_mask & material] = 1.0
    zoned_density = np.minimum(cell_density, upper)
    zoned_density[solid] = 1.0
    coefficients = interpolation.constants(zoned_existence, zoned_density)[0]
    optimized = {case.name: float(np.asarray(signal.state).reshape(-1)[0])
                 for case, signal in zip(load_cases, case_signals)}
    zoned_compliance = {}
    for case, module in zip(load_cases, solve_modules):
        module.elasticity.update(coefficients)
        displacement = module.elasticity.solve(case.force, module.solution)
        zoned_compliance[case.name] = float(case.force @ displacement)

    weights = [case.weight for case in load_cases]
    before, after = (combined_compliance(weights, [values[case.name] for case in load_cases], p.case_exponent)
                     for values in (optimized, zoned_compliance))
    count = max(int(np.count_nonzero(active_mask)), 1)
    opt_vol = float(np.mean((existence * cell_density)[source_mask]))
    zoned_vol = float(np.mean((zoned_existence * zoned_density)[source_mask]))
    return {
        "method": ("Homogenized lattice optimization: projected existence "
                   "and graded cell density (cubic C11, C12, C44 cell law)"),
        "family": law.cell_type,
        "minimum_density": lower,
        "maximum_density": upper,
        "solid_density": solid_density,
        "existence_cutoff": threshold,
        "compliance_aggregation": (
            f"Smooth worst case (p = {p.load_pnorm_p:g})"
            if len(load_cases) > 1 and p.load_aggregation == "worst_case"
            else "Weighted sum" if len(load_cases) > 1 else "Single load case"
        ),
        "void_fraction": float(np.count_nonzero(void)) / count,
        "lattice_fraction": float(np.count_nonzero(cells)) / count,
        "solid_fraction": float(np.count_nonzero(solid)) / count,
        "mean_cell_density": float(cell_density[cells].mean()) if np.any(cells) else 0.0,
        "optimized_volume_fraction": opt_vol,
        "zoned_volume_fraction": zoned_vol,
        "zoning_volume_change_pct": 100.0 * (zoned_vol - opt_vol) / max(opt_vol, 1e-30),
        "optimized_compliance": before,
        "zoned_compliance": after,
        "zoning_compliance_change_pct": 100.0 * (after - before) / max(abs(before), 1e-30),
        "case_zoned_compliances": zoned_compliance,
    }
