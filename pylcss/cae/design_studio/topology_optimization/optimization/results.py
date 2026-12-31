# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Result of the topology solver."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TopologyOptVoxelResult:
    density: np.ndarray
    compliance_history: list[float] = field(default_factory=list)
    objective_history: list[float] = field(default_factory=list)
    change_history: list[float] = field(default_factory=list)
    stress_history: list[float] = field(default_factory=list)  # sigma_pn per iteration
    # Material as a share of the voxels of the part
    volume_history: list[float] = field(default_factory=list)
    # Only for the lightest design: the high stresses in MPa and the largest displacement in mm on the voxels
    measured_stress_history: list[float] = field(default_factory=list)
    displacement_history: list[float] = field(default_factory=list)
    case_compliances: dict[str, float] = field(default_factory=dict)
    case_max_displacements: dict[str, float] = field(default_factory=dict)
    solve_time_s: float = 0.0
    n_iter: int = 0
    converged: bool = False
    # The user stopped the run; the fields hold the last completed iteration.
    stopped: bool = False
    message: str = ""
    min_source_volfrac: float = 0.0
    passive_source_volfrac: float = 0.0
    optimizer_used: str = ""
    formulation_used: str = "Density (SIMP)"
    # `density` is the final design. The surface is made from the smoother filtered field, at the
    # level that corresponds to the threshold. The projection parameters are kept so that the
    # threshold can be changed without a new run.
    recovery_density: np.ndarray | None = None
    projection_beta: float | None = None
    projection_eta: float | None = None
    beta_history: list[float] = field(default_factory=list)
    projection_eta_history: list[float] = field(default_factory=list)
    performance: dict[str, object] = field(default_factory=dict)
    # Lattice optimization only: zones of the final design and the cost of
    # snapping the optimized densities to void / graded cells / solid.
    lattice: dict[str, object] | None = None
    # Lattice optimization only: the projected existence (void or material)
    # and the filtered relative density of the cells inside it. `density`
    # holds their product, the material fraction.
    lattice_existence: np.ndarray | None = None
    lattice_cell_density: np.ndarray | None = None
