# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Checked inputs of a topology optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..models.study import VoxelBC

if TYPE_CHECKING:
    from .manufacturing_filter import Manufacturing
    from .size_control import DesignLimits

# The projection sharpens in doublings from the first to the last beta. A level ends when the goal
# settles (after a short dwell) or after this number of iterations.
PROJECTION_BETA_FIRST = 1.0
PROJECTION_BETA_LAST = 16.0
PROJECTION_LEVEL_ITERATIONS = 20
# The run ends when the design is on the volume limit and the goal has changed by less than 0.5 % over
# the last 15 iterations together. BESO also waits for the volume first and then compares the sum over
# several iterations. OptiStruct (0.5 %, 0.1 % for a lattice) and Ansys (0.1 %) limit the change of each
# of two or three iterations, and Ansys warns that this can end too early: the lattice example improved
# by 0.2 % per iteration at iteration 50, and by 17 % in total until iteration 200.
DEFAULT_MAX_ITERATIONS = 250
DEFAULT_OBJECTIVE_TOLERANCE = 0.005
CONVERGENCE_WINDOW = 15

MMA_FAMILY = {"MMA", "GCMMA"}
SYMMETRY_AXES = ("None", "X", "Y", "Z", "XY", "XZ", "YZ", "XYZ")
EXTRUSION_AXES = ("None", "X", "Y", "Z")
# The direction in which the die is pulled off; "±" has one die on each side of the part.
SIDES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
DRAW_DIRECTIONS = ("None", "+X", "-X", "±X", "+Y", "-Y", "±Y", "+Z", "-Z", "±Z")


@dataclass
class TopologyOptVoxelProblem:
    """A topology optimization on a grid of ``shape`` voxels with the edge lengths ``edges``."""

    shape: tuple[int, int, int]
    edges: tuple[float, float, float] = (1.0, 1.0, 1.0)
    bc: VoxelBC = field(default_factory=VoxelBC)
    # Voxels of the part. All others stay empty.
    design_domain: np.ndarray | None = None
    # Voxels that stay solid, also outside the part.
    passive_solid_mask: np.ndarray | None = None

    E0: float = 1.0
    Emin: float = 1e-9
    nu: float = 0.3
    # Material density (tonne/mm^3) for the weight under gravity
    mass_density: float = 0.0
    penal: float = 3.0

    # Upper limit of the material as a fraction of the voxels of the part
    volfrac: float = 0.5
    # With limits the volume is not given: it shrinks or grows until the stiffest design just meets them.
    limits: DesignLimits | None = None
    # Volume of the voxels of the part over that of the CAD part. Studies state and report
    # fractions of the CAD part.
    grid_to_cad_volume: float = 1.0
    # Radius of the density filter in the unit of the edges
    rmin: float = 1.5
    minimum_solid_size: float = 0.0
    # The surface keeps the volume of every member and not only that of the whole design.
    keeps_member_volume: bool = False
    symmetry_axes: str = "None"
    extrusion_axis: str = "None"
    draw_direction: str = "None"
    # The machine that has to make the design, or None for any shape
    manufacturing: Manufacturing | None = None

    # Minimum compliance at a volume limit, or minimum mass at a stress limit
    objective_mode: str = "compliance"  # compliance | minimum_mass
    # Weighted sum of the load cases, or a smooth maximum (P-norm)
    load_aggregation: str = "weighted_sum"  # weighted_sum | worst_case
    load_pnorm_p: float = 8.0
    # The P-norm of the von Mises stress of all load cases stays below the allowable stress.
    stress_constraint_enabled: bool = False
    allowable_stress: float = 1.0
    # Exponent of the qp relaxation, exponent of the P-norm, and damping of the factor that
    # corrects the P-norm to the largest stress (0: full correction in every iteration)
    stress_penalty: float = 0.5
    stress_pnorm_p: float = 8.0
    stress_scaling_damping: float = 0.5

    optimizer: str = "AUTO"  # AUTO | OC | MMA | GCMMA
    max_iter: int = DEFAULT_MAX_ITERATIONS
    # The run ends when the goal changes less than ``tol`` over the last CONVERGENCE_WINDOW iterations.
    tol: float = DEFAULT_OBJECTIVE_TOLERANCE
    # Density from which the material belongs to the final part; None keeps the optimized volume
    retained_threshold: float | None = None
    # Last beta of the projection that moves intermediate densities toward 0 or 1
    projection_beta: float = PROJECTION_BETA_LAST

    # "solid" optimizes a density. "lattice" optimizes two fields: a projected existence, which
    # places material as a density does, and the relative density of the cells inside it, with the
    # homogenized cubic stiffness of the cell family. The built part has void, graded cells, and
    # solid where the cell density exceeds the maximum.
    material_model: str = "solid"  # solid | lattice
    lattice_family: str = ""
    lattice_min_density: float = 0.1
    lattice_max_density: float = 0.7

    @property
    def is_lattice(self) -> bool:
        return self.material_model == "lattice"

    @property
    def minimizes_mass(self) -> bool:
        return self.objective_mode == "minimum_mass"

    @property
    def case_exponent(self) -> float:
        """Exponent of the norm that combines the load cases: 1 for the weighted sum."""
        return self.load_pnorm_p if self.load_aggregation == "worst_case" else 1.0

    @property
    def element_count(self) -> int:
        return math.prod(self.shape)

    def cad_fraction(self, grid_fraction: float) -> float:
        """Convert a fraction of the voxels of the part to one of the CAD part."""
        return float(grid_fraction) * float(self.grid_to_cad_volume)

    def __post_init__(self) -> None:
        self._choice("material_model", "The material model", ("solid", "lattice"))
        self._check_grid()
        self._check_material()
        self._check_shape_controls()
        self._check_goal()
        self._check_optimizer()
        if self.is_lattice:
            self._check_lattice()

    def _number(self, name: str, label: str) -> float:
        value = float(getattr(self, name))
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite.")
        setattr(self, name, value)
        return value

    def _choice(self, name: str, label: str, choices: tuple[str, ...]) -> str:
        """The stored spelling of a choice; upper and lower case and separators do not matter."""
        def key(text: object) -> str:
            return str(text or "None").strip().lower().replace(" ", "_").replace("-", "_")

        for choice in choices:
            if key(getattr(self, name)) == key(choice):
                setattr(self, name, choice)
                return choice
        raise ValueError(f"{label} must be one of {', '.join(choices)}.")

    def _check_grid(self) -> None:
        self.shape = tuple(int(count) for count in self.shape)
        self.edges = tuple(float(edge) for edge in self.edges)
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("The voxel grid needs at least one voxel in each direction.")
        if len(self.edges) != 3 or not all(math.isfinite(e) and e > 0.0 for e in self.edges):
            raise ValueError("The voxel edge lengths must be greater than zero.")
        for name, label in (("design_domain", "part"), ("passive_solid_mask", "non-design material")):
            mask = getattr(self, name)
            if mask is None:
                continue
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != self.shape:
                raise ValueError(f"The voxels of the {label} do not match the voxel grid {self.shape}.")
            setattr(self, name, mask)
        if self.design_domain is not None and not np.any(self.design_domain):
            raise ValueError("The part has no voxels.")
        if self._number("minimum_solid_size", "Minimum member size") < 0.0:
            raise ValueError("Minimum member size cannot be negative.")
        spanned = self._number("rmin", "Filter radius") / max(self.edges)
        if spanned < 1.0:
            raise ValueError(
                f"The filter radius spans only {spanned:.3g} elements and needs at least 1. "
                "Increase the minimum member size or refine the voxel mesh."
            )

    def _check_material(self) -> None:
        stiffness = self._number("E0", "Young's modulus")
        if not 0.0 < self._number("Emin", "Minimum stiffness") <= stiffness:
            raise ValueError("The minimum stiffness must lie between zero and Young's modulus.")
        if not -1.0 < self._number("nu", "Poisson's ratio") < 0.5:
            raise ValueError("Poisson's ratio must lie between -1 and 0.5.")
        if self._number("penal", "Penalization") < 1.0:
            raise ValueError("Penalization must be at least 1.")
        if not 0.0 < self._number("volfrac", "Maximum volume fraction") <= 1.0:
            raise ValueError("Maximum volume fraction must be greater than 0 and at most 1.")

    def _check_shape_controls(self) -> None:
        self._choice("symmetry_axes", "Symmetry", SYMMETRY_AXES)
        self._choice("extrusion_axis", "Extrusion axis", EXTRUSION_AXES)
        # "+X" and "-X" differ only in the sign, so they are compared as they are.
        self.draw_direction = str(self.draw_direction or "None").strip()
        if self.draw_direction not in DRAW_DIRECTIONS:
            raise ValueError(f"Draw direction must be one of {', '.join(DRAW_DIRECTIONS)}.")
        if self.draw_direction[0] in "+-" and self.draw_direction[-1] in self.symmetry_axes:
            raise ValueError("One die cannot form a part that is symmetric along its draw direction. "
                             "Use two dies, or an extrusion for a constant section.")
        if self.is_lattice and self.draw_direction != "None":
            raise ValueError("A draw direction needs the optimization type Topology.")

    @property
    def has_shape_controls(self) -> bool:
        return {self.symmetry_axes, self.extrusion_axis, self.draw_direction} != {"None"}

    def _check_goal(self) -> None:
        self._choice("objective_mode", "The goal", ("compliance", "minimum_mass"))
        self._choice("load_aggregation", "The load case combination", ("weighted_sum", "worst_case"))
        if self.minimizes_mass and not self.stress_constraint_enabled:
            raise ValueError("Minimizing the mass needs a stress limit.")
        if self._number("load_pnorm_p", "The exponent of the load case combination") <= 1.0:
            raise ValueError("The exponent of the load case combination must be greater than 1.")
        if not self.stress_constraint_enabled:
            return
        if self._number("allowable_stress", "The allowable stress") <= 0.0:
            raise ValueError("The stress limit needs an allowable stress greater than zero.")
        if not 0.0 <= self._number("stress_penalty", "The stress relaxation") <= 1.0:
            raise ValueError("The stress relaxation must lie between 0 and 1.")
        if self._number("stress_pnorm_p", "The exponent of the stress P-norm") <= 2.0:
            raise ValueError("The exponent of the stress P-norm must be greater than 2.")
        if not 0.0 <= self._number("stress_scaling_damping", "The stress scaling damping") < 1.0:
            raise ValueError("The stress scaling damping must be at least 0 and less than 1.")

    def _check_optimizer(self) -> None:
        self._choice("optimizer", "Optimizer", ("AUTO", "OC", "MMA", "GCMMA"))
        self.max_iter = int(self.max_iter)
        if self.max_iter < 1:
            raise ValueError("Maximum iterations must be at least 1.")
        if self._number("tol", "Convergence tolerance") <= 0.0:
            raise ValueError("Convergence tolerance must be greater than zero.")
        if self.retained_threshold is not None:
            if not 0.0 < self._number("retained_threshold", "Retained threshold") < 1.0:
                raise ValueError("The retained threshold must lie between 0 and 1.")
        if self._number("projection_beta", "Projection sharpness") < PROJECTION_BETA_FIRST:
            raise ValueError(f"Projection sharpness must be at least {PROJECTION_BETA_FIRST:g}.")

    def _check_lattice(self) -> None:
        low = self._number("lattice_min_density", "Minimum relative density")
        high = self._number("lattice_max_density", "Maximum relative density")
        if not 0.0 < low < high < 1.0:
            raise ValueError("The minimum relative density of the lattice must be below the maximum.")
        if self.minimizes_mass or self.stress_constraint_enabled:
            raise ValueError(
                "Lattice optimization can only minimize compliance at a given volume. The "
                "homogenized stress is not the stress in the cell walls, so it cannot be limited."
            )
