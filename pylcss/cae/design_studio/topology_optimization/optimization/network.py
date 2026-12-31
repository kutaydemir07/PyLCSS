# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The pyMOTO network from the design variables to the goal and the limits.

Design variables -> density filter -> projection -> stiffness -> displacements -> compliance,
stress and volume.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .density_modules import (
    BodyForce,
    Clamp,
    ConeFilter,
    ElementProduct,
    MaterialFraction,
    VolumeLimit,
    Projection,
    SimpInterpolation,
)
from .design_region import MINIMUM_DENSITY, DesignRegion, empty_surroundings
from .lattice_material import LatticeInterpolation
from .load_cases import StructuralCase
from .matrix_free import cubic_constitutive_basis, make_elastic_solve_module
from .manufacturing_filter import ManufacturingFilter
from .problem import PROJECTION_BETA_FIRST, TopologyOptVoxelProblem
from .pymoto_runtime import import_pymoto
from .shape_controls import DrawDirection, LinearControls
from .stress_modules import Concatenate, RelaxedVonMisesSquared, StressScaling

pym = import_pymoto()

# Below this density the stiffness is linear in a study with gravity (Bruyneel and Duysinx 2005).
SELF_WEIGHT_LINEAR_DENSITY = 0.25


@dataclass
class DensityNetwork:
    """Signals and modules that the optimization loop reads or changes."""

    network: Any
    # Design variables; a lattice also has the relative density of its cells.
    design: Any
    cell_design: Any
    # Filtered densities, without the prescribed ones of the non-design material
    smooth: Any
    # Densities after the filter, after the projection, and the material of every element. The
    # last two differ only for a lattice.
    filtered: Any
    projected: Any
    material: Any
    cell_density: Any
    projection: Any
    # Combined compliance of the load cases
    compliance: Any
    goal: Any
    scaled_goal: Any
    volume_limit: Any
    # The module of the volume limit, whose value can change during the run
    volume_module: Any = None
    # Share of the part that is there even when the design is empty
    least_fraction: float = 0.0
    case_compliances: list[Any] = field(default_factory=list)
    displacements: list[Any] = field(default_factory=list)
    solvers: list[Any] = field(default_factory=list)
    lattice_interpolation: Any = None
    stress_limit: Any = None
    stress_squared: Any = None
    stress_scaling: Any = None

    @property
    def variables(self) -> list[Any]:
        return [self.design] if self.cell_design is None else [self.design, self.cell_design]

    def stage_until(self, signal: Any) -> Any:
        """The part of the network that computes *signal*, without the linear solves after it."""
        for index, module in enumerate(self.network.mods):
            if any(output is signal for output in module.sig_out or ()):
                return self.network[: index + 1]
        raise ValueError("The network does not compute this signal.")

    def states(self) -> list[tuple[Any, Any]]:
        """All signals with their present values, to return to this design later."""
        computed = [signal for module in self.network.mods for signal in (module.sig_out or ())]
        return [(signal, signal.state) for signal in self.variables + computed]


def _starting_design(problem: TopologyOptVoxelProblem, region: DesignRegion) -> tuple[Any, Any]:
    """Uniform densities at the volume limit."""
    start = region.active_fraction
    if not problem.is_lattice:
        return pym.Signal("x", state=region.clamp(np.full(region.active.size, start))), None
    # The material is the existence times the cell density; both start with the same share.
    cell_start = max(float(np.sqrt(start)), problem.lattice_min_density)
    existence = np.full(region.active.size, np.clip(start / cell_start, 1e-3, 1.0))
    return (
        pym.Signal("x", state=region.clamp(existence)),
        pym.Signal("cell_density", state=np.where(region.active, cell_start, 1.0)),
    )


def _smooth(variable: Any, problem: TopologyOptVoxelProblem, domain: Any, region: DesignRegion,
            empty: np.ndarray | None = None) -> Any:
    """The filtered *variable*, symmetric and constant along the extrusion axis."""
    # The mean leaves out the non-design material. Otherwise it would get a layer of half density around
    # it, and MMA would try to meet the volume limit with material that it cannot take away.
    filtered = ConeFilter(domain, problem.rmin, region.active, empty)(variable)
    if problem.has_shape_controls:
        filtered = LinearControls(domain.elements, region.active, problem)(filtered)
    return filtered


def _empty_surroundings(problem: TopologyOptVoxelProblem, domain: Any, region: DesignRegion,
                        cases: list[StructuralCase], fixed: np.ndarray) -> np.ndarray:
    held = np.zeros(3 * domain.nnodes, dtype=bool)
    held[fixed] = True
    for case in cases:
        held |= np.asarray(case.force).ravel() != 0.0
    return empty_surroundings(
        domain, region, held.reshape(-1, 3).any(axis=1), problem.extrusion_axis,
        margin=int(np.ceil(problem.rmin / np.min(domain.element_size))))


def _compliance(net: DensityNetwork, problem: TopologyOptVoxelProblem, domain: Any,
                cases: list[StructuralCase], fixed: np.ndarray, law: Any, cancel: Any) -> Any:
    """Add the linear solves and return the combined compliance of the load cases."""
    if problem.is_lattice:
        net.lattice_interpolation = LatticeInterpolation(
            law, problem.penal, problem.E0, problem.Emin / problem.E0)
        stiffness = net.lattice_interpolation(net.projected, net.cell_density)
    else:
        gravity = any(case.gravity is not None for case in cases)
        stiffness = SimpInterpolation(
            problem.Emin, problem.E0, problem.penal,
            linear_below=SELF_WEIGHT_LINEAR_DENSITY if gravity else 0.0,
        )(net.projected)
    solve_module = make_elastic_solve_module(pym)
    elasticity = None
    weighted = []
    for case in cases:
        solver = solve_module(
            domain, case.force, fixed, problem.nu, cancel_callback=cancel, elasticity=elasticity,
            constitutive=cubic_constitutive_basis() if problem.is_lattice else None,
        )
        # The load cases have the same supports, so they share one stiffness operator.
        elasticity = solver.elasticity
        net.solvers.append(solver)
        if case.gravity is None:
            force = case.force
            displacement = solver(stiffness)
        else:
            force = BodyForce(case.gravity, case.force)(net.projected)
            displacement = solver(stiffness, force)
        compliance = pym.EinSum(expression="i,i->")(displacement, force)
        compliance.tag = f"compliance of {case.name}"
        net.displacements.append(displacement)
        net.case_compliances.append(compliance)
        weighted.append(pym.MathExpression(expression=f"{case.weight}*inp0")(compliance))
    if len(weighted) == 1:
        return weighted[0]
    if problem.load_aggregation == "worst_case":
        return pym.PNorm(p=problem.load_pnorm_p)(Concatenate()(*weighted))
    return pym.MathExpression(
        expression=" + ".join(f"inp{index}" for index in range(len(weighted))))(*weighted)


def _add_stress_limit(net: DensityNetwork, problem: TopologyOptVoxelProblem, domain: Any) -> None:
    """P-norm of the von Mises stress over all elements and load cases."""
    squares = []
    for displacement in net.displacements:
        stress = pym.Stress(domain=domain, e_modulus=problem.E0, poisson_ratio=problem.nu)(displacement)
        squares.append(RelaxedVonMisesSquared(problem.stress_penalty)(stress, net.projected))
    everywhere = squares[0] if len(squares) == 1 else Concatenate()(*squares)
    # A P-norm is always above the largest value. The factor corrects it to the largest stress
    # once per iteration, not between the trial steps of GCMMA: GCMMA accepts a step only if its
    # approximation lies above the response, so the response must not change in between.
    net.stress_scaling = StressScaling("max", damping=problem.stress_scaling_damping)
    net.stress_squared = pym.PNorm(p=0.5 * problem.stress_pnorm_p, scaling=net.stress_scaling)(everywhere)
    net.stress_limit = pym.MathExpression(
        expression=f"inp0/{problem.allowable_stress ** 2} - 1.0")(net.stress_squared)
    net.stress_limit.tag = "stress limit"


def build_network(
    problem: TopologyOptVoxelProblem,
    domain: Any,
    region: DesignRegion,
    cases: list[StructuralCase],
    fixed: np.ndarray,
    *,
    law: Any = None,
    cancel: Any = None,
) -> DensityNetwork:
    """Build the network of a study; *law* is the homogenized material of a lattice."""
    design, cell_design = _starting_design(problem, region)
    with pym.Network() as network:
        smooth = _smooth(design, problem, domain, region,
                         _empty_surroundings(problem, domain, region, cases, fixed))
        filtered = Clamp(region.active, region.prescribed)(smooth)
        if problem.draw_direction != "None":
            smooth = DrawDirection(domain.elements, problem.draw_direction)(filtered)
            filtered = Clamp(region.active, region.prescribed)(smooth)
        if problem.manufacturing is not None:
            part, kept = (mask[domain.elements] for mask in (region.part, region.part & ~region.active))
            smooth = ManufacturingFilter(domain.elements, problem.manufacturing, part, kept, problem.edges)(filtered)
            filtered = Clamp(region.active, region.prescribed)(smooth)
        projection = Projection(PROJECTION_BETA_FIRST, 0.5)
        projected = Clamp(region.active, region.prescribed)(projection(filtered))
        net = DensityNetwork(
            network=network, design=design, cell_design=cell_design, smooth=smooth,
            filtered=filtered, projected=projected, material=projected, cell_density=None, projection=projection,
            compliance=None, goal=None, scaled_goal=None, volume_limit=None,
        )
        if problem.is_lattice:
            net.cell_density = Clamp(region.active, 1.0)(_smooth(cell_design, problem, domain, region))
            net.material = ElementProduct()(projected, net.cell_density)
        net.compliance = _compliance(net, problem, domain, cases, fixed, law, cancel)
        fraction = MaterialFraction(region.part)(net.material)
        net.volume_module = VolumeLimit(region.fraction_limit)
        net.volume_limit = net.volume_module(fraction)
        net.volume_limit.tag = "volume limit"
        if problem.minimizes_mass:
            net.goal = fraction
        else:
            net.goal = net.compliance
        net.scaled_goal = pym.Scaling(scaling=100.0)(net.goal)
        net.scaled_goal.tag = "goal"
        if problem.stress_constraint_enabled:
            _add_stress_limit(net, problem, domain)
    net.least_fraction = region.minimum_fraction
    if problem.draw_direction != "None" or problem.manufacturing is not None:
        net.least_fraction = _fraction_at(net, region, MINIMUM_DENSITY)
        if problem.limits is None and net.least_fraction > region.fraction_limit:
            raise ValueError(
                f"The non-design material and what no tool can remove around it fill "
                f"{problem.cad_fraction(net.least_fraction):.1%} of the design space, and "
                f"{problem.cad_fraction(region.fraction_limit):.1%} is allowed. Allow more, or change the tool.")
        _start_at_the_volume_limit(net, region)
    return net


def _fraction_at(net: DensityNetwork, region: DesignRegion, density: float) -> float:
    """The material as a share of the part when all design variables have this value."""
    net.design.state = region.clamp(np.full(region.active.size, density))
    net.stage_until(net.material).response()
    return float(np.mean(net.material.state[region.part]))


def _start_at_the_volume_limit(net: DensityNetwork, region: DesignRegion) -> None:
    """Lower the uniform start when dies or tools, which leave material behind, fill the design beyond its limit."""
    low, high = MINIMUM_DENSITY, region.active_fraction
    for _ in range(20):
        middle = 0.5 * (low + high)
        if _fraction_at(net, region, middle) > region.fraction_limit:
            high = middle
        else:
            low = middle
