# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The optimization loop."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np

from ..verification.fea_limits import volume_within
from .design_region import DesignRegion, design_region
from .grid_kernels import kernel_threads
from .load_cases import structural_cases, supported_dofs
from .problem import MMA_FAMILY, TopologyOptVoxelProblem
from .projection import grey_fraction, volume_preserving_eta
from .pymoto_runtime import import_pymoto
from .results import TopologyOptVoxelResult
from .stopping import MAXIMUM_GREY_FRACTION, ConvergenceTest, ProjectionSchedule

# Called after every iteration with its number, the result so far, the smooth densities before the
# projection, and the share of the part that the design fills
IterationCallback = Callable[[int, TopologyOptVoxelResult, np.ndarray, float], None]


def choose_optimizer(problem: TopologyOptVoxelProblem, *, gravity: bool) -> str:
    """The optimizer of a study; "Auto" finds it, a chosen one must fit.

    Gravity needs GCMMA: under its own weight the compliance is not monotonic in the densities, so
    the approximations of OC and MMA oscillate. OC has one field and one volume limit.
    """
    requirements = [
        (gravity, {"GCMMA"}, "gravity loads"),
        (problem.minimizes_mass, MMA_FAMILY, "a minimum mass goal"),
        (problem.stress_constraint_enabled, MMA_FAMILY, "a stress limit"),
        (problem.draw_direction != "None", MMA_FAMILY, "a draw direction"),
        (problem.is_lattice, MMA_FAMILY, "a lattice optimization"),
    ]
    if problem.optimizer == "AUTO":
        return "GCMMA" if any(needed for needed, _, _ in requirements[:3]) else "MMA"
    for needed, allowed, reason in requirements:
        if needed and problem.optimizer not in allowed:
            raise ValueError(
                f"The {problem.optimizer} optimizer cannot solve {reason}. "
                f"Select {', '.join(sorted(allowed))} or Auto as the optimizer."
            )
    return problem.optimizer


class TopologyOptVoxelSolver:
    """Optimize the densities of a voxel grid with SIMP and a projection."""

    def __init__(self, problem: TopologyOptVoxelProblem,
                 stop_callback: Callable[[], bool] | None = None) -> None:
        self.problem = problem
        self.stop_callback = stop_callback
        self.stop_requested = False
        # The report of a stopped design still needs its solves.
        self._reporting = False

    def stop(self) -> None:
        self.stop_requested = True

    def _cancelled(self) -> bool:
        """Asked during the linear solves, so a stop does not wait for the end of the iteration."""
        if not self.stop_requested and self.stop_callback is not None:
            self.stop_requested = bool(self.stop_callback())
        return self.stop_requested and not self._reporting

    def run(self, callback: IterationCallback | None = None) -> TopologyOptVoxelResult:
        """Optimize until the design has converged, the user stops or the iterations end."""
        with kernel_threads():
            return self._run(callback)

    def _run(self, callback: IterationCallback | None) -> TopologyOptVoxelResult:
        from .design_update import make_design_update
        from ..manufacturing.cell_material import lattice_law
        from .network import build_network

        started = perf_counter()
        problem = self.problem
        domain = import_pymoto().VoxelDomain(
            *problem.shape, **dict(zip(("unitx", "unity", "unitz"), problem.edges)))
        region = design_region(domain, problem)
        fixed = supported_dofs(domain, problem.bc)
        cases = structural_cases(domain, problem, fixed)
        optimizer = choose_optimizer(problem, gravity=any(c.gravity is not None for c in cases))
        law = lattice_law(problem.lattice_family, problem.nu, problem.lattice_min_density,
                          problem.lattice_max_density) if problem.is_lattice else None
        net = build_network(problem, domain, region, cases, fixed, law=law, cancel=self._cancelled)
        net.network.response()

        run = _Run(problem, domain, region, net, optimizer)
        self._iterate(run, make_design_update(optimizer, problem, region, net), callback)
        self._reporting = True
        run.describe(cases)
        if problem.is_lattice:
            run.describe_lattice(law, cases)
        run.result.performance = {
            "total_seconds": perf_counter() - started,
            "grid_shape": list(problem.shape),
            "load_cases": len(cases),
            "linear_solver": net.solvers[0].elasticity.statistics,
        }
        return run.result

    def _iterate(self, run: _Run, update_design: Callable[[], None],
                 callback: IterationCallback | None) -> None:
        problem, result = self.problem, run.result
        schedule, convergence = ProjectionSchedule(problem), ConvergenceTest(problem)
        # A stop can interrupt a solve half way. The result is then the last complete iteration.
        accepted = None
        for iteration in range(1, problem.max_iter + 1):
            if self.stop_requested:
                break
            previous = [signal.state.copy() for signal in run.net.variables]
            try:
                # The network holds the response of the present design, so the step comes first and
                # the projection changes afterwards. Every iteration needs one solve per load case.
                update_design()
                if schedule.advance(iteration, convergence.objective_change):
                    convergence.restart()
                    run.sharpen_projection(schedule.beta)
                run.net.network.response()
            except InterruptedError:
                if accepted is None:
                    raise
                break
            change = run.record(iteration, previous)
            accepted = run.net.states()
            if callback is not None:
                callback(iteration, result, run.grid(run.net.smooth.state), run.retained_share())
            if convergence.update(
                iteration, result.objective_history[-1], change,
                iterations_at_level=iteration - schedule.last_step if schedule.complete else 0,
                acceptable=run.acceptable(),
            ):
                result.converged = True
                result.message = f"Converged in {iteration} iterations"
                return
        if self.stop_requested:
            result.stopped = True
            result.message = f"Stopped by user after {result.n_iter} iterations"
            if accepted is not None:
                run.restore(accepted)
            return
        result.message = f"Maximum iterations ({problem.max_iter}) reached"
        grey = grey_fraction(run.net.projected.state, run.region)
        if grey > MAXIMUM_GREY_FRACTION:
            result.message += f"; {grey:.0%} of the design space is still at intermediate density"


class _Run:
    """The present design of a run and its history."""

    def __init__(self, problem: TopologyOptVoxelProblem, domain: Any, region: DesignRegion,
                 net: Any, optimizer: str) -> None:
        self.problem, self.region, self.net = problem, region, net
        self.elements = domain.elements
        self.result = TopologyOptVoxelResult(
            density=self.material_grid(),
            optimizer_used=optimizer,
            min_source_volfrac=region.minimum_fraction,
            passive_source_volfrac=region.prescribed_fraction,
        )

    def grid(self, values: np.ndarray) -> np.ndarray:
        """Element values as an array [ix, iy, iz]."""
        return np.asarray(values, dtype=float)[self.elements]

    def retained_share(self) -> float:
        """Share of the part that the design fills."""
        return float(np.mean(self.net.projected.state[self.region.part]))

    def material_grid(self) -> np.ndarray:
        return self.grid(self.region.clamp(self.net.material.state))

    def sharpen_projection(self, beta: float) -> None:
        projection = self.net.projection
        projection.beta = beta
        if self.problem.minimizes_mass or self.problem.is_lattice:
            return
        # The threshold changes only together with beta, because its derivative is not part of the
        # sensitivities.
        self.net.stage_until(self.net.filtered).response()
        projection.eta = volume_preserving_eta(self.net.filtered.state, beta, self.region)

    def record(self, iteration: int, previous: list[np.ndarray]) -> float:
        """Add the present design to the history; return its mean density change."""
        result, net = self.result, self.net
        change = float(np.mean([
            np.mean(np.abs(signal.state - before)[self.region.active])
            for signal, before in zip(net.variables, previous)
        ]))
        result.n_iter = iteration
        result.compliance_history.append(float(net.compliance.state))
        result.objective_history.append(float(net.goal.state))
        result.change_history.append(change)
        result.beta_history.append(net.projection.beta)
        result.projection_eta_history.append(net.projection.eta)
        if net.stress_squared is not None:
            squared = float(np.asarray(net.stress_squared.state).reshape(-1)[0])
            result.stress_history.append(float(np.sqrt(max(squared, 0.0))))
        return change

    def acceptable(self) -> bool:
        """Whether the present design meets the limits and could be an optimum."""
        problem, region = self.problem, self.region
        if problem.stress_constraint_enabled:
            allowed = problem.allowable_stress * (1.0 + max(problem.tol, 0.005))
            if self.result.stress_history[-1] > allowed:
                return False
        fraction = float(np.mean(self.net.material.state[region.part]))
        limit = region.fraction_limit
        if not volume_within(fraction, limit):
            return False
        # More material is always stiffer, so an optimum uses nearly all of it.
        if not problem.minimizes_mass and fraction < limit - max(0.01, 0.03 * limit):
            return False
        # A penalized design that stays mostly grey is a search that got stuck.
        return problem.penal <= 1.0 or (
            grey_fraction(self.net.projected.state, region) <= MAXIMUM_GREY_FRACTION)

    def restore(self, states: list[tuple[Any, np.ndarray]]) -> None:
        """Return to the last recorded design."""
        for signal, state in states:
            signal.state = state
        self.net.projection.beta = self.result.beta_history[-1]
        self.net.projection.eta = self.result.projection_eta_history[-1]

    def describe(self, cases: list[Any]) -> None:
        """Write the fields and the load cases of the present design to the result."""
        result, net = self.result, self.net
        result.density = self.material_grid()
        result.recovery_density = self.grid(net.smooth.state)
        result.projection_beta, result.projection_eta = net.projection.beta, net.projection.eta
        result.case_compliances = {
            case.name: float(np.asarray(signal.state).reshape(-1)[0])
            for case, signal in zip(cases, net.case_compliances)
        }
        result.case_max_displacements = {
            case.name: float(np.max(np.linalg.norm(signal.state.reshape(-1, 3), axis=1)))
            for case, signal in zip(cases, net.displacements)
        }

    def describe_lattice(self, law: Any, cases: list[Any]) -> None:
        """Add the two fields and the zones of a lattice."""
        from .lattice_material import lattice_threshold, lattice_zone_report

        result, net = self.result, self.net
        result.formulation_used = f"Lattice (homogenized {law.cell_type})"
        result.lattice_existence = self.grid(net.projected.state)
        result.lattice_cell_density = self.grid(net.cell_density.state)
        result.lattice = lattice_zone_report(
            self.problem, law, net.lattice_interpolation, net.solvers, cases, net.projected.state,
            net.cell_density.state, self.region.active, self.region.part, net.case_compliances,
            lattice_threshold(self.problem, net.projected.state, net.cell_density.state, self.region.part))
