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
from .size_control import SizeControl, least_volume, voxels_with_conditions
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
        self._continue: Callable[[IterationCallback | None], TopologyOptVoxelResult] | None = None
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

    def set_volume(self, share: float, callback: IterationCallback | None = None) -> TopologyOptVoxelResult:
        """Go on from the last design to this *share* of the part, and return the new one.

        For the lightest design. An analysis of the finished shape can ask for more material than the voxels, or less.
        """
        if self._continue is None or self._control is None:
            raise RuntimeError("Only a finished run for the lightest design can go on.")
        self._control.target = min(1.0, max(share, self._least_volume))
        return self._go_on(callback)

    def add_volume(self, share: float, callback: IterationCallback | None = None) -> TopologyOptVoxelResult:
        """Go on from the last design with this much more material, as a share of the part, and return the new one.

        For the stiffest design of a given mass. The finished shape can be a little heavier than the voxels.
        """
        if self._continue is None or self._control is not None:
            raise RuntimeError("Only a finished run for a given mass can go on.")
        self._volume.limit = min(1.0, max(self._volume.limit + share, self._least_volume))
        return self._go_on(callback)

    def _go_on(self, callback: IterationCallback | None) -> TopologyOptVoxelResult:
        self._reporting = False
        with kernel_threads():
            return self._continue(callback)

    @property
    def volume_limit(self) -> float:
        """Current fraction of active and prescribed voxels after mass corrections."""
        return self._volume.limit

    @property
    def least_volume(self) -> float:
        """Share of the part that no design can go below."""
        return self._least_volume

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
        self.with_conditions = np.any(voxels_with_conditions(domain, cases, fixed), axis=0)
        optimizer = choose_optimizer(problem, gravity=any(c.gravity is not None for c in cases))
        law = lattice_law(problem.lattice_family, problem.nu, problem.lattice_min_density,
                          problem.lattice_max_density) if problem.is_lattice else None
        net = build_network(problem, domain, region, cases, fixed, law=law, cancel=self._cancelled)
        net.network.response()

        control = None if problem.limits is None else SizeControl(
            problem.limits, problem, domain, region, net, cases, fixed)
        run = _Run(problem, domain, region, net, optimizer, control)
        update_design = make_design_update(optimizer, problem, region, net)
        schedule = ProjectionSchedule(problem)

        def optimize(progress: IterationCallback | None) -> TopologyOptVoxelResult:
            self._iterate(run, update_design, schedule, progress)
            self._reporting = True
            run.describe(cases)
            return run.result

        optimize(callback)
        if not problem.is_lattice:
            self._control, self._continue = control, optimize
            self._volume, self._least_volume = net.volume_module, least_volume(net)
        if problem.is_lattice:
            run.describe_lattice(law, cases)
        run.result.performance = {
            "total_seconds": perf_counter() - started,
            "grid_shape": list(problem.shape),
            "load_cases": len(cases),
            "linear_solver": net.solvers[0].elasticity.statistics,
        }
        return run.result

    def _iterate(self, run: _Run, update_design: Callable[[], None], schedule: ProjectionSchedule,
                 callback: IterationCallback | None) -> None:
        problem, result, control = self.problem, run.result, run.control
        convergence = ConvergenceTest(problem)
        result.converged = False
        # A stop can interrupt a solve half way. The result is then the last complete iteration.
        accepted = None
        # The lightest complete design that keeps its limits, for a search that does not end
        lightest, smallest = None, 0.0
        first = result.n_iter + 1
        for iteration in range(first, first + problem.max_iter):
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
                result.objective_history[-1], change,
                final_level=schedule.complete, acceptable=run.acceptable(),
            ):
                result.converged = True
                result.message = f"Converged in {iteration} iterations"
                return
            if control is None or not schedule.complete:
                continue
            if control.target is None:
                if control.connected and control.use <= 1.02 and (lightest is None or run.volume_fraction() < smallest):
                    lightest, smallest = accepted, run.volume_fraction()
                if control.impossible():
                    result.message = "The full design space does not keep the limits"
                    return
                if lightest is not None and control.exhausted():
                    run.restore(lightest)
                    result.converged = True
                    result.message = f"Converged in {iteration} iterations"
                    return
            control.adjust()
        if self.stop_requested:
            result.stopped = True
            result.message = f"Stopped by user after {result.n_iter} iterations"
            if accepted is not None:
                run.restore(accepted)
            return
        result.message = f"Maximum iterations ({problem.max_iter}) reached"
        if lightest is not None:
            run.restore(lightest)
        grey = grey_fraction(run.net.projected.state, run.region)
        if grey > MAXIMUM_GREY_FRACTION:
            result.message += f"; {grey:.0%} of the design space is still at intermediate density"


class _Run:
    """The present design of a run and its history."""

    def __init__(self, problem: TopologyOptVoxelProblem, domain: Any, region: DesignRegion,
                 net: Any, optimizer: str, control: SizeControl | None = None) -> None:
        self.problem, self.region, self.net, self.control = problem, region, net, control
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
        result.volume_history.append(self.volume_fraction())
        if self.control is not None:
            self.control.measure()
            result.measured_stress_history.append(self.control.stress)
            result.displacement_history.append(self.control.displacement)
        return change

    def volume_fraction(self) -> float:
        """The material as a share of the voxels of the part."""
        return float(np.mean(self.net.material.state[self.region.part]))

    def volume_reached(self) -> bool:
        """Whether the design keeps the volume limit and uses all of it.

        More material is always stiffer, so a compliance optimum is on the limit. A minimum mass has no
        volume to reach.
        """
        fraction, limit = self.volume_fraction(), self.net.volume_module.limit
        return volume_within(fraction, limit) and (self.problem.minimizes_mass or fraction >= 0.99 * limit)

    def acceptable(self) -> bool:
        """Whether the present design meets the limits and could be an optimum."""
        problem, region = self.problem, self.region
        if problem.stress_constraint_enabled:
            allowed = problem.allowable_stress * (1.0 + max(problem.tol, 0.005))
            if self.result.stress_history[-1] > allowed:
                return False
        if not self.volume_reached():
            return False
        if self.control is not None and not self.control.settled():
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
        if self.control is not None:
            # This can be an earlier design than the last one in the histories.
            self.net.volume_module.limit = self.volume_fraction()
            self.control.measure()
            result = self.result
            for history, value in (
                    (result.compliance_history, float(self.net.compliance.state)),
                    (result.objective_history, float(self.net.goal.state)),
                    (result.volume_history, self.volume_fraction()),
                    (result.measured_stress_history, self.control.stress),
                    (result.displacement_history, self.control.displacement)):
                history[-1] = value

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
