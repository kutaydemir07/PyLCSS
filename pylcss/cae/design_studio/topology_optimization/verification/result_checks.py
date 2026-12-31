# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Checks of an optimized design and its recovered surface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..optimization.results import TopologyOptVoxelResult
from .fea_limits import volume_within


@dataclass
class ResultChecks:
    """The names of the failed checks, and the messages of all checks that found something."""

    failed: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def block(self, check: str, message: str) -> None:
        self.failed.append(check)
        self.messages.append(message)

    def advise(self, message: str) -> None:
        self.messages.append(message)


def check_topology_result(output: dict[str, Any], study: Any, result: TopologyOptVoxelResult,
                          recovered: Any, *, part_bodies: int) -> ResultChecks:
    """Compare a design with its limits and its surface with the optimized densities."""
    checks = ResultChecks()
    if study.conditions_without_area:
        checks.advise(
            f"{study.conditions_without_area} load(s) or support(s) act on an edge or vertex. Stresses "
            "there depend on the mesh size. Select a face if the real contact has an area.")
    _check_optimization(checks, output, study.problem, result)
    _check_bodies(checks, len(recovered.body_sizes), part_bodies)
    if recovered.surface is None:
        checks.block(
            "surface_recovery_missing",
            f"No surface could be made from the optimized density: {recovered.error} "
            "Use smaller elements or another retained threshold.")
        return checks
    if recovered.from_projected_density:
        checks.advise(
            "Smoothing the densities would have cut a load path, so the geometry was made from "
            "the projected densities. The surface can be rougher. Smaller elements avoid this.")
    _check_surface(checks, recovered.surface["surface_quality"], part_bodies)
    _check_recovered_volume(checks, output["recovery_volume_delta_pct"], study.problem.is_lattice)
    return checks


def _check_optimization(checks: ResultChecks, output: dict[str, Any], problem: Any,
                        result: TopologyOptVoxelResult) -> None:
    if not result.converged:
        checks.block(
            "optimizer_not_converged",
            f"You stopped the run after {result.n_iter} iterations. This is its last design; "
            "it has not converged."
            if result.stopped
            else f"Not converged after {result.n_iter} iterations. Raise the maximum iterations.")
    fraction, limit = output["final_vol_frac"], output["target_vol_frac"]
    # The lightest design has no volume limit; its limits are checked by the FEA.
    if problem.limits is None and not problem.keeps_member_volume and not volume_within(fraction, limit):
        checks.block(
            "topology_volume_constraint",
            f"The design fills {fraction:.1%} of the design space, and {limit:.1%} is allowed.")
    if problem.limits is None and result.min_source_volfrac > problem.volfrac + 1e-6:
        checks.block(
            "passive_material_exceeds_budget",
            "The non-design regions alone exceed the maximum volume fraction. Make them smaller or raise "
            "the maximum volume fraction.")
    if result.stress_history and result.stress_history[-1] > problem.allowable_stress * 1.01:
        checks.block(
            "topology_stress_constraint",
            f"The von Mises stress reaches {result.stress_history[-1]:.3g} MPa, and "
            f"{problem.allowable_stress:.3g} MPa is allowed. Raise the maximum volume fraction or lower the "
            "required yield safety factor."
            + (" The optimizer MMA can also lose the load path under a stress limit; set it to Automatic."
               if result.optimizer_used == "MMA" else ""))
    if problem.keeps_member_volume:
        # The mass and the FEA of this design are those of its surface, so the voxels need no further check.
        return
    grey = output["intermediate_density_fraction"]
    # Intermediate densities of a lattice are its cells.
    if grey > 0.10 and not problem.is_lattice:
        checks.advise(
            f"{grey:.1%} of the design space has intermediate densities, so the surface is a rough estimate. "
            "Raise the SIMP penalty or the maximum number of iterations.")
    volume_error = output["voxel_model_volume_error"]
    if abs(volume_error) > 0.02:
        checks.advise(
            f"The mesh has {abs(volume_error):.1%} {'more' if volume_error > 0 else 'less'} volume than the part, "
            "which is not a whole number of elements wide. Use smaller elements or an element size that "
            "divides the dimensions of the part.")


def _check_bodies(checks: ResultChecks, bodies: int, part_bodies: int) -> None:
    if bodies == 0:
        checks.block(
            "no_load_bearing_component",
            "The recovered geometry has no part that carries load. Check the retained threshold, "
            "the maximum volume fraction, the non-design regions, and the loads and supports.")
    elif bodies > part_bodies:
        checks.block(
            "disconnected_load_path",
            f"The optimized design falls into {bodies} separate pieces, but the design space has "
            f"{part_bodies}. Raise the maximum volume fraction, use smaller elements or a lower retained "
            "threshold, or change the non-design regions.")


def _check_surface(checks: ResultChecks, quality: dict[str, Any], part_bodies: int) -> None:
    if not quality["is_watertight"]:
        checks.block(
            "recovered_surface_not_watertight",
            "The recovered surface is not closed. Use smaller elements before you mesh or export it.")
    bodies = quality["positive_outer_shell_count"]
    if bodies > part_bodies:
        checks.block(
            "recovered_surface_disconnected",
            f"The recovered surface contains {bodies} separate bodies, but the design space has "
            f"{part_bodies}.")
    cavities = quality["negative_cavity_shell_count"]
    if cavities:
        checks.advise(
            ("The recovered part contains one sealed internal cavity. " if cavities == 1
             else f"The recovered part contains {cavities} sealed internal cavities. ")
            + "It cannot be machined or cast like this, and in 3D printing powder or resin stays "
            "inside. Fill the cavity or add a drain hole.")


def _check_recovered_volume(checks: ResultChecks, difference: float | None, lattice: bool) -> None:
    if difference is None:
        return
    reference = "optimized shape" if lattice else "optimized densities"
    if abs(difference) > 10.0:
        checks.block(
            "recovery_volume_drift",
            f"The volume of the recovered geometry differs from the volume of the {reference} by "
            f"{difference:+.1f}%. Use smaller elements or change the retained threshold.")
    elif abs(difference) > 5.0:
        checks.advise(
            f"The volume of the recovered geometry differs from the optimized volume by {difference:+.1f}%.")
