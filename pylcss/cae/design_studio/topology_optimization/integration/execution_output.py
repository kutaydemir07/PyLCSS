# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The result of a topology optimization: densities, geometry, volumes and histories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from ..geometry.export_formats import topopt_export_formats
from ..geometry.non_design import design_domain_shape
from ..optimization.problem import TopologyOptVoxelProblem
from ..optimization.results import TopologyOptVoxelResult
from ..verification.fea_limits import judge_fea
from ..verification.result_checks import check_topology_result
from .execution_setup import PreparedTopologyStudy
from .geometry_mapping import bounds_payload
from .material_bodies import material_body_sizes
from .recovered_design import RecoveredDesign, recover_design


def density_view_cutoff(problem: TopologyOptVoxelProblem, cutoff: float) -> float:
    """The lowest density that the Density view shows.

    The density of a lattice is its material fraction. Inside the body it is at least the minimum
    cell density times the threshold.
    """
    return cutoff * problem.lattice_min_density if problem.is_lattice else cutoff


def topology_output(
    settings: Any,
    study: PreparedTopologyStudy,
    result: TopologyOptVoxelResult,
    stage: Callable[[str], None] = lambda label: None,
) -> dict[str, Any]:
    """Recover the surface of a solved study and put the result together."""
    problem = study.problem
    part = problem.design_domain
    density = np.asarray(result.density, dtype=float)
    recovered = recover_design(study, result, stage)

    output = {
        "type": "topopt_voxel",
        "design_goal": study.design_goal,
        "optimizer_used": result.optimizer_used,
        "source_cad_shape": design_domain_shape(study.part),
        "passive_regions": {
            "explicit_solid_shapes": list(study.non_design_shapes),
            "part": recovered.part,
            "sharp_faces": None if study.sharp_faces is None else list(study.sharp_faces)},
        "design_domain": part,
        "passive_solid_mask": problem.passive_solid_mask,
        "bounds": bounds_payload(study.bounds),
        "grid_shape": density.shape,
        "voxel_size": study.mesh.pitch,
        "physical_length_scale": {"minimum_solid_size": problem.minimum_solid_size},
        "density": density,
        "density_cutoff": recovered.threshold,
        "automatic_threshold": problem.retained_threshold is None,
        "display_density_cutoff": density_view_cutoff(problem, recovered.threshold),
        "recovered_shape": recovered.surface,
        "recovery_density": recovered.field,
        "recovery_cutoff": recovered.level,
        "surface_recovery_requested": True,
        "surface_recovery_error": recovered.error,
        "visualization_mode": (
            "Density" if problem.is_lattice or settings.get_property("visualization") == "Density"
            else "Recovered Surface"),
        "lattice_optimization": result.lattice,
        "lattice_existence": result.lattice_existence,
        "lattice_cell_density": result.lattice_cell_density,
        **_volumes(study, result, recovered),
        **_performance(problem, result),
        # Lets the geometry be rebuilt without optimizing again.
        "solver_result": result,
    }
    if problem.is_lattice:
        # For the stiffness of the cells that are generated later.
        output["lattice_loading"] = {
            "boundary": asdict(problem.bc), "case_exponent": problem.case_exponent,
            "youngs_modulus": problem.E0, "poissons_ratio": problem.nu}
    if recovered.surface is not None:
        output["cad_reconstruction"] = {"method": "On demand", "skipped": True, "editable": None}
    output["export_formats"] = list(topopt_export_formats(output))
    checks = check_topology_result(
        output, study, result, recovered, part_bodies=len(material_body_sizes(part, 0.5)))
    output["quality_gate"] = {"failed_checks": checks.failed}
    output["warnings"] = checks.messages
    return judge_fea(
        output,
        yield_strength=study.material.get("yield_strength"),
        safety_factor=settings.get_property("validation_yield_safety_factor"),
        displacement_limit=settings.get_property("validation_displacement_limit_mm"),
    )


def _volumes(study: PreparedTopologyStudy, result: TopologyOptVoxelResult,
             recovered: RecoveredDesign) -> dict[str, Any]:
    """Volumes in model units; fractions refer to the CAD part."""
    problem = study.problem
    part, density = problem.design_domain, np.asarray(result.density, dtype=float)
    voxel = float(np.prod(problem.edges))
    voxel_part_volume = np.count_nonzero(part) * voxel
    material_fraction = float(np.mean(density[part]))
    volume = material_fraction * voxel_part_volume
    surface_volume, reference = recovered.volume, volume
    design_volume = surface_volume
    if problem.is_lattice:
        # The surface encloses the cells, so its volume is that of the body around them.
        reference = np.count_nonzero(result.lattice_existence[part] >= recovered.threshold) * voxel
        design_volume = volume
    specific_mass = float(study.material.get("rho", 0.0))
    return {
        "target_vol_frac": min(1.0, problem.cad_fraction(problem.volfrac)),
        "final_vol_frac": problem.cad_fraction(material_fraction),
        "bounding_vol_frac": float(np.mean(density)),
        "intermediate_density_fraction": float(
            np.mean((density[part] > 0.1) & (density[part] < 0.9))),
        "voxel_model_volume_error": problem.grid_to_cad_volume - 1.0,
        "source_volume": voxel_part_volume / problem.grid_to_cad_volume,
        "total_volume": density.size * voxel,
        "volume": volume,
        "mass": volume * specific_mass,
        "density_equivalent_volume": volume,
        "density_equivalent_mass": volume * specific_mass,
        "recovered_design_volume": design_volume,
        "recovered_design_mass": None if design_volume is None else design_volume * specific_mass,
        "recovery_volume_delta_pct": (
            100.0 * (surface_volume / reference - 1.0) if surface_volume and reference > 0.0 else None),
    }


def course_of_run(problem: TopologyOptVoxelProblem, result: TopologyOptVoxelResult) -> dict[str, Any]:
    """The values of every iteration, also for a run that is not finished."""
    return {
        "objective_mode": problem.objective_mode,
        "stress_aggregation": (
            {"allowable_stress": problem.allowable_stress} if problem.stress_constraint_enabled else None),
        "iterations": len(result.compliance_history),
        "max_iterations": problem.max_iter,
        "compliance_history": list(result.compliance_history),
        "objective_history": list(result.objective_history),
        "change_history": list(result.change_history),
        "stress_history": list(result.stress_history),
        "beta_history": list(result.beta_history),
    }


def _performance(problem: TopologyOptVoxelProblem, result: TopologyOptVoxelResult) -> dict[str, Any]:
    """Values of the optimized densities and the course of the optimization."""
    def last(history: list[float]) -> float | None:
        return float(history[-1]) if history else None

    return {
        "compliance": last(result.compliance_history),
        "stress_pnorm": last(result.stress_history),
        "structural_cases": [
            {"name": name, "compliance": value,
             "maximum_displacement": result.case_max_displacements.get(name)}
            for name, value in result.case_compliances.items()
        ],
        "converged": result.converged,
        "stopped": result.stopped,
        "message": result.message,
        "performance": result.performance,
        **course_of_run(problem, result),
    }
