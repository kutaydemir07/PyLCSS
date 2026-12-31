# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Check the inputs of a study and set up the topology optimization problem."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pylcss.cae.studies.settings import require_number
from pylcss.input_values import as_bool

from ..configuration.length_scale import LengthScale, resolve_physical_length_scale
from ..configuration.design_goals import normalize_design_goal
from ..configuration.voxel_meshing import (
    VoxelMeshPlan,
    available_voxel_memory_bytes,
    voxel_mesh_plan,
)
from ..geometry.non_design import chosen_faces, non_design_layers
from ..optimization.problem import TopologyOptVoxelProblem
from .boundary_mapping import map_boundary_conditions
from .geometry_mapping import Bounds, mesh_bounds, design_domain_volume
from .voxelization import density_cutoff_value, design_domain_grid, non_design_mask


@dataclass(frozen=True)
class PreparedTopologyStudy:
    """A checked problem and the geometry that it came from."""

    problem: TopologyOptVoxelProblem
    # The part as the study gives it, and its non-design layers
    part: Any
    non_design_shapes: tuple[Any, ...]
    # The faces with a load, a support or a non-design layer. The other edges of the part get rounded with
    # the design. A lattice keeps all edges, so it has None.
    sharp_faces: tuple[Any, ...] | None
    # Bounds of the voxel grid. They contain the bounds of the part.
    bounds: Bounds
    mesh: VoxelMeshPlan
    length_scale: LengthScale
    material: dict[str, Any]
    design_goal: str
    # Loads and supports on an edge or a vertex, which has no area
    conditions_without_area: int


def limits_stress(settings: Any) -> bool:
    return (normalize_design_goal(settings.get_property("design_goal")) == "Minimum Mass Under Stress"
            or as_bool(settings.get_property("stress_constraint")))


def topology_length_scale(settings: Any, mesh: VoxelMeshPlan) -> LengthScale:
    """The minimum member size of these settings on their grid."""
    return resolve_physical_length_scale(
        mesh.bounds, mesh.shape, settings.get_property("topology_minimum_solid_size_mm"))


def plan_topology_voxel_mesh(settings: Any, bounds: Bounds, voxel_size: float | None = None) -> VoxelMeshPlan:
    """The voxel grid of these settings, or with another *voxel_size*. The panel uses it for its estimate."""
    plan = voxel_mesh_plan(
        bounds,
        settings.get_property("voxel_mesh_quality"),
        voxel_size=float((settings.get_property("voxel_size") if voxel_size is None else voxel_size) or 0),
        minimum_member_size=float(settings.get_property("topology_minimum_solid_size_mm") or 0),
        available_memory_bytes=available_voxel_memory_bytes(),
    )
    # The grid can be larger than the part. A symmetry plane is the middle of the grid, so the part
    # has to be in the middle too.
    symmetry = str(settings.get_property("symmetry_axes") or "None").upper()
    if symmetry == "NONE":
        return plan
    padding = np.maximum(0.0, plan.bounds[1] - plan.source_bounds[1])
    offset = 0.5 * padding * np.asarray([axis in symmetry for axis in "XYZ"])
    return replace(plan, bounds=(plan.bounds[0] - offset, plan.bounds[1] - offset))


def prepare_topology_study(settings: Any) -> PreparedTopologyStudy | None:
    """The checked problem of a study, or None after an error was set."""
    try:
        return _prepare(settings)
    except (TypeError, ValueError, OverflowError) as exc:
        settings.set_error(str(exc))
        return None


def _condition_faces(conditions: list[dict[str, Any]]) -> list[Any]:
    """The CAD faces that carry these supports and loads."""
    shapes = [shape for condition in conditions
              for shape in condition.get("geometries") or [condition.get("geometry")] if shape is not None]
    return [shape for shape in shapes if shape.ShapeType() == "Face"]


def _prepare(settings: Any) -> PreparedTopologyStudy:
    drawn = part = settings.get_input_value("design_domain", None)
    # A generative study puts its design space together from several bodies.
    bodies = settings.get_input_value("design_bodies")
    if bodies:
        part = bodies["body"]
    part_bounds = mesh_bounds(part)
    if part_bounds is None:
        raise ValueError("The design space has no valid CAD solid.")
    mesh = plan_topology_voxel_mesh(settings, part_bounds)
    if mesh.resource_error():
        raise ValueError(mesh.resource_error())
    bounds = mesh.bounds
    length_scale = topology_length_scale(settings, mesh)

    supports = list(settings.get_input_value("supports", None) or [])
    loads = list(settings.get_input_value("loads", None) or [])
    load_cases = list(settings.get_input_value("load_cases", None) or [])
    conditions = map_boundary_conditions(supports, loads, load_cases, bounds)
    if not conditions.has_support():
        raise ValueError("Topology optimization needs at least one support.")
    if not any(case.has_load() for case in conditions.load_cases):
        raise ValueError("Topology optimization needs at least one load that is not zero.")

    layers = non_design_layers(settings, drawn).shapes
    faces = chosen_faces(settings, drawn) if settings.get_property("optimization_type") != "Lattice" else ()
    if bodies:
        layers = (*layers, *bodies["preserved"])
    design_domain = design_domain_grid(part, bounds, mesh.shape)
    if design_domain is None or not np.any(design_domain):
        raise ValueError("The design space could not be voxelized. Close the gaps of the imported "
                         "surface or use a valid CAD solid.")
    material = settings.get_input_value("material", None) or {}
    goal = normalize_design_goal(settings.get_property("design_goal"))
    problem = _build_problem(
        settings, goal, material, mesh, length_scale, conditions, design_domain,
        non_design_mask(layers, bounds, design_domain), design_domain_volume(part))
    return PreparedTopologyStudy(
        problem=problem, part=part, non_design_shapes=layers,
        sharp_faces=None if problem.is_lattice else (
            *faces, *_condition_faces([*supports, *loads])),
        bounds=bounds, mesh=mesh,
        length_scale=length_scale, material=material, design_goal=goal,
        conditions_without_area=sum(
            str(condition.get("selection_entity_type") or "").title() in {"Edge", "Vertex"}
            for condition in [*supports, *loads]),
    )


def _allowable_stress(settings: Any, material: dict[str, Any]) -> float:
    """The yield strength divided by the required safety factor, as in the FEA of the result."""
    strength = require_number(
        material.get("yield_strength"), "Yield strength of the material (stress limit)", positive=True)
    return strength / require_number(
        settings.get_property("validation_yield_safety_factor"), "Required yield safety factor", minimum=1.0)


def _build_problem(
    settings: Any, goal: str, material: dict[str, Any], mesh: VoxelMeshPlan,
    length_scale: LengthScale, conditions: Any, design_domain: np.ndarray,
    non_design: np.ndarray, part_volume: float | None,
) -> TopologyOptVoxelProblem:
    def number(name: str, label: str) -> float:
        return require_number(settings.get_property(name), label)

    minimum_mass = goal == "Minimum Mass Under Stress"
    stress_limit = limits_stress(settings)
    stiffness = require_number(material.get("E"), "Young's modulus", positive=True)
    # Whole elements rarely add up to the exact part. The volume limit is a fraction of the part, so
    # the solver gets the same amount of material as a fraction of its elements.
    grid_volume = np.count_nonzero(design_domain) * float(np.prod(mesh.voxel_edges))
    grid_to_part = grid_volume / (part_volume or grid_volume)
    volume_limit = number("volfrac", "Maximum volume fraction")
    if 0.0 < volume_limit <= 1.0:
        volume_limit = min(1.0, volume_limit / grid_to_part)
    return TopologyOptVoxelProblem(
        shape=mesh.shape,
        edges=tuple(mesh.voxel_edges),
        bc=conditions,
        design_domain=design_domain,
        passive_solid_mask=non_design,
        E0=stiffness,
        # The stiffness of empty elements keeps the matrix positive definite.
        Emin=stiffness * 1e-9,
        nu=require_number(material.get("nu"), "Poisson's ratio"),
        mass_density=require_number(material.get("rho"), "Material density", minimum=0.0),
        penal=number("penal", "Penalization"),
        volfrac=volume_limit,
        grid_to_cad_volume=grid_to_part,
        rmin=length_scale.filter_radius,
        minimum_solid_size=length_scale.minimum_solid_size,
        keeps_member_volume=bool(settings.get_input_value("keeps_member_volume")),
        symmetry_axes=settings.get_property("symmetry_axes"),
        extrusion_axis=settings.get_property("extrusion_axis"),
        draw_direction=settings.get_property("draw_direction"),
        manufacturing=settings.get_input_value("manufacturing"),
        limits=settings.get_input_value("design_limits"),
        objective_mode="minimum_mass" if minimum_mass else "compliance",
        load_aggregation=settings.get_property("load_aggregation"),
        stress_constraint_enabled=stress_limit,
        allowable_stress=_allowable_stress(settings, material) if stress_limit else 1.0,
        optimizer=settings.get_property("optimizer"),
        max_iter=int(number("max_iter", "Maximum iterations")),
        tol=number("tol", "Convergence tolerance"),
        material_model=("lattice" if settings.get_property("optimization_type") == "Lattice"
                        else "solid"),
        lattice_family=str(settings.get_property("lattice_type") or ""),
        lattice_min_density=number("lattice_min_density", "Minimum relative density"),
        lattice_max_density=number("lattice_max_density", "Maximum relative density"),
        retained_threshold=density_cutoff_value(settings.get_property("density_cutoff")),
    )
