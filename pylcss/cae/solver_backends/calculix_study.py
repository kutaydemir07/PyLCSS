# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Solve a study with CalculiX: write its input file, run it and evaluate the results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix import run_calculix
from pylcss.cae.solver_backends.calculix_acting_shares import attach_acting_shares
from pylcss.cae.solver_backends.calculix_buckling import solve_buckling
from pylcss.cae.solver_backends.calculix_connections import Connections, connect_parts
from pylcss.cae.solver_backends.calculix_deck import study_deck
from pylcss.cae.solver_backends.calculix_heat_flows import attach_heat_flows
from pylcss.cae.solver_backends.calculix_missing_modes import (
    DRIVEN_VIBRATIONS,
    load_at_rest,
    warn_of_missing_modes,
)
from pylcss.cae.solver_backends.calculix_modes import check_modes
from pylcss.cae.solver_backends.calculix_nodal_results import correct_corner_stresses, undo_gap_averaging
from pylcss.cae.solver_backends.calculix_reactions import (
    REACTION_STEP_TYPES,
    StepReactions,
)
from pylcss.cae.solver_backends.calculix_restraint_check import check_model_is_held
from pylcss.cae.solver_backends.calculix_steps import (
    MODE_SUPERPOSITION_STEPS,
    THERMAL_STEPS,
    Step,
)
from pylcss.cae.solver_backends.calculix_study_loads import LoadCards, load_type
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.calculix_study_results import (
    MODE_SHAPE_ANALYSES,
    finish_study_result,
)
from pylcss.cae.solver_backends.calculix_study_steps import StudySteps
from pylcss.cae.solver_backends.calculix_study_supports import SupportCards
from pylcss.cae.solver_backends.calculix_wear import solve_slip_wear
from pylcss.cae.solver_backends.material_directions import is_composite
from pylcss.cae.solver_backends.plane_section import plane_section

_TEMPERATURE_TABLES = ("elastic_table", "expansion_table", "conductivity_table", "specific_heat_table", "density_table")
_VIBRATING_STEPS = MODE_SUPERPOSITION_STEPS | {"Modal"}


def solve_study(
    components: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    settings: Any,
    *,
    contact_pairs: Sequence[dict[str, Any]] = (),
    keyword_edits: Sequence[dict[str, Any]] = (),
    cancel_callback: Callable[[], bool] | None = None,
    job_name: str = "pylcss_calculix",
) -> dict[str, Any]:
    """Result of one load case.

    ``components`` are the parts with their mesh, material and beam section, ``settings`` the
    :class:`FEASolverSettings`, and ``contact_pairs`` the connections of named parts with their
    face selections resolved.
    """
    analysis = str(settings.get_property("analysis_type") or "Static Structural")
    warnings: list[str] = []
    model = DeckModel(components, warnings, knots=_has_direct_dynamics(settings))
    connections = _connect(model, settings, list(contact_pairs))
    model.lines.extend(connections.lines)
    support_cards = SupportCards(model)
    support_cards.write(supports, settings)
    load_cards = LoadCards(model, support_cards.bound_nodes)
    load_cards.write(loads)
    if analysis == "Static Structural" and not loads and not _moves_a_support(supports):
        raise SolverBackendError("Add at least one load or a non-zero prescribed displacement.")
    steps = StudySteps(model, support_cards, load_cards, settings, contact=connections.has_contact).build()
    _check(model, steps, support_cards, connections)

    temperature = _initial_temperature(settings, steps, loads, model.parts)
    deck = partial(
        study_deck, model,
        heading=f"PyLCSS {analysis}",
        fragments=[*support_cards.fragments, *load_cards.fragments],
        initial_temperature=temperature,
        radiation=load_cards.has_radiation,
        submodels=support_cards.submodel_specs,
        keyword_edits=keyword_edits,
    )
    solve = partial(
        run_calculix,
        config=settings.run_config(job_name, cancel_callback),
        mesh=model.viewer_mesh,
        node_count=len(model.points),
        expanded=model.has_sections,
        # Several threads of the equation solver give modes that differ from run to run.
        serial_equation_solver=any(step.step_type in _VIBRATING_STEPS for step in steps),
        work_files=support_cards.work_files,
    )

    def run(text: str) -> dict[str, Any]:
        solved = solve(text)
        correct_corner_stresses(solved, connections.contacts)
        undo_gap_averaging(solved, model.parts, support_cards.gap_nodes)
        return solved

    at_rest = load_at_rest(steps)
    # Solved first: the files of the analysis itself replace those of this step.
    deflection = _deflection(run(deck(at_rest, keyword_edits=()))) if at_rest and _is_held(
        model, support_cards, connections) else None
    if analysis == "Slip Wear":
        result = solve_slip_wear(
            lambda points: run(deck(steps, points=points)), model, connections, support_cards.held_axes, settings)
    elif any(step.step_type == "Buckling" for step in steps):
        result = solve_buckling(
            lambda trial: run(deck(trial)), steps, settings.initial_temperature())
    else:
        result = run(deck(steps))

    result["analysis_type"] = analysis
    result["visualization_mode"] = _first_view(result, analysis, settings, model.parts)
    result["warnings"].extend(warnings)
    if connections.reports:
        result["connections"] = connections.reports
    if "increments" not in result:  # Only the input file was asked for.
        return result
    if section := plane_section(model.parts[0].mesh):
        section.complete(result)
    check_modes(result, steps)
    if any(step.step_type in DRIVEN_VIBRATIONS for step in steps):
        sweep = analysis == "Steady-State Dynamics"
        warn_of_missing_modes(result, deflection, steps[-1].max_freq_hz if sweep else 0.0)
    # CalculiX finds the modes of a mode superposition in a step in front of those of the study.
    added_steps = len(result["deck_steps"]) - len(steps)
    volumes = [part.nodal_volume() for part in model.parts]
    if analysis not in MODE_SHAPE_ANALYSES:
        # Before the reactions, which count the time from the end of a preparing step.
        attach_acting_shares(result, steps, added_steps, support_cards.fragments, load_cards.fragments)
        StepReactions(
            result,
            steps=steps,
            basis_steps=added_steps,
            parts=model.parts,
            part_volumes=[float(volume.sum()) for volume in volumes],
            supports=support_cards.fragments,
            loads=load_cards.fragments,
            bolts=load_cards.pretensions,
        ).attach()
        attach_heat_flows(
            result, steps, added_steps, model.parts, support_cards.fragments, load_cards.fragments,
            support_cards.heat_nodes)
    finish_study_result(
        result, model, volumes,
        # The state that the modes of a loaded part belong to is no result of its own.
        hidden_steps=len(steps) - 1 if analysis in MODE_SHAPE_ANALYSES else added_steps,
        active_mode=int(settings.get_property("active_mode") or 1),
        deformation_scale=settings.get_property("deformation_scale"),
    )
    _warn_of_free_motion(result, steps)
    return result


def _has_direct_dynamics(settings: Any) -> bool:
    if settings.get_property("analysis_type") == "Multi-Step":
        return any(step.get("step_type") == "Dynamic" for step in settings.get_property("analysis_steps") or [])
    return settings.get_property("analysis_type") == "Dynamic"


def _moves_a_support(supports: list[dict[str, Any]]) -> bool:
    return any(np.any(np.asarray(support.get("displacement") or 0.0, dtype=float)) for support in supports)


def _connect(model: DeckModel, settings: Any, contact_pairs: list[dict[str, Any]]) -> Connections:
    """The ties and contacts of the solid parts."""
    parts = [part for part in model.parts if part.kind == "solid"]
    if len(parts) < 2:
        return Connections()
    options = settings.contact_options()
    connections = connect_parts(
        parts,
        tolerance=float(settings.get_property("connection_tolerance_mm")),
        connection_mode=str(settings.get_property("assembly_connection") or "Automatic Bonded"),
        warnings=model.warnings,
        contact_friction=float(settings.get_property("contact_friction") or 0.0),
        contact_stiffness=float(settings.get_property("contact_stiffness") or 0.0),
        contact_pairs=contact_pairs,
        contact_options=options,
        measure_gaps=bool(settings.input_file_dir),  # The gaps are shown with a written input file only.
    )
    if connections.has_contact and options.thermal and not options.gap_conductance > 0.0:
        model.warnings.append("No heat flows through the contact interfaces: the thermal gap conductance is off.")
    return connections


def _check(model: DeckModel, steps: list[Step], supports: SupportCards, connections: Connections) -> None:
    """Refuse a model that CalculiX solves without an error but not to a meaningful result."""
    kinds = {step.step_type for step in steps}
    if kinds & (_VIBRATING_STEPS | {"Dynamic"}):
        for part in model.parts:
            if not float(part.material.get("rho") or 0.0) > 0.0:
                raise SolverBackendError(f"{part.name}: this analysis needs a material density greater than zero.")
    if kinds & (REACTION_STEP_TYPES | {"Buckling"}) and "Complex Frequency" not in kinds:
        check_model_is_held(model, supports, connections.reports)


def _is_held(model: DeckModel, supports: SupportCards, connections: Connections) -> bool:
    try:
        check_model_is_held(model, supports, connections.reports)
    except SolverBackendError:
        return False
    return True


def _deflection(result: dict[str, Any]) -> np.ndarray | None:
    increments = result.get("increments")  # None if only the input file was asked for.
    return increments[-1]["displacement"] if increments else None


def _initial_temperature(
    settings: Any, steps: list[Step], loads: list[dict[str, Any]], parts: list[DeckPart],
) -> float | None:
    """The temperature of the model at the start, if the calculation depends on it."""
    needed = (
        any(step.step_type in THERMAL_STEPS for step in steps)
        or any(load_type(load) == "body_temperature" for load in loads)
        or any(part.material.get(name) for part in parts for name in _TEMPERATURE_TABLES))
    return settings.initial_temperature() if needed else None


def _first_view(result: dict[str, Any], analysis: str, settings: Any, parts: list[DeckPart]) -> str:
    """The result field that opens first."""
    if "wear_depth" in result:
        return "Wear Depth"
    chosen = str(settings.get_property("visualization") or "Von Mises Stress")
    if analysis == "Heat Transfer":
        return "Heat Flux" if chosen == "Heat Flux" else "Temperature"
    if chosen in {"Von Mises Stress", "Composite Failure Index"} and all(is_composite(part) for part in parts):
        # The von Mises stress says nothing about a ply. The index of older files was the same limit.
        return "Safety Factor"
    return chosen


def _warn_of_free_motion(result: dict[str, Any], steps: list[Step]) -> None:
    """A linear solve far beyond the size of the part means a stiffness of round-off size."""
    if any(step.nonlinear or step.step_type not in REACTION_STEP_TYPES for step in steps):
        return
    size = float(np.max(np.ptp(np.asarray(result["mesh"].p, dtype=float), axis=1)))
    largest = float(result.get("peak_displacement") or 0.0)
    if largest > 10.0 * size:
        result["warnings"].append(
            f"The largest displacement ({largest:.3g} mm) is {largest / size:.3g} times the part size, so the "
            "supports leave the part free to move or turn. Hold it in every direction.")
