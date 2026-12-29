# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What keeps an FEA study from running: solver settings, steps, sections and contacts.

Every function returns the problems as sentences that name the setting to change.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from .settings import SettingsBlock, StudyError, require_number
from .shell_mesh import check_shell_thickness
from .solvers import FEA_ANALYSIS_TYPES, MODE_COUNT_ANALYSES, THERMAL_ANALYSES, TIMED_STEP_TYPES

if TYPE_CHECKING:
    from .model import Study


def is_positive(value: Any) -> bool:
    """Whether a setting is a number above zero; text that is no number is reported elsewhere."""
    try:
        return 0.0 < float(value or 0.0) < math.inf
    except (TypeError, ValueError):
        return False


class _Numbers:
    """Reads the numbers of a settings block and collects the ones out of range."""

    def __init__(self, solver: SettingsBlock) -> None:
        self.solver = solver
        self.issues: list[str] = []

    def read(self, name: str, label: str, **limits: Any) -> float | None:
        try:
            return require_number(self.solver.get_property(name), f"Solver: {label}", **limits)
        except StudyError as exc:
            self.issues.append(str(exc))
            return None

    def add(self, text: str) -> None:
        self.issues.append(f"Solver: {text}")


# -- solver settings ----------------------------------------------------------

def solver_issues(study: "Study", supports: list[Any], loads: list[Any]) -> list[str]:
    """Settings of the chosen analysis that CalculiX cannot solve with."""
    solver = study.solver
    analysis = str(solver.get_property("analysis_type") or "")
    if analysis not in FEA_ANALYSIS_TYPES:
        return ["Solver: choose an analysis type."]
    numbers = _Numbers(solver)
    if analysis in MODE_COUNT_ANALYSES:
        numbers.read("num_modes", "the number of modes", minimum=1)
    if analysis == "Modal":
        _search_range(numbers)
        if bool(solver.get_property("prestressed_modal")):
            if not supports:
                numbers.add("a prestressed modal analysis needs a support to carry its loads.")
            if not loads:
                numbers.add("a prestressed modal analysis needs a load to stress the part.")
    elif analysis == "Dynamic":
        alpha = numbers.read("dynamic_alpha", "the numerical damping α")
        if alpha is not None and not -1.0 / 3.0 <= alpha <= 0.0:
            numbers.add("the numerical damping α must be between -1/3 and 0.")
        _rayleigh(numbers)
    elif analysis == "Modal Dynamic":
        _damping(numbers)
        if study.mesh.get_property("mesh_type") in {"Shell", "Beam"}:
            # CalculiX 2.23 stops with a memory fault when the held node of an expanded shell or
            # beam has a rotation, in nonlinmpc called from dyna.c.
            numbers.add("CalculiX has no modal dynamic analysis of shells and beams. Choose Dynamic.")
    elif analysis == "Steady-State Dynamics":
        if _damping(numbers) == 0.0:
            numbers.add("a harmonic response analysis needs damping, or the response at a natural frequency is infinite.")
        low = numbers.read("ssd_min_freq_hz", "the lowest frequency", minimum=0.0)
        high = numbers.read("ssd_max_freq_hz", "the highest frequency", minimum=0.0)
        if low is not None and high is not None and high <= low:
            numbers.add("the highest frequency must be above the lowest frequency.")
        numbers.read("ssd_data_points", "the number of frequency points", minimum=2)
    elif analysis == "Complex Frequency":
        if not any(load.load_type == "Rotational Velocity" for load in loads):
            numbers.add("a complex frequency analysis needs a rotational velocity load.")
    elif analysis == "Multi-Step":
        numbers.issues.extend(_step_issues(study, supports, loads))
    elif analysis == "Slip Wear":
        numbers.issues.extend(_wear_issues(study))
    numbers.issues.extend(_temperature_issues(study, loads))
    _increments(study, analysis, numbers)
    return numbers.issues


def _temperature_issues(study: "Study", loads: list[Any]) -> list[str]:
    """What the materials and settings lack for a heat transfer or thermal stress."""
    heated = study.solver.procedures() & THERMAL_ANALYSES
    expands = heated - {"Heat Transfer"} or any(load.load_type == "Body Temperature" for load in loads)
    issues = []
    if heated or expands:
        try:
            study.solver.initial_temperature()
        except StudyError as exc:
            issues.append(str(exc))
    for part in study.parts:
        if heated and not part.material.has_thermal("conductivity"):
            issues.append(f"{part.name}: enter the thermal conductivity of the material.")
        if study.solver.stores_heat() and not part.material.has_thermal("specific_heat"):
            issues.append(f"{part.name}: enter the specific heat of the material.")
    if expands and not any(part.material.has_thermal("expansion") for part in study.parts):
        issues.append("No material has a thermal expansion, so temperature causes no stress. Enter it.")
    return issues


def _search_range(numbers: _Numbers) -> None:
    low = numbers.read("min_frequency_hz", "the range minimum", minimum=0.0)
    high = numbers.read("max_frequency_hz", "the range maximum", minimum=0.0)
    if low is not None and high and high <= low:
        numbers.add("the range maximum must be above the range minimum.")


def _rayleigh(numbers: _Numbers) -> list[float | None]:
    return [numbers.read("rayleigh_alpha", "Rayleigh α", minimum=0.0),
            numbers.read("rayleigh_beta", "Rayleigh β", minimum=0.0)]


def _damping(numbers: _Numbers) -> float | None:
    """Check the damping of a mode superposition; return its largest number."""
    if numbers.solver.get_property("damping_model") == "Rayleigh":
        values = _rayleigh(numbers)
        return None if None in values else max(values)
    ratio = numbers.read("modal_damping_ratio", "the damping ratio", minimum=0.0)
    if ratio is not None and ratio >= 1.0:
        numbers.add("the damping ratio must be below 1.")
    return ratio


def _increments(study: "Study", analysis: str, numbers: _Numbers) -> None:
    """Time period and increments of the analyses that are solved in increments."""
    solver = numbers.solver
    if analysis == "Multi-Step":
        periods = [step.get("time_period", 1.0) for step in study.steps
                   if str(step.get("step_type") or "Static") in TIMED_STEP_TYPES]
        try:
            period = min(map(float, periods), default=None)
        except (TypeError, ValueError):
            period = None  # reported with the step
    elif analysis in TIMED_STEP_TYPES and study.solves_in_increments():
        period = numbers.read("time_period", "the duration", positive=True)
    else:
        return
    if period is None or solver.get_property("step_controls") != "Manual":
        return
    initial = numbers.read("initial_increment", "the initial increment", positive=True)
    if bool(solver.get_property("direct_increment")):
        if initial is not None and initial > period:
            numbers.add(f"the increment must not exceed the duration of {period:g} s.")
        return
    smallest = numbers.read("min_increment", "the minimum increment", positive=True)
    largest = numbers.read("max_increment", "the maximum increment", positive=True)
    numbers.read("max_increments", "the maximum number of increments", minimum=1)
    if None not in (initial, smallest, largest) and not smallest <= initial <= largest <= period:
        numbers.add(
            "the increments must satisfy minimum ≤ initial ≤ maximum ≤ duration "
            f"({smallest:g}, {initial:g}, {largest:g} and {period:g} s)."
        )


def _step_issues(study: "Study", supports: list[Any], loads: list[Any]) -> list[str]:
    """Steps of a Multi-Step analysis and the target steps that name them."""
    from pylcss.cae.solver_backends.calculix_step_cards import parse_step_targets

    steps = study.steps
    if not steps:
        return ["Solver: a multi-step analysis needs at least one step (Solver > Steps)."]
    issues: list[str] = []
    names: list[str] = []
    for index, step in enumerate(steps, start=1):
        name = str(step.get("name") or "").strip()
        if not name:
            issues.append(f"Solver: step {index} has no name.")
        elif name.casefold() in {n.casefold() for n in names}:
            issues.append(f"Solver: two steps are named {name!r}.")
        names.append(name)
        if not is_positive(step.get("time_period", 1.0)):
            issues.append(f"Solver: the time period of step {name or index} must be greater than zero.")
    known = {n.casefold() for n in names}
    for item in [*supports, *loads]:
        if not item.has_property("step_name"):
            continue
        unknown = [t for t in parse_step_targets(item.get_property("step_name")) if t.casefold() not in known]
        if unknown:
            issues.append(
                f"{item.name()}: Target step {', '.join(repr(t) for t in unknown)} is not a step "
                f"of the analysis ({', '.join(names)})."
            )
    return issues


def _wear_issues(study: "Study") -> list[str]:
    """What the Archard wear of a Slip Wear analysis cannot do without."""
    solver = study.solver
    issues = [
        f"Solver: {label} must be above zero."
        for name, label in (
            ("slip_wear_cycles", "the number of wear cycles"),
            ("slip_wear_coeff", "the Archard wear coefficient"),
            ("slip_wear_hardness", "the surface hardness"),
            ("slip_wear_scale", "the number of load cycles per wear cycle"),
        )
        if not is_positive(solver.get_property(name))
    ]
    if not has_frictional_contact(solver):
        issues.append(
            "Connections: Sliding wear needs frictional contact with a coefficient above zero. "
            "Without friction CalculiX reports no slip."
        )
    if study.mesh.get_property("mesh_type") != "Tet10":
        # The nodal contact pressures of a block on linear tetrahedra add up to 1.2 times its load.
        issues.append("Mesh: sliding wear needs quadratic tetrahedra (Tet10).")
    return issues


# -- shells, beams and trusses --------------------------------------------------

def section_issues(study: "Study", supports: list[Any], loads: list[Any]) -> list[str]:
    """What a study with shell, beam or truss elements cannot have."""
    mesh_type = study.mesh.get_property("mesh_type")
    issues: list[str] = []
    if len(study.parts) > 1:
        issues.append("Mesh: an FEA with shell or beam elements has one part per study.")
    if study.kind == "fea" and study.solver.procedures() & THERMAL_ANALYSES:
        issues.append("Mesh: a heat transfer or thermo-mechanical analysis needs solid elements.")
    for part in study.parts:
        try:
            if mesh_type == "Shell":
                check_shell_thickness(part)
            else:
                part.beam_section.section_payload(truss=mesh_type == "Truss")
        except StudyError as exc:
            issues.append(f"{part.name}: {exc}")
    if mesh_type != "Shell" and study.mesh_controls:
        issues.append("Mesh: a beam or truss mesh cannot have local mesh sizes. Remove them.")
    for support in supports:
        if support.type_name() == "Displacement" and support.get_property("vector_frame") == "Rotated Cartesian":
            issues.append(f"{support.name()}: a displacement of shells and beams is in the global axes.")
        if study.solver.get_property("analysis_type") == "Multi-Step" and str(support.get_property("step_name") or "").strip():
            # See build_multistep_deck: CalculiX loses their rotations with *BOUNDARY, OP=NEW.
            issues.append(f"{support.name()}: supports of shells and beams act in every step. Clear the target step.")
    for load in loads:
        if load.load_type == "Moment" and load.get_property("moment_behavior") == "Rigid":
            issues.append(f"{load.name()}: use a deformable moment for shells and beams.")
    return issues


# -- contact -------------------------------------------------------------------

def has_frictional_contact(solver: SettingsBlock) -> bool:
    """Whether a connection of the assembly slides with friction."""
    return (
        solver.get_property("assembly_connection") == "Frictional Contact"
        and is_positive(solver.get_property("contact_friction"))
    ) or any(
        pair.get("type") == "Frictional" and is_positive(pair.get("friction"))
        for pair in solver.get_property("contact_pairs") or [] if isinstance(pair, dict)
    )


def contact_pair_issues(study: "Study") -> list[str]:
    """Problems of the connections set for single pairs of parts."""
    from pylcss.cae.solver_backends.calculix_connections import PAIR_CONNECTION_TYPES

    issues: list[str] = []
    part_names = {part.name.casefold() for part in study.parts}
    seen: set[frozenset[str]] = set()
    for index, pair in enumerate(study.solver.get_property("contact_pairs") or [], start=1):
        names = pair.get("parts") if isinstance(pair, dict) else None
        if not isinstance(names, (list, tuple)) or len(names) != 2:
            issues.append(f"Connections: contact pair {index} must name two parts.")
            continue
        first, second = (str(name).strip() for name in names)
        label = f"Connections: {first} - {second}"
        unknown = [name for name in (first, second) if name.casefold() not in part_names]
        if unknown:
            issues.append(f"{label}: the study has no part named {unknown[0]!r}.")
            continue
        if first.casefold() == second.casefold():
            issues.append(f"{label}: choose two different parts.")
            continue
        key = frozenset((first.casefold(), second.casefold()))
        if key in seen:
            issues.append(f"{label}: the pair is defined more than once.")
            continue
        seen.add(key)
        pair_type = str(pair.get("type") or "")
        if pair_type not in PAIR_CONNECTION_TYPES:
            issues.append(f"{label}: choose Bonded, Frictionless, Frictional or None.")
            continue
        for part_name, scope_name in zip(names, pair.get("selection_sets") or []):
            if scope_name and pair_type != "None" and not _is_face_set(study.selection_sets.get(scope_name), part_name):
                issues.append(f"{label}: review face selection set {scope_name!r} for {part_name}.")
        if pair_type == "Frictional":
            issues.extend(_friction_issues(pair.get("friction", 0.0), label))
    return issues


def _is_face_set(scope: Any, part_name: str) -> bool:
    return (
        scope is not None
        and scope.get_property("part") == part_name
        and scope.get_property("entity_type") == "Face"
        and not scope.is_condition()
        and (scope.get_property("selector_type") != "Picked" or bool(scope.picked_indices()))
    )


def _friction_issues(value: Any, label: str) -> list[str]:
    try:
        require_number(value, f"{label}: the friction coefficient", minimum=0.0)
    except StudyError as exc:
        return [str(exc)]
    return []


def contact_option_issues(solver: SettingsBlock) -> list[str]:
    """Contact settings CalculiX rejects or cannot solve together."""
    from pylcss.cae.solver_backends.base import SolverBackendError

    issues: list[str] = []
    try:
        require_number(solver.get_property("contact_stiffness") or 0.0, "Connections: contact stiffness", minimum=0.0)
    except StudyError as exc:
        issues.append(str(exc))
    if solver.get_property("assembly_connection") == "Frictional Contact":
        issues.extend(_friction_issues(solver.get_property("contact_friction"), "Connections"))
    try:
        problems = solver.contact_options().problems(friction=has_frictional_contact(solver))
    except StudyError as exc:
        return [*issues, str(exc)]
    except SolverBackendError as exc:
        problems = [str(exc)]
    return [*issues, *(f"Connections: {text}" for text in problems)]


# CalculiX solves these steps as if the contact were not there: the parts fly apart (a part of 100 mm
# moves by kilometers), or every buckling factor is zero.
_WITHOUT_CONTACT = frozenset({"Linear Buckling", "Buckling", "Modal Dynamic", "Steady-State Dynamics"})


def contact_analysis_issues(solver: SettingsBlock) -> list[str]:
    """Analyses in which parts cannot be joined by contact."""
    steps = solver.procedures()
    loose = not _WITHOUT_CONTACT.isdisjoint(steps) or (
        solver.get_property("analysis_type") == "Modal" and not solver.get_property("prestressed_modal"))
    if loose:
        return ["Connections: contact does not hold the parts together in this analysis. Choose Automatic bonded."]
    if "Modal" in steps and has_frictional_contact(solver):
        # Friction makes the matrix unsymmetric, and the frequency step then finds nothing.
        return ["Connections: a modal analysis cannot have friction. Choose a bonded or frictionless connection."]
    return []
