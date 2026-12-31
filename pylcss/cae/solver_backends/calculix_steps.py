# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""One analysis step of a CalculiX input file."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import chain
from typing import Any

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_pretension import pretension_step_load

# "Default" leaves the choice to CalculiX, which takes the first one it was built with of PARDISO,
# PaStiX and SPOOLES. SPOOLES runs out of memory on large meshes of quadratic elements.
EQUATION_SOLVERS = {
    "Default": "",
    "PaStiX": "PASTIX",
    "Pardiso": "PARDISO",
    "SPOOLES": "SPOOLES",
    "Iterative Scaling": "ITERATIVE SCALING",
    "Iterative Cholesky": "ITERATIVE CHOLESKY",
}
STATIC_STEPS = frozenset({"Static", "Submodel", "Slip Wear"})
THERMAL_STEPS = {
    "Heat Transfer": "*HEAT TRANSFER",
    "Coupled Thermo-Mechanical": "*COUPLED TEMPERATURE-DISPLACEMENT",
    "Uncoupled Thermo-Mechanical": "*UNCOUPLED TEMPERATURE-DISPLACEMENT",
}
MODE_SUPERPOSITION_STEPS = frozenset({"Modal Dynamic", "Steady-State Dynamics", "Complex Frequency"})
_INCREMENTED_STEPS = STATIC_STEPS | THERMAL_STEPS.keys() | {"Dynamic", "Modal Dynamic"}
LARGE_DEFLECTION_STEPS = _INCREMENTED_STEPS - {"Heat Transfer", "Modal Dynamic"}  # Those that take NLGEOM.


@dataclass
class Step:
    """Everything that one ``*STEP`` contains."""

    name: str = "Step-1"
    step_type: str = "Static"
    nlgeom: bool = False
    nonlinear: bool = False  # Contact, gaps, a nonlinear material or large displacements: the step iterates.
    perturbation: bool = False
    steady_state: bool = True
    time_period: float = 1.0
    initial_increment: float = 0.1
    min_increment: float = 1e-5
    max_increment: float = 1.0
    max_increments: int = 200
    direct: bool = False
    alpha: float = -0.05
    num_modes: int = 6
    min_freq_hz: float = 0.0
    max_freq_hz: float = 0.0
    storage: bool = False
    harmonic_points: int = 20
    damping_ratio: float = 0.0
    rayleigh_alpha: float = 0.0
    rayleigh_beta: float = 0.0
    equation_solver: str = "Default"
    # Remove the loads of the steps before, those of the thermal *reset_keywords* too.
    reset_loads: bool = False
    reset_keywords: list[str] = field(default_factory=list)
    preparation: bool = False  # Runs before the time of the analysis starts.
    supports_at_rest: bool = False  # Supports that a later step moves are held.
    # Boundary conditions and loads of this step
    boundary_lines: list[str] = field(default_factory=list)
    boundary_blocks: list[list[str]] = field(default_factory=list)
    cload_lines: list[str] = field(default_factory=list)
    cload_blocks: list[list[str]] = field(default_factory=list)
    dload_lines: list[str] = field(default_factory=list)
    dload_blocks: list[list[str]] = field(default_factory=list)
    thermal_blocks: list[list[str]] = field(default_factory=list)
    pretension_actions: list[dict[str, Any]] = field(default_factory=list)
    submodel_bcs: list[dict[str, Any]] = field(default_factory=list)
    # What the step writes
    plastic: bool = False  # A material yields: write the plastic strain.
    contact: bool = False
    expanded: bool = False  # Shells or beams, which CalculiX expands into solids.
    ply_stresses: bool = False
    reaction_sets: list[str] = field(default_factory=list)  # Node sets whose forces go to the .dat file.


def with_supports_at_rest(step: Step) -> Step:
    """The step without the motions of its supports: what moved is held."""
    return replace(
        step,
        boundary_lines=[_at_rest(line) for line in step.boundary_lines],
        boundary_blocks=[[head, *map(_at_rest, rows)] for head, *rows in step.boundary_blocks])


def _at_rest(line: str) -> str:
    held, _comma, value = line.rpartition(",")
    return f"{held}, 0" if line.count(",") == 3 and float(value) else line


def equation_solver_parameter(name: str) -> str:
    solver = EQUATION_SOLVERS.get(name, "")
    return f", SOLVER={solver}" if solver else ""


def _modal_damping(step: Step) -> list[str]:
    if step.damping_ratio > 0.0:
        return ["*MODAL DAMPING", f"1, {step.num_modes}, {step.damping_ratio:.12g}"]
    if step.rayleigh_alpha > 0.0 or step.rayleigh_beta > 0.0:
        return ["*MODAL DAMPING, RAYLEIGH", f", , {step.rayleigh_alpha:.12g}, {step.rayleigh_beta:.12g}"]
    return []


def _procedure(step: Step) -> list[str]:
    """The procedure card of the step with its data lines."""
    kind = step.step_type
    solver, direct = equation_solver_parameter(step.equation_solver), ", DIRECT" if step.direct else ""
    modes = str(max(1, step.num_modes))
    increments = (
        f"{step.initial_increment:.12g}, {step.time_period:.12g}, "
        f"{step.min_increment:.12g}, {step.max_increment:.12g}")
    if kind in STATIC_STEPS:
        timed = step.nonlinear or step.direct or step.initial_increment < step.time_period
        return [f"*STATIC{solver}{direct}", *([increments] if timed else [])]
    if kind in THERMAL_STEPS:
        steady = ", STEADY STATE" if step.steady_state else ""
        timed = not step.steady_state or (step.nonlinear and kind != "Heat Transfer")
        return [f"{THERMAL_STEPS[kind]}{steady}{solver}{direct}", *([increments] if timed else [])]
    if kind == "Dynamic":
        return [f"*DYNAMIC, ALPHA={step.alpha:.12g}{direct}{solver}", increments]
    if kind == "Modal":
        # The mixed precision of PaStiX, the default solver, can give a free part negative eigenvalues.
        band = f", {max(0.0, step.min_freq_hz):.12g}" if step.min_freq_hz > 0.0 or step.max_freq_hz > 0.0 else ""
        band += f", {step.max_freq_hz:.12g}" if step.max_freq_hz > 0.0 else ""
        return [f"*FREQUENCY{solver or ', SOLVER=SPOOLES'}{', STORAGE=YES' if step.storage else ''}", modes + band]
    if kind == "Buckling":
        return [f"*BUCKLE{solver}", modes]
    if kind == "Modal Dynamic":
        return ["*MODAL DYNAMIC", f"{step.initial_increment:.12g}, {step.time_period:.12g}", *_modal_damping(step)]
    if kind == "Steady-State Dynamics":
        return [
            "*STEADY STATE DYNAMICS, HARMONIC=YES",
            f"{step.min_freq_hz:.12g}, {step.max_freq_hz:.12g}, {step.harmonic_points}",
            *_modal_damping(step)]
    if kind == "Complex Frequency":
        return ["*COMPLEX FREQUENCY, CORIOLIS", modes]
    raise SolverBackendError(f"CalculiX has no step type {kind!r}.")


def _conditions(step: Step, release: bool) -> list[str]:
    """The boundary conditions and loads of the step."""
    lines: list[str] = []
    if step.reset_loads:
        # A card with OP=NEW alone first removes everything of its kind. CalculiX obeys OP only on
        # the first card of a kind in a step, so the cards below add what this step keeps.
        reset = ["*BOUNDARY"] if release else []
        reset += ["*CLOAD", "*DLOAD", *step.reset_keywords]
        lines.extend(f"{keyword}, OP=NEW" for keyword in reset)
    if step.boundary_lines:
        lines.extend(["*BOUNDARY", *step.boundary_lines])
    lines.extend(chain.from_iterable(step.boundary_blocks))
    for submodel in step.submodel_bcs:
        lines.extend([
            f"*BOUNDARY, SUBMODEL, STEP={submodel['global_step']}",
            f"{submodel['nset']}, {submodel['dof_start']}, {submodel['dof_end']}"])
    for action in step.pretension_actions:
        lines.extend(pretension_step_load(**action))
    if step.cload_lines:
        lines.extend(["*CLOAD", *step.cload_lines])
    lines.extend(chain.from_iterable(step.cload_blocks))
    if step.dload_lines:
        lines.extend(["*DLOAD", *step.dload_lines])
    lines.extend(chain.from_iterable(step.dload_blocks))
    lines.extend(chain.from_iterable(step.thermal_blocks))
    return lines


def _outputs(step: Step) -> list[str]:
    """Requests for the nodal and element fields of the step."""
    kind, plastic, contact = step.step_type, ["PEEQ"] if step.plastic else [], step.contact
    if kind == "Heat Transfer":
        nodes, elements, contact = ["NT", "RFL"], ["HFL"], False
    elif kind in THERMAL_STEPS:
        nodes, elements = ["U", "NT", "RF", "RFL"], ["S", "E", *plastic, "HFL"]
    elif kind in ("Modal", "Buckling", "Complex Frequency"):
        nodes, elements, contact = ["U"], [], False
    elif kind == "Steady-State Dynamics":
        nodes, elements, contact = ["U", "PU"], ["S", "PHS"], False
    else:
        nodes, elements = ["U", "RF"], ["S", "E", "ENER", *plastic]
    # Binary fields are smaller, faster to read and have more digits, but CalculiX leaves the
    # stresses of the single plies out of them.
    suffix = "FILE" if step.ply_stresses else "OUTPUT"
    element = "EL" if step.ply_stresses else "ELEMENT"
    solids = ", OUTPUT=3D" if step.expanded else ""  # Trusses are written as lines without it.
    lines = [f"*NODE {suffix}{solids}", ", ".join(nodes)]
    if elements:
        lines.extend([f"*{element} {suffix}{solids}", ", ".join(elements)])
    if contact:
        lines.extend([f"*CONTACT {suffix}", "CDIS, CSTR"])
    for name in step.reaction_sets:
        lines.extend([f"*NODE PRINT, NSET={name}", "RF"])
    return lines


def step_cards(step: Step, *, release: bool = False, straighten: bool = False) -> list[str]:
    """One step, from ``*STEP`` to ``*END STEP``.

    *release* removes the boundary conditions of the steps before, *straighten* turns off their large deflection.
    """
    header = "*STEP"
    if step.perturbation:
        header += ", PERTURBATION"
    elif step.step_type in LARGE_DEFLECTION_STEPS:
        header += ", NLGEOM" if step.nlgeom else ", NLGEOM=NO" if straighten else ""
    if step.step_type in _INCREMENTED_STEPS:
        header += f", INC={max(1, step.max_increments)}"
    return [header, *_procedure(step), *_conditions(step, release), *_outputs(step), "*END STEP"]


def _held_directions(step: Step) -> set[tuple[str, ...]]:
    """What the boundary conditions of a step hold: node or set, first and last direction."""
    rows = [line for line in chain(step.boundary_lines, *step.boundary_blocks) if not line.startswith("*")]
    return {
        *(tuple(part.strip() for part in line.split(",")[:3]) for line in rows),
        *(("submodel", str(bc["nset"])) for bc in step.submodel_bcs),
        *(("locked", str(action["node_id"])) for action in step.pretension_actions if action.get("lock_fixed")),
    }


def _with_mode_shapes(steps: list[Step]) -> list[Step]:
    """The steps, with a modal step that stores its modes in front of those that build on them."""
    superposed = [step for step in steps if step.step_type in MODE_SUPERPOSITION_STEPS]
    if not superposed:
        return steps
    if not any(step.step_type == "Modal" for step in steps):
        steps = [Step(
            name="Modes", step_type="Modal", num_modes=max(step.num_modes for step in superposed),
            boundary_lines=list(steps[0].boundary_lines), boundary_blocks=list(steps[0].boundary_blocks),
            expanded=steps[0].expanded,
        ), *steps]
    # CalculiX ties the nodes across a shell or beam to the node that carries a force when it reads
    # the force. The modes must know these ties, so their step names the forces with the value zero.
    rows = [line for step in superposed if step.expanded for line in chain(step.cload_lines, *step.cload_blocks)]
    loaded = dict.fromkeys(
        tuple(part.strip() for part in line.split(",")[:2]) for line in rows if not line.startswith("*"))
    return [
        replace(step, storage=True, cload_lines=[*step.cload_lines, *(f"{node}, {dof}, 0" for node, dof in loaded)])
        if step.step_type == "Modal" else step
        for step in steps
    ]


def all_step_cards(steps: list[Step]) -> list[str]:
    """The cards of all steps of the input file.

    CalculiX 2.23 loses the held rotations of shells and beams, or never ends, once
    ``*BOUNDARY, OP=NEW`` removed them. Only a step that releases something gets that card.
    NLGEOM stays on in all later steps until one turns it off.
    """
    lines: list[str] = []
    held: set[tuple[str, ...]] = set()
    large_deflection = False
    for step in _with_mode_shapes(steps):
        holds = _held_directions(step)
        release = step.reset_loads and not held <= holds
        lines.extend(step_cards(step, release=release, straighten=large_deflection))
        held = holds if release else held | holds
        if step.step_type in LARGE_DEFLECTION_STEPS:
            large_deflection = step.nlgeom
    return lines
